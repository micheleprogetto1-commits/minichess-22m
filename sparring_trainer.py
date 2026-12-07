import os
import sys
import gc
import math
import json
import time
import shutil
import argparse
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
import chess
import chess.pgn
import chess.engine

from minichess import (
    BASE_DIR,
    DATA_DIR,
    RUNS_DIR,
    RECORD_DTYPE,
    VALUE_BINS,
    UCI_TO_ID,
    MiniChessTransformer,
    encode_fen_fast,
    flip_uci,
    cp_mate_to_winprob,
    build_hl_gauss_table,
    evaluate_chess,
)
from play_hostile import HostileChessEngine
from bench_elo import ensure_stockfish, BALANCED_OPENINGS, tier_perf_elo

MISTAKES_PATH = DATA_DIR / "mistakes.bin"

# Libro variegato di aperture bilanciate (estende BALANCED_OPENINGS senza duplicarlo)
SPARRING_OPENINGS = list(BALANCED_OPENINGS) + [
    ("Ruy Lopez",            ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]),
    ("Scotch Game",          ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4"]),
    ("Slav Defense",         ["d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6"]),
    ("King's Indian Def.",   ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"]),
    ("Nimzo-Indian Def.",    ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
    ("Sicilian Alapin",      ["e2e4", "c7c5", "c2c3", "g8f6", "e4e5", "f6d5"]),
    ("Sicilian Scheveningen",["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"]),
    ("French Classical",     ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"]),
    ("London System",        ["d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "c7c5"]),
    ("Reti Opening",         ["g1f3", "d7d5", "c2c4", "e7e6", "g2g3", "g8f6"]),
    ("Startpos",             []),
]


def info_to_stm_wp(info: dict, stm_is_white: bool) -> float | None:
    """Converte lo score UCI di Stockfish nella win probability [0, 1] per il lato indicato da stm_is_white."""
    w_score = info["score"].white()
    mate_w = w_score.mate()
    cp_w = w_score.score() if mate_w is None else None
    return cp_mate_to_winprob(cp_w, mate_w, stm_is_white)


def make_mistake_record(fen: str, best_uci: str, stm_wp: float):
    """Codifica una posizione (FEN + best move Stockfish + winprob STM) nel formato RECORD_DTYPE."""
    tokens, is_white = encode_fen_fast(fen)
    if tokens is None:
        return None
    canon_uci = best_uci if is_white else flip_uci(best_uci)
    mid = UCI_TO_ID.get(canon_uci)
    if mid is None:
        return None
    vbin = min(VALUE_BINS - 1, max(0, int(float(stm_wp) * VALUE_BINS)))
    rec = np.empty(1, dtype=RECORD_DTYPE)
    rec["tokens"][0] = tokens
    rec["move_id"][0] = mid
    rec["val_bin"][0] = vbin
    return rec[0]


def merge_and_save_mistakes(mistakes_path: Path, new_records: list) -> tuple[int, int]:
    """
    Aggiunge nuovi record a data_chess/mistakes.bin con deduplica esatta sui 69 token canonici.
    Se una posizione esiste già, aggiorna move_id e val_bin con l'etichetta più recente del Giudice.
    Ritorna (nuove_posizioni_uniche_aggiunte, totale_posizioni_nel_file).
    """
    mistakes_path.parent.mkdir(parents=True, exist_ok=True)
    by_key: dict[bytes, np.void] = {}

    if mistakes_path.exists() and mistakes_path.stat().st_size >= RECORD_DTYPE.itemsize:
        existing = np.fromfile(mistakes_path, dtype=RECORD_DTYPE)
        for r in existing:
            by_key[r["tokens"].tobytes()] = r.copy()

    before_cnt = len(by_key)
    for r in new_records:
        by_key[r["tokens"].tobytes()] = r

    added_unique = len(by_key) - before_cnt
    if by_key:
        merged = np.empty(len(by_key), dtype=RECORD_DTYPE)
        for idx, rec in enumerate(by_key.values()):
            merged[idx] = rec
        tmp_path = mistakes_path.with_suffix(".bin.tmp")
        merged.tofile(tmp_path)
        os.replace(tmp_path, mistakes_path)

    return added_unique, len(by_key)


def apply_controlled_random_plies(
    board: chess.Board,
    sf_judge: chess.engine.SimpleEngine,
    rng: np.random.Generator,
    min_plies: int = 2,
    max_plies: int = 4,
) -> list[str]:
    """
    Aggiunge 2-4 semimosse iniziali casuali ma controllate dal Giudice Stockfish (multipv=6, depth=6):
    sceglie solo mosse solide (entro 65 cp dalla migliore e |cp| <= 180) per evitare partite duplicate
    senza partire da posizioni già compromesse.
    """
    if max_plies <= 0 or min_plies > max_plies:
        return []

    n_extra = int(rng.integers(min_plies, max_plies + 1))
    played = []
    for _ in range(n_extra):
        if board.is_game_over(claim_draw=True):
            break
        raw = sf_judge.analyse(board, chess.engine.Limit(depth=6), multipv=6)
        infos = raw if isinstance(raw, list) else [raw]
        stm = board.turn
        valid_moves = []
        best_cp = None

        for inf in infos:
            pv = inf.get("pv", [])
            if not pv:
                continue
            cp = inf["score"].pov(stm).score(mate_score=4000)
            if cp is None:
                continue
            if best_cp is None:
                best_cp = cp
            if (best_cp - cp) <= 65 and abs(cp) <= 180:
                valid_moves.append(pv[0])

        if not valid_moves:
            if infos and infos[0].get("pv"):
                valid_moves = [infos[0]["pv"][0]]
            else:
                break

        chosen = valid_moves[int(rng.integers(0, len(valid_moves)))]
        board.push(chosen)
        played.append(chosen.uci())

    return played


def play_sparring_game(
    engine: HostileChessEngine,
    sf_opp: chess.engine.SimpleEngine,
    sf_judge: chess.engine.SimpleEngine,
    level: int,
    opening_moves: list[str],
    ai_is_white: bool,
    sf_time: float,
    judge_depth: int,
    wp_drop_thresh: float,
    val_diff_thresh: float,
    rand_plies_min: int,
    rand_plies_max: int,
    rng: np.random.Generator,
    game_tag,
    max_plies: int = 220,
):
    """
    Gioca una partita HostileChessEngine vs Stockfish Avversario (UCI_LimitStrength=True)
    e analizza ogni mossa di MiniChess col Giudice Stockfish a piena forza (UCI_LimitStrength=False, depth=14).
    """
    board = chess.Board()
    prev_fen: str | None = None

    for uci in opening_moves:
        if board.is_game_over(claim_draw=True):
            break
        prev_fen = board.fen()
        board.push(chess.Move.from_uci(uci))

    extra_plies = apply_controlled_random_plies(
        board=board,
        sf_judge=sf_judge,
        rng=rng,
        min_plies=rand_plies_min,
        max_plies=rand_plies_max,
    )
    if extra_plies:
        # Ricostruisci la FEN della semimossa immediatamente precedente all'inizio del gioco vero
        tmp_b = chess.Board()
        all_init = [chess.Move.from_uci(u) for u in (opening_moves + extra_plies)]
        for m in all_init[:-1]:
            tmp_b.push(m)
        prev_fen = tmp_b.fen() if all_init else None

    extracted_records = []
    ai_moves = 0
    blunder_count = 0
    val_err_count = 0
    ai_ms_total = 0.0

    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        is_ai_turn = (board.turn == chess.WHITE) if ai_is_white else (board.turn == chess.BLACK)

        if not is_ai_turn:
            prev_fen = board.fen()
            res = sf_opp.play(board, chess.engine.Limit(time=sf_time), game=game_tag)
            board.push(res.move)
            continue

        # Turno di MiniChess: valutazione Value Head pura + scelta mossa + analisi Giudice full-strength
        fen_before = board.fen()
        net_wp = engine.eval_value_head(fen_before)
        mv, _, ms, _ = engine.choose_move(board, level=level)
        ai_moves += 1
        ai_ms_total += ms

        info_before = sf_judge.analyse(board, chess.engine.Limit(depth=judge_depth))
        pv_before = info_before.get("pv", [])
        best_mv = pv_before[0] if pv_before else mv
        sf_wp_before = info_to_stm_wp(info_before, ai_is_white)

        board.push(mv)

        if sf_wp_before is None:
            prev_fen = fen_before
            continue

        if mv == best_mv:
            sf_wp_after = sf_wp_before
        elif board.is_checkmate():
            sf_wp_after = 1.0
        elif board.is_game_over(claim_draw=True):
            sf_wp_after = 0.5
        else:
            info_after = sf_judge.analyse(board, chess.engine.Limit(depth=judge_depth))
            sf_wp_after = info_to_stm_wp(info_after, ai_is_white)
            if sf_wp_after is None:
                sf_wp_after = sf_wp_before

        wp_loss = max(0.0, float(sf_wp_before - sf_wp_after))
        val_diff = abs(float(net_wp - sf_wp_before))

        is_blunder = wp_loss >= wp_drop_thresh
        is_val_discrepancy = val_diff > val_diff_thresh

        if is_blunder:
            blunder_count += 1
        if is_val_discrepancy:
            val_err_count += 1

        if is_blunder or is_val_discrepancy:
            rec_curr = make_mistake_record(fen_before, best_mv.uci(), sf_wp_before)
            if rec_curr is not None:
                extracted_records.append(rec_curr)

            # Salva anche la semimossa precedente (se disponibile) etichettata dal Giudice a depth=14
            if prev_fen is not None:
                prev_board = chess.Board(prev_fen)
                if not prev_board.is_game_over(claim_draw=True):
                    info_prev = sf_judge.analyse(prev_board, chess.engine.Limit(depth=judge_depth))
                    pv_prev = info_prev.get("pv", [])
                    prev_is_w = (prev_board.turn == chess.WHITE)
                    sf_wp_prev = info_to_stm_wp(info_prev, prev_is_w)
                    if pv_prev and sf_wp_prev is not None:
                        rec_prev = make_mistake_record(prev_fen, pv_prev[0].uci(), sf_wp_prev)
                        if rec_prev is not None:
                            extracted_records.append(rec_prev)

        prev_fen = fen_before

    # Esito finale della partita
    if board.is_game_over(claim_draw=True):
        outcome = board.outcome(claim_draw=True)
        term = outcome.termination.name if outcome else "DRAW"
        if outcome is None or outcome.winner is None:
            ai_pts = 0.5
        elif (outcome.winner == chess.WHITE) == ai_is_white:
            ai_pts = 1.0
        else:
            ai_pts = 0.0
    else:
        info_end = sf_judge.analyse(board, chess.engine.Limit(depth=12))
        pov = info_end["score"].white() if ai_is_white else info_end["score"].black()
        cp = pov.score(mate_score=10000)
        if cp is not None and cp >= 250:
            ai_pts, term = 1.0, "ADJUDICATED_WIN"
        elif cp is not None and cp <= -250:
            ai_pts, term = 0.0, "ADJUDICATED_LOSS"
        else:
            ai_pts, term = 0.5, "MAX_PLIES_DRAW"

    return {
        "board": board,
        "ai_color": "W" if ai_is_white else "B",
        "ai_score": ai_pts,
        "plies": len(board.move_stack),
        "termination": term,
        "ai_moves": ai_moves,
        "blunders": blunder_count,
        "val_errors": val_err_count,
        "records": extracted_records,
        "avg_ai_ms": round(ai_ms_total / max(1, ai_moves), 1),
    }


def run_micro_finetune(
    run_name: str,
    mistakes_path: Path,
    ft_steps: int = 200,
    batch_size: int = 256,
    mistakes_ratio: float = 0.50,
    muon_lr: float = 0.0002,
    adam_lr: float = 1e-4,
    max_val_loss_delta: float = 0.01,
    ft_backend: str = "inproc",
    ft_duration: int = 300,
    seed: int = 1337,
) -> dict:
    """
    Micro-fine-tuning anti-catastrophic forgetting (50% mistakes.bin + 50% train.bin).
    Sovrascrive best_model.safetensors SOLO se total_loss su val.bin non peggiora oltre +max_val_loss_delta.
    """
    train_path = DATA_DIR / "train.bin"
    val_path = DATA_DIR / "val.bin"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Mancano data_chess/train.bin o data_chess/val.bin.")
    if not mistakes_path.exists() or mistakes_path.stat().st_size < RECORD_DTYPE.itemsize:
        print("[FT SKIP] data_chess/mistakes.bin vuoto o assente: salto aggiornamento pesi.")
        return {"skipped": True}

    run_dir = RUNS_DIR / run_name
    cfg_path = run_dir / "config.json"
    best_ckpt = run_dir / "best_model.safetensors"
    if not best_ckpt.exists():
        best_ckpt = run_dir / "model.safetensors"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"Nessun checkpoint trovato in {run_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    val_mm = np.memmap(val_path, dtype=RECORD_DTYPE, mode="r")
    hl_table = build_hl_gauss_table(VALUE_BINS, sigma_bins=0.75, device="cuda")

    if ft_backend == "minichess_cli":
        # Modalità alternativa via sottoprocesso minichess.py --mode train --reset_opt
        probe_model = MiniChessTransformer(**cfg).to("cuda")
        probe_model.load_state_dict(load_file(str(best_ckpt)))
        ev_pre = evaluate_chess(probe_model, val_mm, hl_table, batch_size=batch_size)
        del probe_model
        gc.collect()
        torch.cuda.empty_cache()

        tmp_run = f"{run_name}_sparring_tmp"
        tmp_dir = RUNS_DIR / tmp_run
        cmd = [
            sys.executable,
            str(BASE_DIR / "minichess.py"),
            "--mode", "train",
            "--resume", run_name,
            "--run_name", tmp_run,
            "--reset_opt",
            "--mistakes_prob", str(mistakes_ratio),
            "--duration", str(ft_duration),
            "--batch_size", str(batch_size),
            "--muon_lr", str(muon_lr),
            "--adam_lr", str(adam_lr),
        ]
        subprocess.run(cmd, cwd=str(BASE_DIR), check=True)

        cand_ckpt = tmp_dir / "best_model.safetensors"
        if not cand_ckpt.exists():
            cand_ckpt = tmp_dir / "model.safetensors"
        probe_post = MiniChessTransformer(**cfg).to("cuda")
        probe_post.load_state_dict(load_file(str(cand_ckpt)))
        ev_post = evaluate_chess(probe_post, val_mm, hl_table, batch_size=batch_size)
        del probe_post
        gc.collect()
        torch.cuda.empty_cache()

        delta = ev_post["total_loss"] - ev_pre["total_loss"]
        accepted = delta <= max_val_loss_delta
        if accepted:
            shutil.copy2(best_ckpt, run_dir / "prev_best_model.safetensors")
            shutil.copy2(cand_ckpt, run_dir / "best_model.safetensors")
        return {
            "skipped": False,
            "accepted": accepted,
            "pre": ev_pre,
            "post": ev_post,
            "delta_total_loss": round(delta, 5),
        }

    # Modalità default in-process: 200 step su MiniChessTransformer (50% mistakes.bin + 50% train.bin)
    torch.set_float32_matmul_precision("high")
    train_mm = np.memmap(train_path, dtype=RECORD_DTYPE, mode="r")
    mistakes_mm = np.memmap(mistakes_path, dtype=RECORD_DTYPE, mode="r")

    model = MiniChessTransformer(**cfg).to("cuda")
    model.load_state_dict(load_file(str(best_ckpt)))

    ev_pre = evaluate_chess(model, val_mm, hl_table, batch_size=batch_size)

    muon_params, adam_decay, adam_nodecay = [], [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and name.startswith("blocks."):
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    optimizers = []
    if hasattr(torch.optim, "Muon") and muon_params:
        try:
            optimizers.append(
                torch.optim.Muon(
                    muon_params, lr=muon_lr, momentum=0.95,
                    weight_decay=0.01, adjust_lr_fn="match_rms_adamw",
                )
            )
        except Exception:
            optimizers.append(
                torch.optim.Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=0.01)
            )
    else:
        adam_decay.extend(muon_params)

    optimizers.append(
        torch.optim.AdamW(
            [{"params": adam_decay, "weight_decay": 0.01}, {"params": adam_nodecay, "weight_decay": 0.0}],
            lr=adam_lr, betas=(0.9, 0.95), fused=True,
        )
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    rng = np.random.default_rng(seed)
    n_mist = max(1, int(round(batch_size * mistakes_ratio)))
    n_train_part = batch_size - n_mist
    n_train_total = len(train_mm)
    n_mistakes_total = len(mistakes_mm)

    model.train()
    t0 = time.perf_counter()
    last_tr_loss = 0.0

    for step in range(1, ft_steps + 1):
        prog = step / max(1, ft_steps)
        if prog < 0.10:
            mult = prog / 0.10
        elif prog < 0.75:
            mult = 1.0
        else:
            mult = max(0.05, 0.5 * (1.0 + math.cos(math.pi * (prog - 0.75) / 0.25)))

        for opt, blrs in zip(optimizers, base_lrs):
            for g, blr in zip(opt.param_groups, blrs):
                g["lr"] = blr * mult

        m_idx = rng.integers(0, n_mistakes_total, size=n_mist)
        t_idx = rng.integers(0, n_train_total, size=n_train_part)

        m_rows = mistakes_mm[m_idx]
        t_rows = train_mm[t_idx]

        tok_np = np.concatenate([m_rows["tokens"], t_rows["tokens"]], axis=0)
        pol_np = np.concatenate([m_rows["move_id"], t_rows["move_id"]], axis=0)
        val_np = np.concatenate([m_rows["val_bin"], t_rows["val_bin"]], axis=0)

        perm = rng.permutation(batch_size)
        x = torch.from_numpy(tok_np[perm]).to("cuda", dtype=torch.long, non_blocking=True)
        yp = torch.from_numpy(pol_np[perm]).to("cuda", dtype=torch.long, non_blocking=True)
        yv = torch.from_numpy(val_np[perm]).to("cuda", dtype=torch.long, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pl, vl = model(x)
            lp = F.cross_entropy(pl, yp)
            lv = (-(hl_table[yv] * F.log_softmax(vl, dim=-1)).sum(dim=-1)).mean()
            loss = lp + lv

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        last_tr_loss = float(loss.item())

    torch.cuda.synchronize()
    ft_elapsed = time.perf_counter() - t0
    ev_post = evaluate_chess(model, val_mm, hl_table, batch_size=batch_size)
    delta = ev_post["total_loss"] - ev_pre["total_loss"]
    accepted = delta <= max_val_loss_delta

    if accepted:
        shutil.copy2(best_ckpt, run_dir / "prev_best_model.safetensors")
        tmp_ckpt = run_dir / "best_model.safetensors.tmp"
        save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(tmp_ckpt))
        os.replace(tmp_ckpt, run_dir / "best_model.safetensors")

    del model, optimizers, hl_table, train_mm, mistakes_mm, val_mm
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "skipped": False,
        "accepted": accepted,
        "ft_steps": ft_steps,
        "ft_elapsed_s": round(ft_elapsed, 1),
        "last_train_loss": round(last_tr_loss, 4),
        "pre": ev_pre,
        "post": ev_post,
        "delta_total_loss": round(delta, 5),
    }


def append_sparring_pgn(board: chess.Board, ai_is_white: bool, level: int, sf_elo: int, run_name: str, pgn_path: Path):
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    pgn_game = chess.pgn.Game.from_board(board)
    pgn_game.headers["Event"] = "MiniChess-22M Stockfish Sparring"
    pgn_game.headers["Site"] = "Local"
    pgn_game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
    ai_tag = f"MiniChess-22M ({run_name} L{level})"
    sf_tag = f"Stockfish (Elo {sf_elo})"
    pgn_game.headers["White"] = ai_tag if ai_is_white else sf_tag
    pgn_game.headers["Black"] = sf_tag if ai_is_white else ai_tag
    pgn_game.headers["Result"] = board.result(claim_draw=True)
    pgn_game.headers["Level"] = str(level)
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    with open(pgn_path, "a", encoding="utf-8") as f:
        f.write(pgn_game.accept(exporter) + "\n\n")


def run_sparring_loop(args):
    sf_exe = ensure_stockfish()
    sf_elo_clamped = max(1320, min(3190, int(args.sf_elo)))
    run_dir = RUNS_DIR / args.run_name
    if not run_dir.exists():
        raise FileNotFoundError(f"Cartella modello non trovata: {run_dir}")

    log_path = run_dir / "sparring_history.json"
    pgn_out = run_dir / "sparring_games.pgn"
    history = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    rng = np.random.default_rng(args.seed)

    cycle_idx = 0
    while args.cycles == 0 or cycle_idx < args.cycles:
        cycle_idx += 1
        t_cycle = time.perf_counter()
        print("=" * 82)
        print(
            f"[SPARRING CICLO {cycle_idx}] Run={args.run_name} (L{args.level}) vs "
            f"Stockfish Avversario Elo={sf_elo_clamped} | Giudice Full-Strength depth={args.judge_depth}"
        )
        print(
            f"  Partite={args.games_per_cycle} | Blunder winprob >= {args.wp_drop_thresh*100:.0f} pp | "
            f"Value diff > {args.val_diff_thresh*100:.0f} pp | FT={args.ft_steps} step (50/50 mix)"
        )
        print("=" * 82)

        # 1) Avvia HostileChessEngine + 2 istanze Stockfish rigorosamente separate (Avversario vs Giudice)
        engine = HostileChessEngine(args.run_name, mat_weight=args.mat_weight, seed=args.seed + cycle_idx)
        sf_opp = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
        sf_opp.configure({"Threads": args.opp_threads, "Hash": 32, "UCI_LimitStrength": True, "UCI_Elo": sf_elo_clamped})

        sf_judge = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
        sf_judge.configure({"Threads": args.judge_threads, "Hash": 64, "UCI_LimitStrength": False})

        wins, draws, losses = 0, 0, 0
        total_blunders = 0
        total_val_errs = 0
        added_this_cycle = 0
        total_mistakes_db = 0

        try:
            for g in range(1, args.games_per_cycle + 1):
                op_name, op_moves = SPARRING_OPENINGS[(cycle_idx * 7 + g - 1) % len(SPARRING_OPENINGS)]
                ai_is_white = (g % 2 == 1)

                g_res = play_sparring_game(
                    engine=engine,
                    sf_opp=sf_opp,
                    sf_judge=sf_judge,
                    level=args.level,
                    opening_moves=op_moves,
                    ai_is_white=ai_is_white,
                    sf_time=args.sf_time,
                    judge_depth=args.judge_depth,
                    wp_drop_thresh=args.wp_drop_thresh,
                    val_diff_thresh=args.val_diff_thresh,
                    rand_plies_min=args.rand_plies_min,
                    rand_plies_max=args.rand_plies_max,
                    rng=rng,
                    game_tag=(cycle_idx, g),
                    max_plies=args.max_plies,
                )

                pts = g_res["ai_score"]
                if pts == 1.0:
                    wins += 1
                    res_lbl = "WIN "
                elif pts == 0.5:
                    draws += 1
                    res_lbl = "DRAW"
                else:
                    losses += 1
                    res_lbl = "LOSS"

                total_blunders += g_res["blunders"]
                total_val_errs += g_res["val_errors"]

                if g_res["records"]:
                    added_u, total_mistakes_db = merge_and_save_mistakes(Path(args.mistakes_out), g_res["records"])
                    added_this_cycle += added_u
                elif Path(args.mistakes_out).exists():
                    total_mistakes_db = Path(args.mistakes_out).stat().st_size // RECORD_DTYPE.itemsize

                if args.save_pgn:
                    append_sparring_pgn(g_res["board"], ai_is_white, args.level, sf_elo_clamped, args.run_name, pgn_out)

                print(
                    f"  [C{cycle_idx:02d} G{g:02d}/{args.games_per_cycle:02d}] AI={g_res['ai_color']} | "
                    f"{op_name:<22s} | {res_lbl} | {g_res['plies']:3d} ply | "
                    f"blunder={g_res['blunders']:2d} val_err={g_res['val_errors']:2d} | "
                    f"mistakes.bin={total_mistakes_db:,}",
                    flush=True,
                )
        finally:
            # 2) Chiudi temporaneamente le istanze engine per liberare tutta la VRAM e la CPU
            try:
                sf_opp.quit()
            except Exception:
                pass
            try:
                sf_judge.quit()
            except Exception:
                pass
            del engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        score = wins + 0.5 * draws
        perf_elo = tier_perf_elo(sf_elo_clamped, score, args.games_per_cycle)
        blunders_per_game = total_blunders / max(1, args.games_per_cycle)
        val_errs_per_game = total_val_errs / max(1, args.games_per_cycle)

        print("-" * 82)
        print(
            f"[CICLO {cycle_idx} MATCH] W/D/L = {wins}/{draws}/{losses} ({score:.1f}/{args.games_per_cycle}) | "
            f"Perf Elo ~ {perf_elo:.0f} | Blunder/partita = {blunders_per_game:.2f} | "
            f"Nuovi record unici = +{added_this_cycle:,} (tot={total_mistakes_db:,})"
        )

        # 3) Micro-fine-tuning anti-catastrophic forgetting + verifica su val.bin
        ft_res = run_micro_finetune(
            run_name=args.run_name,
            mistakes_path=Path(args.mistakes_out),
            ft_steps=args.ft_steps,
            batch_size=args.batch_size,
            mistakes_ratio=args.mistakes_ratio,
            muon_lr=args.muon_lr,
            adam_lr=args.adam_lr,
            max_val_loss_delta=args.max_val_loss_delta,
            ft_backend=args.ft_backend,
            ft_duration=args.ft_duration,
            seed=args.seed + cycle_idx * 100,
        )

        if not ft_res.get("skipped"):
            ev_pre = ft_res["pre"]
            ev_post = ft_res["post"]
            gate_str = "ACCETTATO (best_model aggiornato)" if ft_res["accepted"] else "RIFIUTATO (mantenuto best_model precedente)"
            print(
                f"[CICLO {cycle_idx} VAL] Pre  loss={ev_pre['total_loss']:.4f} (top1={ev_pre['top1_acc']:.2f}%, mae={ev_pre['val_mae_pct']:.2f}%)\n"
                f"               Post loss={ev_post['total_loss']:.4f} (top1={ev_post['top1_acc']:.2f}%, mae={ev_post['val_mae_pct']:.2f}%) | "
                f"delta={ft_res['delta_total_loss']:+.4f} (max +{args.max_val_loss_delta:.2f}) -> {gate_str}"
            )

        cycle_log = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "cycle": cycle_idx,
            "sf_elo": sf_elo_clamped,
            "level": args.level,
            "games": args.games_per_cycle,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": score,
            "perf_elo": perf_elo,
            "blunders_per_game": round(blunders_per_game, 3),
            "val_errors_per_game": round(val_errs_per_game, 3),
            "added_unique_records": added_this_cycle,
            "total_mistakes_records": total_mistakes_db,
            "elapsed_s": round(time.perf_counter() - t_cycle, 1),
            "finetune": ft_res,
        }
        history.append(cycle_log)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def build_arg_parser(prog_desc: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=prog_desc
        or "Active Learning / Stockfish Sparring autonomo per MiniChess-22M (Avversario calibrato + Giudice full-strength)"
    )
    p.add_argument("--run_name", type=str, default="minichess_22m_r3", help="Cartella modello in runs/ da allenare e aggiornare")
    p.add_argument("--level", type=int, default=8, choices=range(1, 11), help="Livello HostileChessEngine in partita (default: 8)")
    p.add_argument("--mat_weight", type=float, default=0.15, help="Peso ancora materiale di HostileChessEngine (default: 0.15)")
    p.add_argument("--sf_elo", type=int, default=1900, help="Elo Stockfish avversario con UCI_LimitStrength=True (default: 1900)")
    p.add_argument("--sf_time", type=float, default=0.05, help="Secondi/mossa Stockfish avversario (default: 0.05)")
    p.add_argument("--judge_depth", type=int, default=14, help="Profondità Stockfish Giudice full-strength (default: 14)")
    p.add_argument("--opp_threads", type=int, default=1, help="Thread CPU per Stockfish avversario (default: 1)")
    p.add_argument("--judge_threads", type=int, default=2, help="Thread CPU per Stockfish giudice (default: 2)")
    p.add_argument("--wp_drop_thresh", type=float, default=0.10, help="Soglia perdita win probability per blunder (default: 0.10 = 10 pp)")
    p.add_argument("--val_diff_thresh", type=float, default=0.15, help="Soglia discrepanza Value Head vs Stockfish (default: 0.15 = 15 pp)")
    p.add_argument("--rand_plies_min", type=int, default=2, help="Minimo semimosse iniziali casuali controllate (default: 2)")
    p.add_argument("--rand_plies_max", type=int, default=4, help="Massimo semimosse iniziali casuali controllate (default: 4)")
    p.add_argument("--games_per_cycle", type=int, default=30, help="Partite completate prima di ogni micro-fine-tuning (default: 30)")
    p.add_argument("--cycles", type=int, default=10, help="Numero cicli totali (0 = infinito finché non interrotto, default: 10)")
    p.add_argument("--max_plies", type=int, default=220, help="Limite semimosse per partita prima di adjudicazione (default: 220)")
    p.add_argument("--mistakes_out", type=str, default=str(MISTAKES_PATH), help="File binario RECORD_DTYPE errori (default: data_chess/mistakes.bin)")
    p.add_argument("--ft_steps", type=int, default=200, help="Step di micro-fine-tuning per ciclo (default: 200)")
    p.add_argument("--batch_size", type=int, default=256, help="Batch size micro-fine-tuning (default: 256)")
    p.add_argument("--mistakes_ratio", type=float, default=0.50, help="Quota batch da mistakes.bin vs train.bin (default: 0.50 = 50/50)")
    p.add_argument("--muon_lr", type=float, default=0.0002, help="Learning rate conservativo Muon (default: 0.0002)")
    p.add_argument("--adam_lr", type=float, default=1e-4, help="Learning rate conservativo AdamW (default: 1e-4)")
    p.add_argument("--max_val_loss_delta", type=float, default=0.01, help="Tolleranza massima peggioramento total_loss su val.bin (default: +0.01)")
    p.add_argument("--ft_backend", type=str, default="inproc", choices=["inproc", "minichess_cli"], help="Backend micro-aggiornamento: inproc (200 step diretti) o minichess_cli (--reset_opt)")
    p.add_argument("--ft_duration", type=int, default=300, help="Durata in secondi se --ft_backend=minichess_cli (default: 300)")
    p.add_argument("--save_pgn", action="store_true", default=True, help="Salva le partite di sparring in runs/<run_name>/sparring_games.pgn")
    p.add_argument("--no_save_pgn", action="store_false", dest="save_pgn", help="Disabilita salvataggio PGN delle partite di sparring")
    p.add_argument("--seed", type=int, default=42, help="Seed RNG per aperture e batch")
    return p


def main():
    args = build_arg_parser().parse_args()
    run_sparring_loop(args)


if __name__ == "__main__":
    main()
