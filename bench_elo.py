import io
import json
import math
import time
import shutil
import zipfile
import argparse
import urllib.request
from datetime import datetime
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from minichess import BASE_DIR, RUNS_DIR
from play_hostile import HostileChessEngine
from mcts_engine import BatchedMCTSEngine

STOCKFISH_DIR = BASE_DIR / "stockfish"

# 5 aperture bilanciate standard (ciascuna giocata 1 volta col Bianco e 1 col Nero = 10 partite)
BALANCED_OPENINGS = [
    ("Italian Game",          ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ("Queen's Gambit Decl.",  ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]),
    ("Open Sicilian",         ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6"]),
    ("Caro-Kann Exchange",    ["e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5"]),
    ("Four Knights English",  ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"]),
]


def ensure_stockfish() -> Path:
    """
    Se .\\stockfish\\stockfish*.exe non esiste, scarica l'ultima release Windows AVX2
    da GitHub (official-stockfish/Stockfish) e posiziona l'eseguibile in .\\stockfish\\.
    """
    STOCKFISH_DIR.mkdir(parents=True, exist_ok=True)
    direct = sorted(STOCKFISH_DIR.glob("stockfish*.exe"))
    if direct:
        avx2 = [c for c in direct if "avx2" in c.name.lower()]
        return avx2[0] if avx2 else direct[0]

    nested = sorted(STOCKFISH_DIR.rglob("stockfish*.exe"))
    if nested:
        target = STOCKFISH_DIR / nested[0].name
        shutil.copy2(nested[0], target)
        return target

    print("[STOCKFISH] Nessun eseguibile trovato in .\\stockfish\\. Ricerca ultima release AVX2 su GitHub...")
    download_url = None
    tag_name = "latest"
    api_url = "https://api.github.com/repos/official-stockfish/Stockfish/releases/latest"
    try:
        req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "MiniChess-22M-Bench/1.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        tag_name = rel.get("tag_name", "latest")
        assets = rel.get("assets", [])
        # Preferisci build specifica AVX2; in Stockfish 19+ il pacchetto x86-64-universal include AVX2 con dispatch runtime
        for pred in (
            lambda n: "windows" in n and "avx2" in n and n.endswith(".zip"),
            lambda n: "windows" in n and "x86-64" in n and n.endswith(".zip"),
        ):
            for asset in assets:
                name_l = asset.get("name", "").lower()
                if pred(name_l):
                    download_url = asset.get("browser_download_url")
                    break
            if download_url:
                break
    except Exception as e:
        print(f"[STOCKFISH WARN] GitHub API non raggiungibile ({e}), uso URL diretto latest...")

    if not download_url:
        download_url = (
            "https://github.com/official-stockfish/Stockfish/releases/latest/download/"
            "stockfish-windows-x86-64-universal.zip"
        )

    print(f"[STOCKFISH] Download release ({tag_name}): {download_url}")
    req = urllib.request.Request(download_url, headers={"User-Agent": "MiniChess-22M-Bench/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        zip_bytes = resp.read()

    print(f"[STOCKFISH] Estrazione archivio ({len(zip_bytes)/1e6:.1f} MB)...")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            # Se l'archivio ha una cartella radice "stockfish/...", estrai direttamente in .\stockfish\
            rel_parts = parts[1:] if (len(parts) > 1 and parts[0].lower().startswith("stockfish")) else parts
            dest = STOCKFISH_DIR.joinpath(*rel_parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)

    candidates = sorted(STOCKFISH_DIR.glob("stockfish*.exe")) or sorted(STOCKFISH_DIR.rglob("stockfish*.exe"))
    if not candidates:
        raise RuntimeError("Nessun file stockfish*.exe trovato nell'archivio scaricato.")
    avx2_cands = [c for c in candidates if "avx2" in c.name.lower()]
    exe_path = avx2_cands[0] if avx2_cands else candidates[0]
    if exe_path.parent != STOCKFISH_DIR:
        target = STOCKFISH_DIR / exe_path.name
        shutil.copy2(exe_path, target)
        exe_path = target

    print(f"[STOCKFISH] Pronto: {exe_path}")
    return exe_path


def estimate_mle_elo(tier_results: list[dict]) -> tuple[float, float]:
    """
    Stima l'Elo reale tramite Maximum Likelihood logistica su tutte le fasce testate.
    Ritorna (elo_stimato, errore_standard_95_approx).
    """
    total_games = sum(t["games"] for t in tier_results)
    total_score = sum(t["score"] for t in tier_results)
    if total_games == 0:
        return 0.0, 0.0

    # Clamp leggero agli estremi 0% o 100% per avere stima finita
    adj_score = min(total_games - 0.25, max(0.25, float(total_score)))

    lo, hi = 400.0, 3200.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        expected = sum(t["games"] / (1.0 + 10.0 ** ((t["sf_elo"] - mid) / 400.0)) for t in tier_results)
        if expected < adj_score:
            lo = mid
        else:
            hi = mid
    est = 0.5 * (lo + hi)

    # Fisher information per errore standard (1.96 * SE -> ~95% CI)
    ln10_400 = math.log(10.0) / 400.0
    fisher = 0.0
    for t in tier_results:
        p = 1.0 / (1.0 + 10.0 ** ((t["sf_elo"] - est) / 400.0))
        fisher += t["games"] * p * (1.0 - p) * (ln10_400 ** 2)
    se = (1.0 / math.sqrt(fisher)) if fisher > 1e-9 else 150.0
    return round(est, 1), round(1.96 * se, 1)


def tier_perf_elo(sf_elo: int, score: float, games: int) -> float:
    p = min(0.95, max(0.05, score / max(1, games)))
    return round(sf_elo + 400.0 * math.log10(p / (1.0 - p)), 1)


def format_benchmark_pgn(
    board: chess.Board,
    event_name: str,
    round_label: str,
    white_name: str,
    black_name: str,
    result_str: str,
    opening_name: str,
    termination: str,
) -> str:
    pgn_game = chess.pgn.Game.from_board(board)
    pgn_game.headers["Event"] = event_name
    pgn_game.headers["Site"] = "Local"
    pgn_game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = round_label
    pgn_game.headers["White"] = white_name
    pgn_game.headers["Black"] = black_name
    pgn_game.headers["Result"] = result_str
    pgn_game.headers["Opening"] = opening_name
    pgn_game.headers["Termination"] = termination
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return pgn_game.accept(exporter).strip()


def play_match_game(
    engine,
    sf: chess.engine.SimpleEngine,
    level: int,
    opening_moves: list[str],
    ai_is_white: bool,
    sf_time: float,
    game_tag,
    max_plies: int = 220,
    engine_type: str = "hostile",
    sims: int = 800,
    return_board: bool = False,
):
    if engine_type == "mcts":
        engine.reset_tree(clear_cache=False)

    board = chess.Board()
    for uci in opening_moves:
        board.push(chess.Move.from_uci(uci))

    ai_moves = 0
    ai_ms_total = 0.0
    ai_nodes_total = 0

    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        is_ai_turn = (board.turn == chess.WHITE) if ai_is_white else (board.turn == chess.BLACK)
        if is_ai_turn:
            if engine_type == "mcts":
                mv, _, ms, nodes = engine.choose_move(board, simulations=sims)
            elif engine_type == "uci":
                t_uci = time.perf_counter()
                res_ai = engine.play(
                    board,
                    chess.engine.Limit(nodes=sims),
                    game=game_tag,
                    info=chess.engine.INFO_ALL,
                )
                ms = (time.perf_counter() - t_uci) * 1000.0
                mv = res_ai.move
                nodes = int(res_ai.info.get("nodes", sims))
            else:
                mv, _, ms, nodes = engine.choose_move(board, level=level)
            if mv is None or mv not in board.legal_moves:
                legal = list(board.legal_moves)
                if not legal:
                    break
                mv = legal[0]
            board.push(mv)
            ai_moves += 1
            ai_ms_total += ms
            ai_nodes_total += nodes
        else:
            res = sf.play(board, chess.engine.Limit(time=sf_time), game=game_tag)
            board.push(res.move)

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
        # Adjudicazione rapida a forza piena (disattiva temporaneamente UCI_LimitStrength)
        sf.configure({"UCI_LimitStrength": False})
        try:
            info = sf.analyse(board, chess.engine.Limit(depth=12))
        finally:
            sf.configure({"UCI_LimitStrength": True})
        pov = info["score"].white() if ai_is_white else info["score"].black()
        cp = pov.score(mate_score=10000)
        if cp is not None and cp >= 250:
            ai_pts, term = 1.0, "ADJUDICATED_WIN"
        elif cp is not None and cp <= -250:
            ai_pts, term = 0.0, "ADJUDICATED_LOSS"
        else:
            ai_pts, term = 0.5, "MAX_PLIES_DRAW"

    avg_ms = (ai_ms_total / ai_moves) if ai_moves else 0.0
    avg_nodes = (ai_nodes_total / ai_moves) if ai_moves else 0.0
    avg_nps = (ai_nodes_total / (ai_ms_total / 1000.0)) if ai_ms_total > 0.0 else 0.0
    res_dict = {
        "ai_color": "W" if ai_is_white else "B",
        "ai_score": ai_pts,
        "plies": len(board.move_stack),
        "termination": term,
        "avg_ai_ms": round(avg_ms, 1),
        "avg_ai_nodes": round(avg_nodes, 0),
        "avg_ai_nps": round(avg_nps, 1),
    }
    if return_board:
        return res_dict, board
    return res_dict


def run_benchmark(args):
    sf_exe = ensure_stockfish()
    elos = [int(x.strip()) for x in args.elos.split(",") if x.strip()]
    if not elos:
        raise ValueError("Specificare almeno un valore Elo in --elos (es. --elos 1350,1600,1850)")

    is_mcts = (args.engine == "mcts")
    is_uci = (args.engine == "uci")
    shows_nps = (is_mcts or is_uci)

    if is_uci:
        uci_exe = Path(args.uci_exe).resolve()
        if not uci_exe.is_file():
            raise FileNotFoundError(f"Eseguibile motore UCI nativo non trovato: {uci_exe}")
        onnx_model = (RUNS_DIR / args.run_name / "model_fp16.onnx").resolve()
        if not onnx_model.is_file():
            from export_onnx import export_and_verify

            print(f"[BENCH ELO] model_fp16.onnx assente in {onnx_model.parent}, esportazione automatica...")
            export_and_verify(run_name=args.run_name, out_path=onnx_model, n_loops=args.n_loops)

        engine = chess.engine.SimpleEngine.popen_uci(str(uci_exe))
        engine.configure(
            {
                "ModelPath": str(onnx_model),
                "MatWeight": str(args.mat_weight),
                "Contempt": str(args.contempt),
                "BatchSize": int(args.batch_size),
            }
        )
        engine.ping()
        active_backend = "onnx_gpu_uci"
    elif is_mcts:
        engine = BatchedMCTSEngine(
            run_name=args.run_name,
            backend=args.backend,
            batch_size=args.batch_size,
            mat_weight=args.mat_weight,
            n_loops_override=args.n_loops,
            contempt=args.contempt,
        )
        active_backend = getattr(engine.evaluator, "backend", args.backend)
    else:
        engine = HostileChessEngine(
            args.run_name,
            mat_weight=args.mat_weight,
            seed=42,
            n_loops_override=args.n_loops,
        )
        active_backend = "eager"

    sf = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
    sf.configure({"Threads": args.sf_threads, "Hash": 32})

    t_start = time.perf_counter()
    tier_summaries = []
    pgn_entries: list[str] = []
    save_pgn_path = Path(args.save_pgn) if args.save_pgn else None
    if is_uci:
        ai_player_name = f"{args.run_name} (UCI-{args.sims})"
    elif is_mcts:
        ai_player_name = f"{args.run_name} (MCTS-{args.sims})"
    else:
        ai_player_name = f"{args.run_name} (Hostile-L{args.level})"
    loops_str = f" | n_loops={args.n_loops}" if args.n_loops is not None else ""
    n_games_tier = max(1, int(args.games_per_elo))
    n_w_tier = (n_games_tier + 1) // 2
    n_b_tier = n_games_tier // 2

    print("=" * 78)
    if is_uci:
        print(
            f"[BENCH ELO] Modello={args.run_name}{loops_str} | Engine=UCI C++20 ({uci_exe.name}, sims={args.sims}, B={args.batch_size}) "
            f"| mat_weight={args.mat_weight:.2f} | contempt={args.contempt:.2f}"
        )
    elif is_mcts:
        print(
            f"[BENCH ELO] Modello={args.run_name}{loops_str} | Engine=MCTS (sims={args.sims}, B={args.batch_size}, backend={active_backend}) "
            f"| mat_weight={args.mat_weight:.2f}"
        )
    else:
        print(f"[BENCH ELO] Modello={args.run_name}{loops_str} | Livello=L{args.level} | mat_weight={args.mat_weight:.2f}")
    print(f"            Stockfish={sf_exe.name} | Fasce Elo={elos} | {n_games_tier} partite/fascia ({n_w_tier}W + {n_b_tier}B)")
    print("=" * 78)

    try:
        for tier_idx, sf_elo in enumerate(elos, 1):
            sf_elo_clamped = max(1320, min(3190, sf_elo))
            sf.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo_clamped})
            sf_player_name = f"Stockfish {sf_elo_clamped}"

            wins, draws, losses = 0, 0, 0
            w_score, b_score = 0.0, 0.0
            games_detail = []
            t_tier = time.perf_counter()

            # Cicla sulle 5 aperture bilanciate con colori alternati fino a n_games_tier
            schedule = []
            for g_i in range(n_games_tier):
                op_name, op_moves = BALANCED_OPENINGS[(g_i // 2) % len(BALANCED_OPENINGS)]
                schedule.append((op_name, op_moves, g_i % 2 == 0))

            for g_idx, (op_name, op_moves, ai_w) in enumerate(schedule, 1):
                match_out = play_match_game(
                    engine=engine,
                    sf=sf,
                    level=args.level,
                    opening_moves=op_moves,
                    ai_is_white=ai_w,
                    sf_time=args.sf_time,
                    game_tag=(sf_elo, g_idx),
                    engine_type=args.engine,
                    sims=args.sims,
                    return_board=(save_pgn_path is not None),
                )
                if save_pgn_path is not None:
                    g_res, final_board = match_out
                else:
                    g_res, final_board = match_out, None
                g_res["game"] = g_idx
                g_res["opening"] = op_name
                games_detail.append(g_res)

                pts = g_res["ai_score"]
                if pts == 1.0:
                    wins += 1
                    sym = "1-0" if ai_w else "0-1"
                    pgn_result = sym
                    tag = "WIN "
                elif pts == 0.5:
                    draws += 1
                    sym = "1/2"
                    pgn_result = "1/2-1/2"
                    tag = "DRAW"
                else:
                    losses += 1
                    sym = "0-1" if ai_w else "1-0"
                    pgn_result = sym
                    tag = "LOSS"

                if save_pgn_path is not None and final_board is not None:
                    round_lbl = str(g_idx) if len(elos) == 1 else f"{tier_idx}.{g_idx}"
                    pgn_entries.append(
                        format_benchmark_pgn(
                            board=final_board,
                            event_name=f"MiniChess Elo Benchmark vs Stockfish {sf_elo_clamped}",
                            round_label=round_lbl,
                            white_name=ai_player_name if ai_w else sf_player_name,
                            black_name=sf_player_name if ai_w else ai_player_name,
                            result_str=pgn_result,
                            opening_name=op_name,
                            termination=g_res["termination"],
                        )
                    )

                if ai_w:
                    w_score += pts
                else:
                    b_score += pts

                nps_str = f" | {g_res['avg_ai_nps']:6.0f} NPS" if shows_nps else ""
                print(
                    f"  [SF {sf_elo_clamped}] G{g_idx:02d}/{len(schedule):02d} | AI={g_res['ai_color']} | "
                    f"{op_name:<21s} | {tag} ({sym}) | {g_res['plies']:3d} ply | "
                    f"{g_res['avg_ai_ms']:5.1f} ms/mossa{nps_str} | {g_res['termination']}",
                    flush=True,
                )

            tot_score = wins + 0.5 * draws
            n_g = len(schedule)
            perf = tier_perf_elo(sf_elo_clamped, tot_score, n_g)
            avg_ms_tier = sum(g["avg_ai_ms"] for g in games_detail) / max(1, n_g)
            avg_nps_tier = sum(g["avg_ai_nps"] for g in games_detail) / max(1, n_g)
            dt_tier = time.perf_counter() - t_tier

            tier_rec = {
                "sf_elo": sf_elo_clamped,
                "games": n_g,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "score": tot_score,
                "score_pct": round(100.0 * tot_score / max(1, n_g), 1),
                "white_score": w_score,
                "black_score": b_score,
                "perf_elo": perf,
                "avg_ai_ms": round(avg_ms_tier, 1),
                "avg_ai_nps": round(avg_nps_tier, 1),
                "elapsed_s": round(dt_tier, 1),
                "details": games_detail,
            }
            tier_summaries.append(tier_rec)
            nps_tier_str = f" | {avg_nps_tier:,.0f} NPS" if shows_nps else ""
            print(
                f"  --> RIEPILOGO vs SF {sf_elo_clamped}: +{wins} ={draws} -{losses} "
                f"({tot_score:.1f}/{n_g}, {tier_rec['score_pct']:.1f}%) | "
                f"Perf Elo ~ {perf:.0f} | Media AI={avg_ms_tier:.1f} ms/mossa{nps_tier_str} ({dt_tier:.1f}s)\n",
                flush=True,
            )
    finally:
        sf.quit()
        if is_uci:
            engine.quit()
        elif is_mcts and hasattr(engine, "close"):
            engine.close()

    mle_elo, ci95 = estimate_mle_elo(tier_summaries)
    total_elapsed = round(time.perf_counter() - t_start, 1)
    overall_avg_nps = (
        sum(t["avg_ai_nps"] * t["games"] for t in tier_summaries)
        / max(1, sum(t["games"] for t in tier_summaries))
    )

    loops_sfx = f"_loops{args.n_loops}" if args.n_loops is not None else ""
    if args.out:
        out_path = Path(args.out)
    elif is_uci:
        out_path = RUNS_DIR / args.run_name / f"bench_elo_uci{args.sims}{loops_sfx}.json"
    elif is_mcts:
        out_path = RUNS_DIR / args.run_name / f"bench_elo_mcts{args.sims}{loops_sfx}.json"
    else:
        out_path = RUNS_DIR / args.run_name / f"bench_elo_L{args.level}{loops_sfx}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": args.run_name,
        "n_loops": args.n_loops,
        "engine": args.engine,
        "level": args.level if not shows_nps else None,
        "sims": args.sims if shows_nps else None,
        "batch_size": args.batch_size if shows_nps else None,
        "backend": active_backend,
        "mat_weight": args.mat_weight,
        "contempt": args.contempt if is_uci else 0.0,
        "stockfish_exe": str(sf_exe),
        "sf_time_per_move_s": args.sf_time,
        "estimated_elo_mle": mle_elo,
        "ci95_elo": ci95,
        "avg_nps": round(overall_avg_nps, 1),
        "total_elapsed_s": total_elapsed,
        "tiers": tier_summaries,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if save_pgn_path is not None:
        save_pgn_path.parent.mkdir(parents=True, exist_ok=True)
        pgn_text = ("\n\n".join(pgn_entries) + "\n") if pgn_entries else ""
        save_pgn_path.write_text(pgn_text, encoding="utf-8")

    print("=" * 78)
    if shows_nps:
        eng_tag = "UCI-C++20" if is_uci else "MCTS"
        print(
            f"[RISULTATO FINALE] {args.run_name} @ {eng_tag}-{args.sims} ({active_backend}) -> "
            f"Elo Reale Stimato (MLE): {mle_elo:.0f} ± {ci95:.0f} | Media {overall_avg_nps:,.0f} NPS"
        )
    else:
        print(f"[RISULTATO FINALE] {args.run_name} @ Livello {args.level} -> Elo Reale Stimato (MLE): {mle_elo:.0f} ± {ci95:.0f}")
    for t in tier_summaries:
        t_w = (t["games"] + 1) // 2
        t_b = t["games"] // 2
        print(
            f"  vs Stockfish {t['sf_elo']:4d}: {t['score']:4.1f}/{t['games']} "
            f"(+{t['wins']} ={t['draws']} -{t['losses']} | W:{t['white_score']:.1f}/{t_w} B:{t['black_score']:.1f}/{t_b}) "
            f"-> Perf {t['perf_elo']:.0f}"
        )
    print(f"  Salvato JSON in: {out_path} (tempo totale: {total_elapsed:.1f}s)")
    if save_pgn_path is not None:
        print(f"  Salvato PGN in:  {save_pgn_path} ({len(pgn_entries)} partite)")
    print("=" * 78)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark Elo reale di HostileChessEngine / BatchedMCTSEngine / UCI C++20 contro Stockfish UCI_LimitStrength")
    p.add_argument("--run_name", type=str, default="minichess_22m_r2")
    p.add_argument("--engine", type=str, choices=["hostile", "mcts", "uci"], default="hostile", help="Motore da testare: hostile, mcts o uci (default: hostile)")
    p.add_argument("--uci_exe", type=str, default=str(BASE_DIR / "engine_native" / "minichess_uci.exe"), help="Percorso eseguibile UCI nativo (usato con --engine uci)")
    p.add_argument("--contempt", type=float, default=0.05, help="Contempt anti-patta/ripetizione per --engine uci/mcts (default: 0.05)")
    p.add_argument("--level", type=int, default=7, help="Livello 1..10 di HostileChessEngine")
    p.add_argument("--sims", type=int, default=800, help="Simulazioni MCTS per mossa (usato con --engine mcts/uci, default: 800)")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size MCTS GPU (default: 32)")
    p.add_argument("--backend", type=str, choices=["cudagraph", "trt", "eager"], default="cudagraph", help="Backend inferenza per MCTS Python (default: cudagraph)")
    p.add_argument("--n_loops", type=int, default=None, help="Override n_loops per modelli LoopRes (es. 1 per 12L+Spatial)")
    p.add_argument("--elos", type=str, default="1350,1600,1850", help="Lista Elo Stockfish separata da virgola")
    p.add_argument("--games_per_elo", "--games", dest="games_per_elo", type=int, default=10, help="Partite per fascia Elo (default 10: 5W + 5B)")
    p.add_argument("--mat_weight", type=float, default=0.05)
    p.add_argument("--sf_time", type=float, default=0.05, help="Tempo Stockfish per mossa in secondi")
    p.add_argument("--sf_threads", type=int, default=1)
    p.add_argument("--out", type=str, default="", help="Percorso file JSON output")
    p.add_argument("--save_pgn", type=str, default="", help="Percorso opzionale per salvare tutte le partite in formato PGN")
    run_benchmark(p.parse_args())
