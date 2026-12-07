import math
import json
import time
import atexit
import argparse
import webbrowser
from datetime import datetime
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import chess
import chess.engine
import chess.pgn

from minichess import (
    BASE_DIR,
    MiniChessTransformer,
    encode_fen_fast,
    flip_uci,
    UCI_TO_ID,
    NUM_MOVES,
    VALUE_BINS,
    RUNS_DIR,
)

GAMES_PGN_PATH = BASE_DIR / "games_history" / "human_games.pgn"
NATIVE_UCI_EXE = BASE_DIR / "engine_native" / "minichess_uci.exe"

_CASTLE_KS_STD = UCI_TO_ID["e1g1"]
_CASTLE_KS_K2R = UCI_TO_ID["e1h1"]
_CASTLE_QS_STD = UCI_TO_ID["e1c1"]
_CASTLE_QS_K2R = UCI_TO_ID["e1a1"]


def _legal_move_logit(
    board: chess.Board,
    mv: chess.Move,
    is_white: bool,
    policy_logits: np.ndarray,
) -> float:
    """Estrae il logit canonico di una mossa legale, unificando arrocco standard e King-to-Rook (e1h1/e1a1)."""
    if board.castling_rights and board.is_castling(mv):
        if (mv.to_square & 7) > (mv.from_square & 7):
            return max(float(policy_logits[_CASTLE_KS_STD]), float(policy_logits[_CASTLE_KS_K2R]))
        return max(float(policy_logits[_CASTLE_QS_STD]), float(policy_logits[_CASTLE_QS_K2R]))
    u = mv.uci() if is_white else flip_uci(mv.uci())
    mid = UCI_TO_ID.get(u, -1)
    return float(policy_logits[mid]) if mid >= 0 else -1e9

MAT_VAL = {
    "P": 100, "N": 320, "B": 330, "R": 500, "Q": 900,
    "p": -100, "n": -320, "b": -330, "r": -500, "q": -900,
}
PIECE_ORDER = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 20,
}

# Configurazione calibrata dei 15 livelli progressivi + modalità Custom/Infinito:
# L1-L3: 1-ply rete pura con temperatura decrescente
# L4-L5: 2-ply completo (senza / con Quiescence)
# L6-L7: 3-ply GPU (senza / con Quiescence)
# L8-L10: 4-ply GPU + Quiescence con beam crescente (stretto / medio / massimo)
# L11-L15: MCTS/PUCT GPU-batched (400 / 800 / 1600 / 2400 / 4000 simulazioni) con pesi condivisi
LEVEL_CONFIGS = {
    1:  {"name": "Principiante",     "elo": 400,  "depth": 1, "temp": 1.20, "quiesce": False},
    2:  {"name": "Novizio",          "elo": 650,  "depth": 1, "temp": 0.60, "quiesce": False},
    3:  {"name": "Dilettante",       "elo": 950,  "depth": 1, "temp": 0.15, "quiesce": False},
    4:  {"name": "Club Base",        "elo": 1150, "depth": 2, "temp": 0.0,  "quiesce": False, "k_pol2": 6, "max_mv2": 8},
    5:  {"name": "Club Intermedio",  "elo": 1350, "depth": 2, "temp": 0.0,  "quiesce": True,  "k_pol2": 6, "max_mv2": 8},
    6:  {"name": "Club Avanzato",    "elo": 1500, "depth": 3, "temp": 0.0,  "quiesce": False, "beam1": 7,  "max_mv2": 7,  "max_mv3": 5},
    7:  {"name": "Tattico",          "elo": 1650, "depth": 3, "temp": 0.0,  "quiesce": True,  "beam1": 7,  "max_mv2": 7,  "max_mv3": 5},
    8:  {"name": "Candidato",        "elo": 1800, "depth": 4, "temp": 0.0,  "quiesce": True,  "beam1": 4,  "max_mv2": 4,  "max_mv3": 4, "top_mv3": 2, "max_mv4": 4},
    9:  {"name": "Forte Candidato",  "elo": 1950, "depth": 4, "temp": 0.0,  "quiesce": True,  "beam1": 5,  "max_mv2": 5,  "max_mv3": 5, "top_mv3": 3, "max_mv4": 4},
    10: {"name": "Esperto",          "elo": 2050, "depth": 4, "temp": 0.0,  "quiesce": True,  "beam1": 6,  "max_mv2": 6,  "max_mv3": 5, "top_mv3": 3, "max_mv4": 5},
    11: {"name": "Maestro Naz.",     "elo": 2150, "engine": "mcts", "sims": 400},
    12: {"name": "Maestro",          "elo": 2250, "engine": "mcts", "sims": 800},
    13: {"name": "Maestro FIDE",     "elo": 2350, "engine": "mcts", "sims": 1600},
    14: {"name": "Maestro Int.",     "elo": 2450, "engine": "mcts", "sims": 2400},
    15: {"name": "Boss GM",          "elo": 2550, "engine": "mcts", "sims": 4000, "elo_plus": True},
}


def load_run_bench_elo(run_name: str) -> dict | None:
    """Legge l'eventuale bench_elo_*.json migliore nella cartella runs/<run_name>/."""
    run_dir = RUNS_DIR / run_name
    if not run_dir.is_dir():
        return None
    best = None
    for jf in sorted(run_dir.glob("bench_elo_*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        elo = data.get("estimated_elo_mle")
        if elo is None:
            continue
        rec = {
            "elo": float(elo),
            "ci95": float(data.get("ci95_elo", 0.0) or 0.0),
            "sims": data.get("sims"),
            "level": data.get("level"),
            "engine": data.get("engine", "mcts" if data.get("sims") else "minimax"),
            "file": jf.name,
        }
        if best is None or rec["elo"] > best["elo"]:
            best = rec
    return best


def _default_run_name() -> str:
    """Seleziona la run migliore disponibile in runs/ (es. r8_final -> r7_30m -> più recente -> r2)."""
    for preferred in ("minichess_22m_r8_final", "minichess_22m_r7_30m", "minichess_22m_r6_spatial12"):
        if (RUNS_DIR / preferred / "best_model.safetensors").is_file():
            return preferred
    if RUNS_DIR.is_dir():
        cands = [
            d for d in RUNS_DIR.iterdir()
            if d.is_dir() and ((d / "best_model.safetensors").is_file() or (d / "model.safetensors").is_file())
        ]
        if cands:
            cands.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            return cands[0].name
    return "minichess_22m_r2"


def build_level_options_html(
    bench_info: dict | None,
    default_level: int = 10,
    use_native_uci: bool = False,
) -> str:
    """Genera le <option> L1..L15 garantendo progressione Elo strettamente monotona su ogni modello."""
    if bench_info is not None:
        ref_elo = bench_info["elo"]
        ref_sims = bench_info.get("sims")
        if ref_sims:
            elo_l14 = ref_elo + 85.0 * math.log2(2400.0 / max(1, ref_sims))
        else:
            elo_l14 = ref_elo + 320.0
    else:
        elo_l14 = 2450.0

    # Scala armonicamente i livelli L1..L10 rispetto al tetto MCTS del modello
    l10_target = min(2050.0, max(1250.0, elo_l14 - 320.0))
    scale_minimax = (l10_target - 400.0) / (2050.0 - 400.0)

    opts = []
    prev_elo = 350
    for lvl in sorted(LEVEL_CONFIGS.keys()):
        cfg = LEVEL_CONFIGS[lvl]
        suffix = "+" if cfg.get("elo_plus") else ""
        detail = ""
        if cfg.get("engine") == "mcts":
            sims = 4800 if (lvl == 15 and use_native_uci) else cfg["sims"]
            detail = f" · MCTS {sims}"
            raw_elo = elo_l14 + 85.0 * math.log2(sims / 2400.0)
        else:
            raw_elo = 400.0 + (cfg["elo"] - 400.0) * scale_minimax
        est_elo = max(prev_elo + 30, int(round(raw_elo / 10.0) * 10))
        prev_elo = est_elo
        sel_attr = " selected" if lvl == default_level else ""
        opts.append(
            f'<option value="{lvl}"{sel_attr}>L{lvl} {cfg["name"]} (~{est_elo}{suffix}{detail})</option>'
        )
    opts.append('<option value="custom">Custom / Infinito (MCTS libero 50–10000)</option>')
    return "\n    ".join(opts)


def fen_material_wp(fen: str) -> float:
    sp1 = fen.find(" ")
    placement = fen[:sp1]
    side = fen[sp1 + 1]
    diff = 0
    for ch in placement:
        v = MAT_VAL.get(ch)
        if v:
            diff += v
    if side == "b":
        diff = -diff
    diff = max(-2500, min(2500, diff))
    return 1.0 / (1.0 + math.exp(-0.00368208 * diff))


def is_draw_state(board: chess.Board) -> bool:
    return (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fifty_moves()
        or board.is_seventyfive_moves()
        or board.is_fivefold_repetition()
        or board.is_repetition(3)
    )


def find_immediate_mate(board: chess.Board):
    """Ritorna la mossa di matto in 1 se esiste (controlla solo gli scacchi: velocissimo)."""
    for mv in board.legal_moves:
        if board.gives_check(mv):
            board.push(mv)
            is_mate = board.is_checkmate()
            board.pop()
            if is_mate:
                return mv
    return None


def mvv_lva(board: chess.Board, mv: chess.Move) -> int:
    v_pt = board.piece_type_at(mv.to_square)
    v_val = PIECE_ORDER[v_pt] if v_pt else (1 if board.is_en_passant(mv) else 0)
    a_pt = board.piece_type_at(mv.from_square)
    a_val = 0 if a_pt == chess.KING else (PIECE_ORDER[a_pt] if a_pt else 1)
    promo = 80 if mv.promotion == chess.QUEEN else (40 if mv.promotion else 0)
    return v_val * 10 - a_val + promo


def append_game_pgn(
    board: chess.Board,
    human_color: str,
    level,
    run_name: str,
    pgn_path=GAMES_PGN_PATH,
    result_override: str | None = None,
    termination_override: str | None = None,
):
    """Salva automaticamente la partita completata (matto, patta o resa) in games_history/human_games.pgn."""
    pgn_path = Path(pgn_path)
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    pgn_game = chess.pgn.Game.from_board(board)
    pgn_game.headers["Event"] = "MiniChess-22M Hostile Match"
    pgn_game.headers["Site"] = "Local"
    pgn_game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = "-"
    lvl_label = str(level)
    ai_name = f"MiniChess-22M ({run_name} {lvl_label})"
    if human_color == "w":
        pgn_game.headers["White"] = "Human"
        pgn_game.headers["Black"] = ai_name
    else:
        pgn_game.headers["White"] = ai_name
        pgn_game.headers["Black"] = "Human"
    pgn_game.headers["Result"] = result_override if result_override else board.result(claim_draw=True)
    pgn_game.headers["Level"] = lvl_label
    pgn_game.headers["RunName"] = run_name
    pgn_game.headers["Model"] = run_name
    if termination_override:
        pgn_game.headers["Termination"] = termination_override
    else:
        out = board.outcome(claim_draw=True)
        if out is not None:
            pgn_game.headers["Termination"] = out.termination.name

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    pgn_str = pgn_game.accept(exporter)
    with open(pgn_path, "a", encoding="utf-8") as f:
        f.write(pgn_str + "\n\n")


TERMINATION_IT = {
    chess.Termination.CHECKMATE: "Scacco matto",
    chess.Termination.STALEMATE: "Stallo",
    chess.Termination.INSUFFICIENT_MATERIAL: "Materiale insufficiente",
    chess.Termination.SEVENTYFIVE_MOVES: "Regola delle 75 mosse",
    chess.Termination.FIVEFOLD_REPETITION: "Quintupla ripetizione",
    chess.Termination.FIFTY_MOVES: "Regola delle 50 mosse",
    chess.Termination.THREEFOLD_REPETITION: "Tripla ripetizione",
    chess.Termination.VARIANT_WIN: "Vittoria variante",
    chess.Termination.VARIANT_LOSS: "Sconfitta variante",
    chess.Termination.VARIANT_DRAW: "Patta variante",
}


def get_game_status(board: chess.Board, human_color: str = "w") -> dict:
    """Valuta lo stato corrente della partita (fine partita, vincitore, motivazione in italiano, scacco)."""
    game_over = board.is_game_over(claim_draw=True)
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        game_over = True

    winner = None
    termination = ""
    if game_over:
        if outcome is None or outcome.winner is None:
            winner = "draw"
        else:
            human_side = chess.WHITE if human_color == "w" else chess.BLACK
            winner = "user" if outcome.winner == human_side else "bot"

        if outcome is not None:
            termination = TERMINATION_IT.get(
                outcome.termination,
                outcome.termination.name.replace("_", " ").capitalize(),
            )
        else:
            termination = "Patta"

    return {
        "game_over": bool(game_over),
        "winner": winner,
        "termination": termination,
        "in_check": bool(board.is_check()),
        "outcome": outcome,
    }


class _NativeUciMctsAdapter:
    """Adapter MCTS via protocollo UCI per engine_native/minichess_uci.exe (C++20 CUDA+Graph)."""

    def __init__(
        self,
        uci_exe: Path,
        onnx_path: Path,
        mat_weight: float = 0.05,
        contempt: float = 0.0,
        batch_size: int = 64,
    ):
        self.uci_exe = Path(uci_exe).resolve()
        self.onnx_path = Path(onnx_path).resolve()
        self._eng = chess.engine.SimpleEngine.popen_uci(str(self.uci_exe))
        self._eng.configure(
            {
                "ModelPath": str(self.onnx_path),
                "MatWeight": str(float(mat_weight)),
                "Contempt": str(float(contempt)),
                "BatchSize": int(batch_size),
            }
        )
        self._eng.ping()
        self._game_id = 0
        self._closed = False

    def reset_tree(self, clear_cache: bool = False) -> None:
        self._game_id += 1

    def choose_move(
        self,
        board: chess.Board,
        simulations: int = 800,
    ) -> tuple[chess.Move | None, float, float, int]:
        t0 = time.perf_counter()
        if not any(board.legal_moves):
            wp = 0.0 if board.is_check() else 0.5
            return None, wp, (time.perf_counter() - t0) * 1000.0, 0

        res = self._eng.play(
            board,
            chess.engine.Limit(nodes=max(1, int(simulations))),
            game=self._game_id,
            info=chess.engine.INFO_ALL,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        nodes = int(res.info.get("nodes", simulations))

        wp = 0.5
        score_obj = res.info.get("score")
        if score_obj is not None:
            pov = score_obj.pov(board.turn)
            if pov.is_mate():
                m = pov.mate()
                wp = 1.0 if (m is not None and m > 0) else 0.0
            else:
                cp = pov.score()
                if cp is not None:
                    cp_c = max(-4000.0, min(4000.0, float(cp)))
                    wp = 1.0 / (1.0 + math.exp(-0.00368208 * cp_c))

        return res.move, float(wp), elapsed_ms, nodes

    def close(self) -> None:
        if not self._closed and self._eng is not None:
            self._closed = True
            try:
                self._eng.quit()
            except Exception:
                pass
            self._eng = None


class HostileChessEngine:
    def __init__(
        self,
        run_name: str,
        mat_weight: float = 0.05,
        seed: int | None = None,
        n_loops_override: int | None = None,
        engine_mode: str = "auto",
    ):
        from trt_backend import load_chess_model

        torch.set_float32_matmul_precision("high")
        run_dir = RUNS_DIR / run_name
        self.run_name = run_name
        self.n_loops_override = n_loops_override
        self.engine_mode = str(engine_mode).lower().strip()
        if self.engine_mode not in ("auto", "uci", "python"):
            raise ValueError(f"Modalità engine non valida: {engine_mode!r} (ammesse: auto, uci, python)")

        weights_file = run_dir / "best_model.safetensors"
        if not weights_file.exists():
            weights_file = run_dir / "model.safetensors"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_chess_model(run_dir, n_loops_override=n_loops_override).to(self.device)
        if self.device.type == "cuda":
            self.model = self.model.to(dtype=torch.bfloat16)
        self.model.eval()
        self.bin_vals = (torch.arange(VALUE_BINS, device=self.device, dtype=torch.float32) + 0.5) / VALUE_BINS
        self.mat_weight = float(mat_weight)
        self.rng = np.random.default_rng(seed)
        self._mcts_engine = None

        self._onnx_path = run_dir / "model_fp16.onnx"
        uci_available = NATIVE_UCI_EXE.is_file() and self._onnx_path.is_file()
        if self.engine_mode == "uci" and not uci_available:
            raise FileNotFoundError(
                f"--engine uci richiesto ma mancano file nativi: "
                f"exe={NATIVE_UCI_EXE.is_file()}, onnx={self._onnx_path.is_file()} ({self._onnx_path})"
            )
        self.use_native_uci = (self.engine_mode in ("auto", "uci")) and uci_available
        self.active_mcts_label = "C++20 CUDA+Graph" if self.use_native_uci else "Python"

        nn_pct = (1.0 - self.mat_weight) * 100.0
        mat_pct = self.mat_weight * 100.0
        print(
            f"[HOSTILE ENGINE] Caricato {weights_file} ({nn_pct:.0f}% Rete Neurale + {mat_pct:.0f}% ancora materiale, "
            f"mat_weight={self.mat_weight:.2f} | MCTS={self.active_mcts_label})"
        )

    def _get_mcts_engine(self):
        """Inizializzazione lazy MCTS: usa C++20 UCI se disponibile, altrimenti BatchedMCTSEngine Python."""
        if self._mcts_engine is None:
            if self.use_native_uci:
                try:
                    self._mcts_engine = _NativeUciMctsAdapter(
                        uci_exe=NATIVE_UCI_EXE,
                        onnx_path=self._onnx_path,
                        mat_weight=self.mat_weight,
                        contempt=0.0,
                        batch_size=64,
                    )
                    print(
                        f"[HOSTILE ENGINE] MCTS nativo C++20 UCI attivato "
                        f"({NATIVE_UCI_EXE.name}, model={self._onnx_path.name}, mat_weight={self.mat_weight:.2f})"
                    )
                    return self._mcts_engine
                except Exception as exc:
                    if self.engine_mode == "uci":
                        raise
                    print(f"[HOSTILE ENGINE] Avviso: avvio UCI C++20 fallito ({exc}), fallback automatico a Python.")
                    self.use_native_uci = False
                    self.active_mcts_label = "Python"

            from trt_backend import FastChessEvaluator
            from mcts_engine import BatchedMCTSEngine

            shared_eval = FastChessEvaluator(
                run_name=self.run_name,
                backend="cudagraph",
                batch_size=32,
                mat_weight=self.mat_weight,
                model=self.model,
                n_loops_override=self.n_loops_override,
            )
            self._mcts_engine = BatchedMCTSEngine(
                run_name=self.run_name,
                backend=shared_eval.backend,
                batch_size=32,
                mat_weight=self.mat_weight,
                evaluator=shared_eval,
                n_loops_override=self.n_loops_override,
            )
            print(
                f"[HOSTILE ENGINE] MCTS Python lazy attivato su pesi condivisi "
                f"(backend={shared_eval.backend}, mat_weight={self.mat_weight:.2f})"
            )
        return self._mcts_engine

    def close(self) -> None:
        if self._mcts_engine is not None and hasattr(self._mcts_engine, "close"):
            self._mcts_engine.close()
        self._mcts_engine = None

    @torch.inference_mode()
    def eval_batch(self, fens: list[str], need_policy: bool = True, chunk_size: int = 1024):
        if not fens:
            return (np.empty((0, NUM_MOVES), dtype=np.float32) if need_policy else None), np.empty((0,), dtype=np.float32)

        # Deduplica trasposizioni sui 4 campi scacchistici canonici per evitare calcoli GPU doppi
        uniq_map = {}
        uniq_fens = []
        inv_idx = np.empty(len(fens), dtype=np.int32)
        for i, f in enumerate(fens):
            parts = f.split()
            key = f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}" if len(parts) >= 4 else f
            uid = uniq_map.get(key)
            if uid is None:
                uid = len(uniq_fens)
                uniq_map[key] = uid
                uniq_fens.append(key)
            inv_idx[i] = uid

        n_u = len(uniq_fens)
        arrs = np.stack([encode_fen_fast(f)[0] for f in uniq_fens])
        mat_wps = np.array([fen_material_wp(f) for f in uniq_fens], dtype=np.float32)

        p_chunks = [] if need_policy else None
        wp_chunks = []

        for s in range(0, n_u, chunk_size):
            x = torch.from_numpy(arrs[s : s + chunk_size]).to(self.device, dtype=torch.long)
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_logits, v_logits = self.model(x)
            else:
                p_logits, v_logits = self.model(x)
            wp = (F.softmax(v_logits, dim=-1) * self.bin_vals[None, :]).sum(dim=-1).cpu().numpy()
            wp_chunks.append(wp)
            if need_policy:
                p_chunks.append(p_logits.cpu().numpy())

        neural_wp = np.concatenate(wp_chunks, axis=0)
        blended_wp = (1.0 - self.mat_weight) * neural_wp + self.mat_weight * mat_wps
        out_wp = blended_wp[inv_idx]
        if need_policy:
            out_p = np.concatenate(p_chunks, axis=0)[inv_idx]
            return out_p, out_wp
        return None, out_wp

    @torch.inference_mode()
    def eval_value_head(self, fen: str) -> float:
        """Restituisce la pura win probability [0, 1] della Value Head neurale (senza mat_weight), prospettiva side-to-move."""
        tok, _ = encode_fen_fast(fen)
        x = torch.from_numpy(tok[None, :]).to(self.device, dtype=torch.long)
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, v_logits = self.model(x)
        else:
            _, v_logits = self.model(x)
        wp = (F.softmax(v_logits, dim=-1) * self.bin_vals[None, :]).sum(dim=-1)
        return float(wp.item())

    @staticmethod
    def _is_sound_recapture(board: chess.Board, mv: chess.Move, v_val: int, a_val: int) -> bool:
        """
        Verifica se una ricattura a q_ply 2 su recapture_sq è tatticamente valida:
        include difensori di valore superiore (es. Rxc6/Qxc6 dopo Bxc6) purché non perdano
        materiale netto rispetto allo stand-pat, evitando ricatture suicide senza q_ply 3.
        """
        if v_val > a_val or mv.promotion == chess.QUEEN:
            return True
        to_sq = mv.to_square
        stm = board.turn
        board.push(mv)
        to_mask = chess.BB_SQUARES[to_sq]
        min_opp_val = None
        for cap in board.generate_legal_captures(to_mask=to_mask):
            pt = board.piece_type_at(cap.from_square)
            val = 0 if pt == chess.KING else (PIECE_ORDER[pt] if pt else 1)
            if min_opp_val is None or val < min_opp_val:
                min_opp_val = val
        if min_opp_val is None:
            board.pop()
            return True
        still_defended = board.is_attacked_by(stm, to_sq)
        board.pop()
        if still_defended:
            return (v_val + min_opp_val) > a_val
        return False

    @staticmethod
    def _scan_tactical_candidates(
        board: chess.Board,
        max_cands: int = 3,
        recapture_sq: int | None = None,
        allow_equal_defended: bool = True,
    ):
        """
        Scansione bitboard ultraveloce di una posizione foglia (perfettamente simmetrica Bianco/Nero):
        - Se sotto scacco: genera le evasioni legali ordinate (catture > mosse di Re > blocchi leggeri) o rileva matto.
        - Se recapture_sq è specificato (q_ply 2): controlla tutte le ricatture tatticamente valide su recapture_sq e promozioni a Donna.
        - Altrimenti (q_ply 1): estrae catture vincenti (v_val > a_val), catture pari (v_val == a_val solo se casa indifesa o se q_ply 2 valuta la ricattura), catture di pezzi indifesi e promozioni a Donna.
        """
        if board.is_check():
            opp = not board.turn
            evasions = []
            for mv in board.legal_moves:
                if board.is_capture(mv) or mv.promotion:
                    sc = 100 + mvv_lva(board, mv)
                else:
                    pt = board.piece_type_at(mv.from_square)
                    if pt == chess.KING:
                        sc = 20
                    else:
                        p_val = PIECE_ORDER.get(pt, 3)
                        undef_pen = 0 if not board.is_attacked_by(opp, mv.to_square) else -15
                        sc = -p_val + undef_pen
                evasions.append((sc, mv))
            if not evasions:
                return "mate_against", []
            evasions.sort(key=lambda t: t[0], reverse=True)
            return "check", [t[1] for t in evasions[:6]]

        opp = not board.turn
        cands = []
        seen_promo = set()

        for mv in board.generate_legal_captures():
            if mv.promotion is not None and mv.promotion != chess.QUEEN:
                continue
            to_sq = mv.to_square
            if recapture_sq is not None and to_sq != recapture_sq and mv.promotion != chess.QUEEN:
                continue
            v_pt = board.piece_type_at(to_sq)
            v_val = PIECE_ORDER[v_pt] if v_pt else 1
            a_pt = board.piece_type_at(mv.from_square)
            a_val = 0 if a_pt == chess.KING else (PIECE_ORDER[a_pt] if a_pt else 1)

            if recapture_sq is not None and to_sq == recapture_sq:
                if not HostileChessEngine._is_sound_recapture(board, mv, v_val, a_val):
                    continue
            else:
                undefended = not board.is_attacked_by(opp, to_sq)
                if not (
                    mv.promotion == chess.QUEEN
                    or v_val > a_val
                    or undefended
                    or (v_val == a_val and allow_equal_defended)
                ):
                    continue

            promo_bonus = 80 if mv.promotion == chess.QUEEN else 0
            cands.append((v_val * 10 - a_val + promo_bonus, mv))
            if mv.promotion == chess.QUEEN:
                seen_promo.add(mv)

        # Promozioni a Donna quiete (spinta in 8a per il Bianco / 1a per il Nero)
        backrank = chess.BB_RANK_8 if board.turn == chess.WHITE else chess.BB_RANK_1
        pawns_near_promo = board.pawns & board.occupied_co[board.turn] & (
            chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2
        )
        if pawns_near_promo:
            for mv in board.generate_legal_moves(from_mask=pawns_near_promo, to_mask=backrank):
                if mv.promotion == chess.QUEEN and mv not in seen_promo:
                    if not board.is_attacked_by(opp, mv.to_square):
                        cands.append((85, mv))

        if not cands or max_cands <= 0:
            return "quiet", []
        cands.sort(key=lambda t: t[0], reverse=True)
        chosen = [t[1] for t in cands[:max_cands]]
        if recapture_sq is not None and chosen and all(m.to_square != recapture_sq for m in chosen):
            for _, mv in cands[max_cands:]:
                if mv.to_square == recapture_sq:
                    chosen[-1] = mv
                    break
        return "noisy", chosen

    def eval_leaves_quiescence(self, fens: list[str], max_q1: int = 3, max_q2: int = 2):
        """
        Batched Tactical Quiescence Search (2-ply tattici GPU-batched) sulle foglie finali.
        Risolve catture pendenti, ricatture, promozioni ed evasioni da scacco evitando l'effetto orizzonte.
        Ritorna (wp_per_fen_dal_punto_di_vista_del_tratto, nodi_extra_valutati).
        """
        if not fens:
            return np.empty((0,), dtype=np.float32), 0

        # Deduplica foglie identiche prima di espandere la quiescence
        uniq_map = {}
        uniq_fens = []
        inv_idx = np.empty(len(fens), dtype=np.int32)
        for i, f in enumerate(fens):
            uid = uniq_map.get(f)
            if uid is None:
                uid = len(uniq_fens)
                uniq_map[f] = uid
                uniq_fens.append(f)
            inv_idx[i] = uid

        n_u = len(uniq_fens)
        _, pat_wp = self.eval_batch(uniq_fens, need_policy=False)
        q_nodes = n_u

        out_u = pat_wp.astype(np.float32).copy()
        in_check_u = {}
        u_children = {}  # u -> list of ('term', val_for_stm) or ('q1', q1_idx)

        q1_boards = []
        q1_fens = []

        for u, fen in enumerate(uniq_fens):
            b = chess.Board(fen)
            mode, cands = self._scan_tactical_candidates(
                b, max_cands=max_q1, allow_equal_defended=(max_q2 > 0)
            )
            if mode == "mate_against":
                out_u[u] = 0.0
                continue
            if mode == "mate_for":
                out_u[u] = 0.998
                continue
            if mode == "quiet":
                continue

            in_check_u[u] = (mode == "check")
            ch_list = []
            for mv1 in cands:
                b.push(mv1)
                if b.is_checkmate():
                    ch_list.append(("term", 1.0))
                elif b.is_stalemate() or b.is_insufficient_material():
                    ch_list.append(("term", 0.5))
                else:
                    q1_idx = len(q1_fens)
                    q1_fens.append(b.fen())
                    q1_boards.append((b.copy(stack=False), mv1.to_square))
                    ch_list.append(("q1", q1_idx))
                b.pop()
            u_children[u] = ch_list

        if not q1_fens:
            for u, ch_list in u_children.items():
                vals = [val for kind, val in ch_list if kind == "term"]
                if not in_check_u[u]:
                    vals.append(float(pat_wp[u]))
                out_u[u] = max(vals) if vals else float(pat_wp[u])
            return out_u[inv_idx], q_nodes

        _, q1_pat_wp = self.eval_batch(q1_fens, need_policy=False)
        q_nodes += len(q1_fens)

        # q_ply 2: ricatture sulla casa catturata / evasioni dell'avversario (prospettiva OPP)
        q1_opp_val = q1_pat_wp.astype(np.float32).copy()
        q1_in_check = {}
        q1_children = {}
        q2_fens = []

        for j, (b1, target_sq) in enumerate(q1_boards):
            mode2, cands2 = self._scan_tactical_candidates(b1, max_cands=max_q2, recapture_sq=target_sq)
            if mode2 == "mate_against":
                q1_opp_val[j] = 0.0
                continue
            if mode2 == "mate_for":
                q1_opp_val[j] = 0.998
                continue
            if mode2 == "quiet":
                continue

            q1_in_check[j] = (mode2 == "check")
            ch2 = []
            for mv2 in cands2:
                b1.push(mv2)
                if b1.is_checkmate():
                    ch2.append(("term", 1.0))
                elif b1.is_stalemate() or b1.is_insufficient_material():
                    ch2.append(("term", 0.5))
                else:
                    q2_idx = len(q2_fens)
                    q2_fens.append(b1.fen())
                    ch2.append(("q2", q2_idx))
                b1.pop()
            q1_children[j] = ch2

        if q2_fens:
            _, q2_stm_wp = self.eval_batch(q2_fens, need_policy=False)
            q_nodes += len(q2_fens)
        else:
            q2_stm_wp = np.empty((0,), dtype=np.float32)

        for j, ch2 in q1_children.items():
            opp_vals = []
            for kind, ref in ch2:
                opp_vals.append(ref if kind == "term" else (1.0 - float(q2_stm_wp[ref])))
            if not q1_in_check[j]:
                opp_vals.append(float(q1_pat_wp[j]))
            q1_opp_val[j] = max(opp_vals) if opp_vals else float(q1_pat_wp[j])

        for u, ch_list in u_children.items():
            stm_vals = []
            for kind, ref in ch_list:
                stm_vals.append(ref if kind == "term" else (1.0 - float(q1_opp_val[ref])))
            if not in_check_u[u]:
                stm_vals.append(float(pat_wp[u]))
            out_u[u] = max(stm_vals) if stm_vals else float(pat_wp[u])

        return out_u[inv_idx], q_nodes

    def _select_moves(self, board: chess.Board, p_row: np.ndarray, k_pol: int, max_total: int, full_checks: bool = True):
        """Seleziona scacchi + migliori catture (MVV-LVA) + top mosse della policy neurale."""
        is_w = (board.turn == chess.WHITE)
        checks = []
        captures = []
        all_pol = []

        for mv in board.legal_moves:
            pscore = _legal_move_logit(board, mv, is_w, p_row)
            all_pol.append((pscore, mv))
            if board.is_capture(mv) or mv.promotion is not None:
                if full_checks and board.gives_check(mv):
                    checks.append((mvv_lva(board, mv), pscore, mv))
                else:
                    captures.append((mvv_lva(board, mv), pscore, mv))
            elif full_checks and board.gives_check(mv):
                checks.append((-5, pscore, mv))

        all_pol.sort(key=lambda t: t[0], reverse=True)
        if not full_checks:
            for pscore, mv in all_pol[:8]:
                if not board.is_capture(mv) and board.gives_check(mv):
                    checks.append((-5, pscore, mv))

        checks.sort(key=lambda t: (t[0], t[1]), reverse=True)
        captures.sort(key=lambda t: (t[0], t[1]), reverse=True)

        chosen = []
        seen = set()

        # 1) Scacchi prioritari (max 4)
        for _, _, mv in checks[:4]:
            if mv not in seen:
                chosen.append(mv)
                seen.add(mv)

        # 2) Migliori catture/promozioni (max 5)
        for _, _, mv in captures[:5]:
            if mv not in seen and len(chosen) < max_total:
                chosen.append(mv)
                seen.add(mv)

        # 3) Top policy neurale fino a riempire max_total
        added_pol = 0
        for _, mv in all_pol:
            if mv not in seen:
                chosen.append(mv)
                seen.add(mv)
                added_pol += 1
                if len(chosen) >= max_total and added_pol >= min(k_pol, 2):
                    break

        return chosen if chosen else [t[1] for t in all_pol[:max_total]]

    def choose_move(self, board: chess.Board, level: int = 10, custom_sims: int | None = None):
        """
        15 livelli progressivi calibrati + modalità Custom/Infinito (50..10000 sims):
        - L1..L3: Rete pura 1-ply con temperatura decrescente (1.2, 0.6, 0.15)
        - L4..L5: 2-ply completo (L4 no Quiescence, L5 con Quiescence)
        - L6..L7: 3-ply GPU (L6 no Quiescence, L7 con Quiescence)
        - L8..L10: 4-ply GPU + Quiescence con beam crescente (L8 stretto, L9 medio, L10 massimo)
        - L11..L15: MCTS/PUCT GPU-batched (400 / 800 / 1600 / 2400 / 4000 simulazioni) con pesi condivisi
        - custom_sims: MCTS libero da 50 a 10000 simulazioni
        """
        t0 = time.perf_counter()
        if custom_sims is not None:
            sims = max(50, min(10000, int(custom_sims)))
            return self._get_mcts_engine().choose_move(board, simulations=sims)
        lvl = max(1, min(15, int(level)))
        cfg = LEVEL_CONFIGS[lvl]
        if cfg.get("engine") == "mcts":
            sims = 4800 if (lvl == 15 and self.use_native_uci) else cfg["sims"]
            return self._get_mcts_engine().choose_move(board, simulations=sims)
        depth = cfg["depth"]
        use_q = cfg["quiesce"]

        nodes = 0
        legal = list(board.legal_moves)
        if not legal:
            return None, 0.5, 0.0, 0
        if len(legal) == 1:
            _, wp_forced = self.eval_batch([board.fen()], need_policy=False)
            return legal[0], float(wp_forced[0]), (time.perf_counter() - t0) * 1000.0, 1

        # =====================================================================
        # L1–L3: Rete pura 1-ply con campionamento a temperatura calibrata
        # =====================================================================
        if depth == 1:
            p_root, wp_root = self.eval_batch([board.fen()], need_policy=True)
            is_w = (board.turn == chess.WHITE)
            p_row = p_root[0]
            logits = np.empty(len(legal), dtype=np.float64)
            for idx, mv in enumerate(legal):
                logits[idx] = _legal_move_logit(board, mv, is_w, p_row)

            temp = max(1e-3, float(cfg["temp"]))
            scaled = (logits - logits.max()) / temp
            probs = np.exp(np.clip(scaled, -60.0, 0.0))
            probs /= probs.sum()
            choice_idx = int(self.rng.choice(len(legal), p=probs))
            return legal[choice_idx], float(wp_root[0]), (time.perf_counter() - t0) * 1000.0, 1

        # Matto in 1 immediato per L4..L10
        m1 = find_immediate_mate(board)
        if m1 is not None:
            return m1, 1.0, (time.perf_counter() - t0) * 1000.0, len(legal)

        # =====================================================================
        # STAGE 1: Sweep 2-ply completo su TUTTE le mosse legali dell'AI
        # =====================================================================
        terminal_scores = {}
        surviving_1 = []
        fens_1 = []

        for mv1 in legal:
            board.push(mv1)
            nodes += 1
            if is_draw_state(board):
                terminal_scores[mv1] = 0.495
            elif find_immediate_mate(board) is not None:
                terminal_scores[mv1] = 0.0  # L'avversario ha matto in 1 -> scarta!
            else:
                surviving_1.append(mv1)
                fens_1.append(board.fen())
            board.pop()

        if not surviving_1:
            best_mv = max(terminal_scores, key=terminal_scores.get)
            return best_mv, terminal_scores[best_mv], (time.perf_counter() - t0) * 1000.0, nodes

        p1_all, _ = self.eval_batch(fens_1, need_policy=True)
        nodes += len(fens_1)

        # Espande Ply 2 (risposte avversario) per tutte le mosse legali sopravvissute
        fens_2 = []
        ply2_map = {}   # mv1 -> list of (mv2, term_val_or_None, fen2_idx_or_None)
        max_mv2_s1 = 10
        for i, mv1 in enumerate(surviving_1):
            board.push(mv1)
            cand2 = self._select_moves(board, p1_all[i], k_pol=6, max_total=max_mv2_s1)
            entries = []
            for mv2 in cand2:
                board.push(mv2)
                if board.is_checkmate():
                    entries.append((mv2, 0.0, None))
                elif is_draw_state(board):
                    entries.append((mv2, 0.5, None))
                else:
                    entries.append((mv2, None, len(fens_2)))
                    fens_2.append(board.fen())
                board.pop()
            ply2_map[mv1] = entries
            board.pop()

        if depth == 2:
            if use_q:
                wp2_all, q_nodes = self.eval_leaves_quiescence(fens_2)
                nodes += q_nodes
            else:
                _, wp2_all = self.eval_batch(fens_2, need_policy=False)
                nodes += len(fens_2)

            scores_2ply = dict(terminal_scores)
            for mv1 in surviving_1:
                vals = [term if term is not None else float(wp2_all[fidx]) for _, term, fidx in ply2_map[mv1]]
                scores_2ply[mv1] = min(vals) if vals else 0.5
            best_mv = max(scores_2ply, key=scores_2ply.get)
            return best_mv, scores_2ply[best_mv], (time.perf_counter() - t0) * 1000.0, nodes

        # Per L6..L10 serve anche la policy sulle posizioni di Ply 2
        p2_all, wp2_all = self.eval_batch(fens_2, need_policy=True)
        nodes += len(fens_2)

        scores_1 = dict(terminal_scores)
        for mv1 in surviving_1:
            vals = [term if term is not None else float(wp2_all[fidx]) for _, term, fidx in ply2_map[mv1]]
            scores_1[mv1] = min(vals) if vals else 0.5

        # =====================================================================
        # STAGE 2: Vero 3-ply GPU sui migliori candidati di Stage 1 (L6..L10)
        # =====================================================================
        surviving_1.sort(key=lambda m: scores_1[m], reverse=True)
        beam1 = cfg["beam1"]
        max_mv2 = cfg["max_mv2"]
        max_mv3 = cfg["max_mv3"]
        top_mv1 = surviving_1[:beam1]

        fens_3 = []
        tree3 = {}  # mv1 -> list of (mv2, term_score_or_None, list_of_mv3_entries)

        for mv1 in top_mv1:
            board.push(mv1)
            raw_entries = ply2_map[mv1]
            scored_e2 = [(term if term is not None else float(wp2_all[fidx]), mv2, term, fidx) for mv2, term, fidx in raw_entries]
            scored_e2.sort(key=lambda t: t[0])

            mv2_nodes = []
            for _, mv2, term, fidx in scored_e2[:max_mv2]:
                if term is not None:
                    mv2_nodes.append((mv2, term, []))
                    continue
                board.push(mv2)
                if find_immediate_mate(board) is not None:
                    mv2_nodes.append((mv2, 0.995, []))
                    board.pop()
                    continue

                cand3 = self._select_moves(board, p2_all[fidx], k_pol=4, max_total=max_mv3, full_checks=True)
                mv3_entries = []
                for mv3 in cand3:
                    board.push(mv3)
                    if board.is_checkmate():
                        mv3_entries.append((mv3, 1.0, None))
                    elif is_draw_state(board):
                        mv3_entries.append((mv3, 0.495, None))
                    elif find_immediate_mate(board) is not None:
                        mv3_entries.append((mv3, 0.005, None))
                    else:
                        mv3_entries.append((mv3, None, len(fens_3)))
                        fens_3.append(board.fen())
                    board.pop()
                mv2_nodes.append((mv2, None, mv3_entries))
                board.pop()

            tree3[mv1] = mv2_nodes
            board.pop()

        if depth == 3:
            if use_q:
                wp3_all, q_nodes = self.eval_leaves_quiescence(fens_3)
                nodes += q_nodes
            else:
                _, wp3_all = self.eval_batch(fens_3, need_policy=False)
                nodes += len(fens_3)

            # A Ply 3 tocca all'avversario -> AI score = 1.0 - wp3
            final_scores = dict(terminal_scores)
            for mv1 in top_mv1:
                mv2_vals = []
                for mv2, term2, mv3_entries in tree3[mv1]:
                    if term2 is not None:
                        mv2_vals.append(term2)
                    else:
                        mv3_vals = [t3 if t3 is not None else (1.0 - float(wp3_all[i3])) for _, t3, i3 in mv3_entries]
                        mv2_vals.append(max(mv3_vals) if mv3_vals else 0.5)
                final_scores[mv1] = min(mv2_vals) if mv2_vals else scores_1[mv1]
            best_mv = max(final_scores, key=final_scores.get)
            return best_mv, final_scores[best_mv], (time.perf_counter() - t0) * 1000.0, nodes

        # =====================================================================
        # STAGE 3 (L8–L10): Vero 4-ply GPU Batched + Quiescence con beam calibrato
        # =====================================================================
        p3_all, wp3_all = self.eval_batch(fens_3, need_policy=True)
        nodes += len(fens_3)

        top_mv3_k = cfg["top_mv3"]
        max_mv4 = cfg["max_mv4"]
        fens_4 = []
        tree4 = {}

        for mv1 in top_mv1:
            board.push(mv1)
            for mv2, term2, mv3_entries in tree3[mv1]:
                if term2 is not None:
                    continue
                board.push(mv2)
                term3_scores = [t3 for _, t3, _ in mv3_entries if t3 is not None]
                non_term3 = [(1.0 - float(wp3_all[i3]), mv3, i3) for mv3, t3, i3 in mv3_entries if t3 is None]
                non_term3.sort(key=lambda t: t[0], reverse=True)

                mv3_exp = []
                for _, mv3, i3 in non_term3[:top_mv3_k]:
                    board.push(mv3)
                    cand4 = self._select_moves(board, p3_all[i3], k_pol=3, max_total=max_mv4, full_checks=True)
                    mv4_entries = []
                    for mv4 in cand4:
                        board.push(mv4)
                        if board.is_checkmate():
                            mv4_entries.append((0.0, None))
                        elif is_draw_state(board):
                            mv4_entries.append((0.5, None))
                        elif find_immediate_mate(board) is not None:
                            mv4_entries.append((0.995, None))
                        else:
                            mv4_entries.append((None, len(fens_4)))
                            fens_4.append(board.fen())
                        board.pop()
                    mv3_exp.append((mv3, mv4_entries))
                    board.pop()

                tree4[(mv1, mv2)] = (max(term3_scores) if term3_scores else None, mv3_exp)
                board.pop()
            board.pop()

        if use_q:
            wp4_all, q_nodes = self.eval_leaves_quiescence(fens_4)
            nodes += q_nodes
        else:
            _, wp4_all = self.eval_batch(fens_4, need_policy=False)
            nodes += len(fens_4)

        # Backpropagation Minimax 4-ply (a Ply 4 tocca all'AI -> AI score = wp4)
        final_scores = dict(terminal_scores)
        for mv1 in top_mv1:
            mv2_vals = []
            for mv2, term2, _ in tree3[mv1]:
                if term2 is not None:
                    mv2_vals.append(term2)
                    continue
                best_term3, mv3_exp = tree4[(mv1, mv2)]
                mv3_vals = [best_term3] if best_term3 is not None else []
                for _, mv4_entries in mv3_exp:
                    mv4_vals = [t4 if t4 is not None else float(wp4_all[i4]) for t4, i4 in mv4_entries]
                    if mv4_vals:
                        mv3_vals.append(min(mv4_vals))
                mv2_vals.append(max(mv3_vals) if mv3_vals else 0.5)
            final_scores[mv1] = min(mv2_vals) if mv2_vals else scores_1[mv1]

        best_mv = max(final_scores, key=final_scores.get)
        return best_mv, final_scores[best_mv], (time.perf_counter() - t0) * 1000.0, nodes


def normalize_user_eval(white_wp: float, human_color: str) -> tuple[float, int]:
    """
    Normalizza la probabilità di vittoria dal punto di vista dell'utente (`human_color`: 'w' o 'b')
    e calcola il punteggio equivalente in centipedoni (`user_cp`, positivo = vantaggio utente).
    """
    w_wp = min(1.0, max(0.0, float(white_wp)))
    is_white = str(human_color).lower() != "b"
    user_wp = w_wp if is_white else (1.0 - w_wp)
    p = min(0.9995, max(0.0005, user_wp))
    user_cp = int(round(max(-4000.0, min(4000.0, math.log(p / (1.0 - p)) / 0.00368208))))
    return user_wp, user_cp


# =============================================================================
# SCACCHIERA WEB INTERATTIVA (15 LIVELLI + CUSTOM MCTS + SALVATAGGIO PGN)
# =============================================================================
HTML_HOSTILE = """<!doctype html>
<html lang="it"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:system-ui,sans-serif;background:#111318;color:#eef;display:flex;flex-wrap:wrap;gap:28px;justify-content:center;align-items:flex-start;padding:24px;margin:0}
#board-wrap{position:relative;display:inline-block;flex-shrink:0}
#board{display:grid;grid-template-columns:repeat(8,72px);grid-template-rows:repeat(8,72px);border:4px solid #dc2626;user-select:none;box-shadow:0 12px 40px rgba(220,38,38,.25)}
.sq{width:72px;height:72px;display:flex;align-items:center;justify-content:center;font-size:48px;cursor:pointer;position:relative}
.sq .piece{position:relative;z-index:2;line-height:1}
.light{background:#f0d9b5;color:#111}.dark{background:#b58863;color:#111}
.sel{outline:3px solid #38bdf8;outline-offset:-3px}.last{box-shadow:inset 0 0 0 4px rgba(250,204,21,.85)}
.in-check{box-shadow:inset 0 0 0 3px #ef4444;background-color:rgba(239,68,68,0.14)}
.hint::after{content:"";width:18px;height:18px;border-radius:50%;background:rgba(220,38,38,.6);position:absolute;z-index:1}
#promo-bar{display:none;position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:#181c24;border:2px solid #38bdf8;border-radius:12px;padding:12px 14px;z-index:25;box-shadow:0 14px 36px rgba(0,0,0,.78);text-align:center}
#promo-bar.show{display:block}
#promo-bar .promo-title{font-size:13px;color:#cbd5e1;margin-bottom:8px;font-weight:700}
#promo-bar .promo-btns{display:flex;gap:8px;justify-content:center}
#promo-bar button{width:54px;height:54px;padding:0;margin:0;font-size:34px;background:#272d38;border:1px solid #475569;border-radius:8px;line-height:1}
#promo-bar button:hover{background:#334155;border-color:#38bdf8}
#promo-bar .promo-cancel{width:100%;height:auto;font-size:12px;padding:6px;margin-top:8px;background:#374151}
#gameover-toast{position:absolute;top:16px;left:50%;transform:translate(-50%,-10px);opacity:0;pointer-events:none;transition:opacity .45s ease,transform .35s ease;z-index:20;background:rgba(17,20,28,.94);border:2px solid #4b5563;border-radius:12px;padding:12px 24px;text-align:center;min-width:260px;box-shadow:0 12px 32px rgba(0,0,0,.65);cursor:pointer}
#gameover-toast.show{opacity:1;transform:translate(-50%,0);pointer-events:auto}
#gameover-toast.win{border-color:#22c55e}
#gameover-toast.loss{border-color:#ef4444}
#gameover-toast.draw{border-color:#facc15}
#toast-title{font-size:22px;font-weight:900;letter-spacing:1px}
#toast-title.win{color:#4ade80}
#toast-title.loss{color:#f87171}
#toast-title.draw{color:#fde047}
#toast-sub{font-size:14px;color:#e5e7eb;margin-top:3px}
.panel{width:360px;background:#1b1f27;padding:20px;border-radius:12px;border:1px solid #2e3440;box-sizing:border-box}
.elo-pill{display:inline-block;margin:2px 0 6px;padding:4px 10px;border-radius:999px;background:#262c38;color:#93c5fd;font-size:12px;font-weight:700;border:1px solid #3b4456}
.engine-bar{display:flex;justify-content:space-between;align-items:center;gap:8px;margin:0 0 10px;padding:5px 10px;border-radius:8px;background:#141821;border:1px solid #2e3440;font-size:12px;color:#cbd5e1}
.engine-tag{font-weight:800;color:#4ade80}
.engine-tag.py{color:#fbbf24}
#last-nps{font-family:monospace;font-weight:700;color:#38bdf8}
#check-slot{height:38px;display:flex;align-items:center;justify-content:center;margin:6px 0}
#check-badge{visibility:hidden;opacity:0;transition:opacity .15s ease;background:#dc2626;color:#fff;font-weight:900;font-size:15px;letter-spacing:2px;padding:5px 18px;border-radius:999px;border:1px solid #fecaca}
#check-badge.show{visibility:visible;opacity:1}
#result-badge{display:none;margin:10px 0;padding:12px 14px;border-radius:10px;border:2px solid #4b5563;background:#141821;text-align:center}
#result-badge.show{display:block}
#result-badge.win{border-color:#22c55e}
#result-badge.loss{border-color:#ef4444}
#result-badge.draw{border-color:#facc15}
#result-title{font-size:20px;font-weight:900;letter-spacing:.5px}
#result-title.win{color:#4ade80}
#result-title.loss{color:#f87171}
#result-title.draw{color:#fde047}
#result-sub{font-size:13px;color:#d1d5db;margin:4px 0 10px}
.bar-wrap{height:18px;background:#333;border-radius:9px;overflow:hidden;margin:10px 0}
#bar{height:100%;width:50%;background:#e2e8f0;transition:width .25s,background-color .25s}
button,select,input{width:100%;padding:10px;margin:6px 0;border-radius:8px;border:0;font-size:14px;box-sizing:border-box}
button{background:#dc2626;color:#fff;font-weight:700;font-size:15px;cursor:pointer}
select,input{background:#272d38;color:#fff}
.btn-row{display:flex;gap:8px}
.btn-row button{flex:1}
.btn-secondary{background:#374151}
.btn-resign{background:#7f1d1d;font-size:13px;padding:8px}
#custom-sims-wrap{display:none;background:#141821;border:1px solid #374151;border-radius:8px;padding:8px 10px;margin:4px 0 8px}
#custom-sims-wrap.show{display:block}
#custom-sims-wrap label{font-size:12px;color:#cbd5e1;display:block;margin-bottom:4px}
#status{margin:10px 0;font-size:13px;min-height:42px;color:#fca5a5}
#log{font-family:monospace;font-size:13px;max-height:210px;overflow:auto;background:#0e1015;padding:10px;border-radius:8px}
@media (max-width: 980px){body{flex-direction:column;align-items:center}.panel{width:min(584px,100%)}}
</style></head><body>
<div id="board-wrap">
  <div id="board"></div>
  <div id="promo-bar">
    <div class="promo-title">Scegli pezzo di promozione</div>
    <div class="promo-btns">
      <button onclick="pickPromo('q')" title="Donna">♕</button>
      <button onclick="pickPromo('n')" title="Cavallo">♘</button>
      <button onclick="pickPromo('r')" title="Torre">♖</button>
      <button onclick="pickPromo('b')" title="Alfiere">♗</button>
    </div>
    <button class="promo-cancel" onclick="cancelPromo()">Annulla</button>
  </div>
  <div id="gameover-toast" onclick="hideToast()" title="Clicca per chiudere">
    <div id="toast-title"></div>
    <div id="toast-sub"></div>
  </div>
</div>
<div class="panel">
  <h2 style="margin:0 0 4px;color:#f87171">__TITLE__</h2>
  <div class="elo-pill">__ELO_BADGE__</div>
  <div class="engine-bar">
    <span>Motore: <span id="engine-label" class="engine-tag __ENGINE_CLS__">__ENGINE_LABEL__</span></span>
    <span>NPS: <span id="last-nps">—</span></span>
  </div>
  <div id="check-slot"><div id="check-badge">SCACCO!</div></div>
  <div id="result-badge">
    <div id="result-title"></div>
    <div id="result-sub"></div>
    <button onclick="newGame(human)">Nuova Partita</button>
  </div>
  <div>Valutazione (Tu): <b id="wp">50.0%</b> <span id="cp" style="font-size:12px;color:#94a3b8">(+0.00)</span></div>
  <div class="bar-wrap"><div id="bar"></div></div>
  <label for="level">Livello di forza (L1–L15 / Custom):</label>
  <select id="level" onchange="onLevelChange()">
    __LEVEL_OPTIONS__
  </select>
  <div id="custom-sims-wrap">
    <label for="custom-sims">Simulazioni MCTS personalizzate (50 – 10000):</label>
    <input id="custom-sims" type="number" min="50" max="10000" step="50" value="3200">
  </div>
  <div class="btn-row">
    <button onclick="newGame('w')">Nuova (Bianco)</button>
    <button onclick="newGame('b')" class="btn-secondary">Nuova (Nero)</button>
  </div>
  <button id="resign-btn" class="btn-resign" onclick="resignGame()">Abbandona (Resa)</button>
  <div id="status">Tocca a te!</div>
  <div id="log"></div>
</div>
<script>
const P={P:'♙',N:'♘',B:'♗',R:'♖',Q:'♕',K:'♔',p:'♟',n:'♞',b:'♝',r:'♜',q:'♛',k:'♚'};
let state=null, sel=null, human='w', busy=false, toastTimer=null, toastShownForGame=false, pendingPromoBase=null, reqSeq=0;
async function api(path, body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return r.json();}
function cancelPromo(){
  pendingPromoBase=null;
  document.getElementById('promo-bar').classList.remove('show');
}
async function pickPromo(piece){
  if(!pendingPromoBase||busy)return;
  const mv=pendingPromoBase+piece;
  cancelPromo();
  await submitMove(mv);
}
async function submitMove(mv){
  if(!state||state.game_over||state.over||busy)return;
  sel=null; busy=true;
  const seq=++reqSeq;
  document.getElementById('status').textContent='MiniChess sta calcolando...';
  try{
    const nextState=await api('/move',Object.assign({uci:mv},getLevelPayload()));
    if(seq!==reqSeq) return;
    state=nextState;
  }finally{
    if(seq===reqSeq) busy=false;
  }
  render();
}
function getLevelPayload(){
  const val=document.getElementById('level').value;
  if(val==='custom'){
    let sims=parseInt(document.getElementById('custom-sims').value,10);
    if(isNaN(sims)) sims=3200;
    sims=Math.max(50,Math.min(10000,sims));
    document.getElementById('custom-sims').value=sims;
    return {level:'custom',custom_sims:sims};
  }
  return {level:parseInt(val,10),custom_sims:null};
}
function onLevelChange(){
  const isCustom=document.getElementById('level').value==='custom';
  document.getElementById('custom-sims-wrap').classList.toggle('show',isCustom);
}
function hideToast(){
  if(toastTimer){clearTimeout(toastTimer);toastTimer=null;}
  document.getElementById('gameover-toast').classList.remove('show');
}
function updateGameOverUI(){
  const badge=document.getElementById('result-badge');
  const rTitle=document.getElementById('result-title');
  const rSub=document.getElementById('result-sub');
  const toast=document.getElementById('gameover-toast');
  const tTitle=document.getElementById('toast-title');
  const tSub=document.getElementById('toast-sub');
  const resignBtn=document.getElementById('resign-btn');
  if(!state||!state.game_over){
    badge.className='';
    hideToast();
    toastShownForGame=false;
    resignBtn.disabled=false;
    resignBtn.style.opacity='1';
    return;
  }
  resignBtn.disabled=true;
  resignBtn.style.opacity='0.45';
  const term=state.termination||'';
  let cls='draw', titleText='PARTITA PATTA', subText=term||'Patta';
  if(state.winner==='user'){
    cls='win';
    titleText='HAI VINTO!';
    subText=term==='Scacco matto'?'Scacco matto al bot':(term||'Vittoria!');
  }else if(state.winner==='bot'){
    cls='loss';
    titleText='HA VINTO IL BOT!';
    subText=term==='Scacco matto'?'Scacco matto!':(term||'Sconfitta!');
  }
  badge.className='show '+cls;
  rTitle.className=cls;
  rTitle.textContent=titleText;
  rSub.textContent=subText;

  if(!toastShownForGame){
    toastShownForGame=true;
    toast.className=cls+' show';
    tTitle.className=cls;
    tTitle.textContent=titleText;
    tSub.textContent=subText;
    if(toastTimer) clearTimeout(toastTimer);
    toastTimer=setTimeout(()=>{toast.classList.remove('show');toastTimer=null;},3500);
  }
}
function render(){
  const bd=document.getElementById('board'); bd.innerHTML='';
  const fenParts=state.fen.split(' ');
  const rows=fenParts[0].split('/');
  const turn=fenParts[1];
  const kingInCheckChar=state.in_check?(turn==='w'?'K':'k'):'';
  const grid=[];
  for(const row of rows){const arr=[];for(const c of row){if(c>='1'&&c<='8')for(let i=0;i<+c;i++)arr.push('');else arr.push(c);}grid.push(arr);}
  const rOrder=human==='w'?[0,1,2,3,4,5,6,7]:[7,6,5,4,3,2,1,0];
  const fOrder=human==='w'?[0,1,2,3,4,5,6,7]:[7,6,5,4,3,2,1,0];
  const isOver=Boolean(state.game_over||state.over);
  if(isOver) sel=null;
  const hints=new Set((!isOver&&sel)?state.legal.filter(m=>m.startsWith(sel)).map(m=>m.slice(2,4)):[]);
  for(const r of rOrder){for(const f of fOrder){
    const sq='abcdefgh'[f]+(8-r), piece=grid[r][f], d=document.createElement('div');
    const isKingCheck=kingInCheckChar&&piece===kingInCheckChar;
    d.className='sq '+((r+f)%2?'dark':'light')+(sel===sq?' sel':'')+(hints.has(sq)?' hint':'')+(state.last&&(state.last.startsWith(sq)||state.last.slice(2,4)===sq)?' last':'')+(isKingCheck?' in-check':'');
    if(P[piece]){
      const sp=document.createElement('span');
      sp.className='piece';
      sp.textContent=P[piece];
      d.appendChild(sp);
    }
    d.onclick=()=>onClick(sq); bd.appendChild(d);
  }}
  const checkBadge=document.getElementById('check-badge');
  checkBadge.classList.toggle('show',Boolean(state.in_check&&!isOver));
  const userWp=(typeof state.user_wp==='number')?state.user_wp:(human==='b'?(1.0-state.white_wp):state.white_wp);
  const userCp=(typeof state.user_cp==='number')?state.user_cp:0;
  const pct=(userWp*100).toFixed(1)+'%';
  const wpEl=document.getElementById('wp');
  const cpEl=document.getElementById('cp');
  const barEl=document.getElementById('bar');
  wpEl.textContent=pct;
  const pawns=(userCp/100).toFixed(2);
  cpEl.textContent='('+(userCp>=0?'+':'')+pawns+')';
  barEl.style.width=pct;
  if(userWp>0.52){
    barEl.style.background='#22c55e';
    wpEl.style.color='#4ade80';
  }else if(userWp<0.48){
    barEl.style.background='#ef4444';
    wpEl.style.color='#f87171';
  }else{
    barEl.style.background='#e2e8f0';
    wpEl.style.color='#eef';
  }
  if(state.engine_label){
    const el=document.getElementById('engine-label');
    el.textContent=state.engine_label;
    el.classList.toggle('py', state.engine_label==='Python');
  }
  document.getElementById('last-nps').textContent=(state.last_nps && state.last_nps>0)?(Math.round(state.last_nps).toLocaleString('it-IT')+' NPS'):'—';
  document.getElementById('status').textContent=state.msg;
  document.getElementById('log').textContent=state.pgn;
  updateGameOverUI();
}
async function onClick(sq){
  if(!state||state.game_over||state.over||busy)return;
  if(pendingPromoBase){cancelPromo();}
  if(sel){
    const base=sel+sq;
    if(state.legal.includes(base+'q')){
      pendingPromoBase=base;
      document.getElementById('promo-bar').classList.add('show');
      return;
    }
    if(state.legal.includes(base)){
      await submitMove(base);
      return;
    }
  }
  sel = state.legal.some(m=>m.startsWith(sq)) ? sq : null;
  render();
}
async function resignGame(){
  if(!state||state.game_over||state.over||busy)return;
  cancelPromo();
  busy=true;
  const seq=++reqSeq;
  try{
    const nextState=await api('/resign',getLevelPayload());
    if(seq!==reqSeq) return;
    state=nextState;
  }finally{
    if(seq===reqSeq) busy=false;
  }
  render();
}
async function newGame(col){
  cancelPromo();
  human=col; sel=null; toastShownForGame=false; busy=true;
  const seq=++reqSeq;
  hideToast();
  try{
    const nextState=await api('/new',Object.assign({color:col},getLevelPayload()));
    if(seq!==reqSeq) return;
    state=nextState;
  }finally{
    if(seq===reqSeq) busy=false;
  }
  render();
}
onLevelChange();
newGame('w');
</script></body></html>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, default=_default_run_name())
    p.add_argument(
        "--engine",
        type=str,
        choices=["auto", "uci", "python"],
        default="auto",
        help="Motore MCTS: auto (C++20 UCI se disponibile, altrimenti Python), uci o python (default: auto)",
    )
    p.add_argument("--mat_weight", type=float, default=0.05, help="Peso dell'ancora materiale (default: 0.05)")
    p.add_argument("--n_loops", type=int, default=None, help="Override n_loops per modelli LoopRes")
    p.add_argument("--port", type=int, default=5050)
    args = p.parse_args()

    engine = HostileChessEngine(
        args.run_name,
        mat_weight=args.mat_weight,
        n_loops_override=args.n_loops,
        engine_mode=args.engine,
    )
    atexit.register(engine.close)
    bench_info = load_run_bench_elo(args.run_name)
    if bench_info is not None:
        ref_tag = f"MCTS {bench_info['sims']}" if bench_info.get("sims") else f"L{bench_info.get('level', '?')}"
        elo_badge = f"Elo stimato modello: ~{bench_info['elo']:.0f} ± {bench_info['ci95']:.0f} ({ref_tag})"
    else:
        elo_badge = "Elo stimato modello: non ancora calibrato"
    level_options_html = build_level_options_html(
        bench_info,
        default_level=10,
        use_native_uci=engine.use_native_uci,
    )
    engine_cls = "" if engine.use_native_uci else "py"
    html_page = (
        HTML_HOSTILE
        .replace("__TITLE__", f"MiniChess-22M HOSTILE ({args.run_name})")
        .replace("__ELO_BADGE__", elo_badge)
        .replace("__ENGINE_LABEL__", engine.active_mcts_label)
        .replace("__ENGINE_CLS__", engine_cls)
        .replace("__LEVEL_OPTIONS__", level_options_html)
    )
    game = {
        "board": chess.Board(),
        "last": "",
        "white_wp": 0.5,
        "moves": [],
        "human_color": "w",
        "level_label": "L10",
        "last_nps": 0,
        "saved": False,
        "resigned": False,
    }

    def parse_level_request(body: dict):
        raw_lvl = body.get("level", 10)
        raw_sims = body.get("custom_sims")
        if str(raw_lvl).lower() == "custom" or raw_sims is not None:
            sims = max(50, min(10000, int(raw_sims if raw_sims is not None else 3200)))
            return 15, sims, f"Custom-MCTS-{sims}"
        lvl = max(1, min(15, int(raw_lvl)))
        return lvl, None, f"L{lvl}"

    def make_state(msg: str):
        b = game["board"]
        if game["resigned"]:
            res = "0-1" if game["human_color"] == "w" else "1-0"
            game["white_wp"] = 0.0 if game["human_color"] == "w" else 1.0
            if not game["saved"] and len(b.move_stack) > 0:
                append_game_pgn(
                    b,
                    game["human_color"],
                    game["level_label"],
                    args.run_name,
                    result_override=res,
                    termination_override="RESIGNATION",
                )
                game["saved"] = True
            saved_sfx = " — Salvata in games_history/human_games.pgn" if len(b.move_stack) > 0 else ""
            msg = f"Partita finita: {res} (Resa){saved_sfx}"
            user_wp, user_cp = normalize_user_eval(game["white_wp"], game["human_color"])
            return {
                "fen": b.fen(),
                "legal": [],
                "last": game["last"],
                "white_wp": game["white_wp"],
                "user_wp": user_wp,
                "user_cp": user_cp,
                "human_color": game["human_color"],
                "over": True,
                "game_over": True,
                "winner": "bot",
                "termination": "Resa",
                "in_check": bool(b.is_check()),
                "msg": msg,
                "pgn": " ".join(game["moves"]),
                "engine_label": engine.active_mcts_label,
                "last_nps": game["last_nps"],
            }

        status = get_game_status(b, game["human_color"])
        over = status["game_over"]
        out = status["outcome"]
        if over:
            res = b.result(claim_draw=True)
            if out is not None and out.winner is not None:
                game["white_wp"] = 1.0 if out.winner == chess.WHITE else 0.0
            else:
                game["white_wp"] = 0.5
            if not game["saved"] and len(b.move_stack) > 0:
                append_game_pgn(b, game["human_color"], game["level_label"], args.run_name)
                game["saved"] = True
            msg = f"Partita finita: {res} ({status['termination']}) — Salvata in games_history/human_games.pgn"
        user_wp, user_cp = normalize_user_eval(game["white_wp"], game["human_color"])
        return {
            "fen": b.fen(),
            "legal": [] if over else [m.uci() for m in b.legal_moves],
            "last": game["last"],
            "white_wp": game["white_wp"],
            "user_wp": user_wp,
            "user_cp": user_cp,
            "human_color": game["human_color"],
            "over": over,
            "game_over": over,
            "winner": status["winner"],
            "termination": status["termination"],
            "in_check": status["in_check"],
            "msg": msg,
            "pgn": " ".join(game["moves"]),
            "engine_label": engine.active_mcts_label,
            "last_nps": game["last_nps"],
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html_page.encode("utf-8"))

        def do_POST(self):
            try:
                raw_len = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(raw_len).decode("utf-8")) if raw_len > 0 else {}
            except (ValueError, json.JSONDecodeError):
                body = {}
            lvl, custom_sims, lvl_label = parse_level_request(body)
            if self.path == "/new":
                if engine._mcts_engine is not None:
                    engine._mcts_engine.reset_tree(clear_cache=False)
                game["board"] = chess.Board()
                game["last"] = ""
                game["moves"] = []
                game["white_wp"] = 0.5
                game["human_color"] = "b" if body.get("color") == "b" else "w"
                game["level_label"] = lvl_label
                game["last_nps"] = 0
                game["saved"] = False
                game["resigned"] = False
                msg = "Tocca a te!"
                if game["human_color"] == "b" and not game["board"].is_game_over(claim_draw=True):
                    mv, wp, ms, nodes = engine.choose_move(game["board"], level=lvl, custom_sims=custom_sims)
                    if mv is not None and mv in game["board"].legal_moves:
                        game["moves"].append(game["board"].san(mv))
                        game["board"].push(mv)
                        game["last"] = mv.uci()
                        game["white_wp"] = wp
                        nps = int(round(nodes / max(1e-6, ms / 1000.0))) if ms > 0 else 0
                        game["last_nps"] = nps
                        msg = f"AI ({lvl_label}): {mv.uci()} | {nodes:,} posizioni in {ms:.0f} ms ({nps:,} NPS)"
                resp = make_state(msg)
            elif self.path == "/resign":
                game["level_label"] = lvl_label
                if not game["board"].is_game_over(claim_draw=True):
                    game["resigned"] = True
                resp = make_state("Hai abbandonato la partita.")
            elif self.path == "/move":
                b = game["board"]
                game["level_label"] = lvl_label
                if game["resigned"] or b.is_game_over(claim_draw=True) or b.outcome(claim_draw=True) is not None:
                    resp = make_state("Partita già conclusa.")
                else:
                    try:
                        mv = chess.Move.from_uci(str(body.get("uci", "")))
                    except ValueError:
                        mv = None
                    if mv is not None and mv in b.legal_moves:
                        game["moves"].append(b.san(mv))
                        b.push(mv)
                        game["last"] = mv.uci()
                        msg = "Tocca a te!"
                        # Controllo immediato subito dopo la mossa dell'utente (prima di chiamare il motore AI)
                        after_user = get_game_status(b, game["human_color"])
                        if not after_user["game_over"]:
                            ai_turn_white = (b.turn == chess.WHITE)
                            ai_mv, wp, ms, nodes = engine.choose_move(b, level=lvl, custom_sims=custom_sims)
                            if ai_mv is not None and ai_mv in b.legal_moves:
                                game["moves"].append(b.san(ai_mv))
                                b.push(ai_mv)
                                game["last"] = ai_mv.uci()
                                game["white_wp"] = wp if ai_turn_white else (1.0 - wp)
                                nps = int(round(nodes / max(1e-6, ms / 1000.0))) if ms > 0 else 0
                                game["last_nps"] = nps
                                msg = f"AI ({lvl_label}): {ai_mv.uci()} | {nodes:,} posizioni in {ms:.0f} ms ({nps:,} NPS)"
                            # Controllo immediato subito dopo la mossa del bot
                            _ = get_game_status(b, game["human_color"])
                        resp = make_state(msg)
                    else:
                        resp = make_state("Mossa illegale.")
            else:
                resp = {}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    url = f"http://127.0.0.1:{args.port}"
    print(f"[PLAY HOSTILE] Scacchiera attiva su {url} | Motore MCTS: {engine.active_mcts_label} (Ctrl+C per chiudere)")
    webbrowser.open(url)
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
