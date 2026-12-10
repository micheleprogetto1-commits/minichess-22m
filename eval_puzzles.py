import argparse
import gc
import json
import math
import time
from datetime import datetime
from pathlib import Path

import chess
import chess.engine
import numpy as np

from mcts_engine import BatchedMCTSEngine, extract_legal_logits
from minichess import BASE_DIR, NUM_MOVES, RUNS_DIR, SEQ_LEN
from trt_backend import FastChessEvaluator, encode_board_fast


RATING_BUCKETS = [
    ("<1000", 0, 1000),
    ("1000-1500", 1000, 1500),
    ("1500-2000", 1500, 2000),
    ("2000-2500", 2000, 2500),
    ("2500+", 2500, 100_000),
]

TOP_THEMES = ("mateIn1", "mateIn2", "fork", "pin", "sacrifice", "endgame")


def parse_bool(val: str) -> bool:
    s = str(val).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Valore booleano non valido: {val!r}")


def _normalize_themes(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [t for t in raw.split() if t]
    return [str(t) for t in raw if t]


def _normalize_moves(raw) -> list[str]:
    if isinstance(raw, str):
        return [m for m in raw.split() if m]
    return [str(m) for m in raw if m]


def load_puzzles(parquet_path: Path, n: int) -> tuple[list[dict], str]:
    """
    Carica fino a `n` puzzle da parquet locale; in mancanza del file fa fallback
    a `datasets.load_dataset("Lichess/chess-puzzles", split="train")`.
    """
    puzzles: list[dict] = []
    if parquet_path.is_file():
        import pyarrow.parquet as pq

        cols = ["FEN", "Moves", "Rating", "Themes"]
        schema_names = set(pq.read_schema(parquet_path).names)
        if "PuzzleId" in schema_names:
            cols.insert(0, "PuzzleId")
        table = pq.read_table(parquet_path, columns=cols)
        if n > 0 and table.num_rows > n:
            table = table.slice(0, n)

        fens = table["FEN"].to_pylist()
        moves_col = table["Moves"].to_pylist()
        ratings = table["Rating"].to_pylist()
        themes_col = table["Themes"].to_pylist()
        ids = table["PuzzleId"].to_pylist() if "PuzzleId" in schema_names else [str(i) for i in range(len(fens))]

        for pid, fen, mv_raw, rating, th_raw in zip(ids, fens, moves_col, ratings, themes_col):
            moves = _normalize_moves(mv_raw)
            if len(moves) < 2:
                continue
            puzzles.append(
                {
                    "id": str(pid),
                    "fen": str(fen),
                    "moves": moves,
                    "rating": int(rating),
                    "themes": _normalize_themes(th_raw),
                }
            )
        return puzzles, str(parquet_path)

    from datasets import load_dataset

    print(
        f"[PUZZLES] File locale non trovato ({parquet_path}). "
        'Fallback a HuggingFace datasets ("Lichess/chess-puzzles", split="train")...',
        flush=True,
    )
    ds = load_dataset("Lichess/chess-puzzles", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if n > 0 and len(puzzles) >= n:
            break
        moves = _normalize_moves(row["Moves"])
        if len(moves) < 2:
            continue
        puzzles.append(
            {
                "id": str(row.get("PuzzleId", idx)),
                "fen": str(row["FEN"]),
                "moves": moves,
                "rating": int(row["Rating"]),
                "themes": _normalize_themes(row.get("Themes")),
            }
        )
    return puzzles, "hf://Lichess/chess-puzzles"


def estimate_puzzle_mle_elo(ratings: list[int], solved_flags: list[bool]) -> tuple[float, float]:
    """
    Stima il Lichess Puzzle Elo tramite Maximum Likelihood logistico:
        P(solve_i | E) = 1 / (1 + 10^((R_i - E) / 400))
    Restituisce (elo_stimato, ci95_half_width).
    """
    n = len(ratings)
    if n == 0:
        return 0.0, 0.0

    r_arr = np.asarray(ratings, dtype=np.float64)
    total_solved = float(sum(1 for s in solved_flags if s))
    # Clamp leggero agli estremi 0% o 100% per garantire stima finita
    adj_solved = min(n - 0.25, max(0.25, total_solved))

    lo, hi = 200.0, 4000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        expected = float(np.sum(1.0 / (1.0 + np.power(10.0, (r_arr - mid) / 400.0))))
        if expected < adj_solved:
            lo = mid
        else:
            hi = mid
    est = 0.5 * (lo + hi)

    ln10_400 = math.log(10.0) / 400.0
    probs = 1.0 / (1.0 + np.power(10.0, (r_arr - est) / 400.0))
    fisher = float(np.sum(probs * (1.0 - probs))) * (ln10_400 ** 2)
    se = (1.0 / math.sqrt(fisher)) if fisher > 1e-12 else 150.0
    return round(est, 1), round(1.96 * se, 1)


def _check_move_correct(
    board: chess.Board,
    chosen: chess.Move,
    expected: chess.Move,
) -> tuple[bool, bool]:
    """
    Verifica la mossa dell'AI secondo le regole ufficiali Lichess:
      - esatta se `chosen == expected`;
      - altrimenti, se `chosen` dà scacco matto immediato (`board.is_checkmate()`),
        è comunque corretta e risolve immediatamente il puzzle.
    Restituisce (is_correct, delivered_checkmate).
    """
    if chosen == expected:
        board.push(chosen)
        is_mate = board.is_checkmate()
        board.pop()
        return True, is_mate

    board.push(chosen)
    is_mate = board.is_checkmate()
    board.pop()
    if is_mate:
        return True, True
    return False, False


def eval_policy_mode(
    puzzles: list[dict],
    run_name: str,
    batch_size: int = 128,
    backend: str = "cudagraph",
    n_loops: int | None = None,
) -> dict:
    """
    Valuta la rete neurale pura (depth-0, 0 nodi MCTS) in wave-batch GPU
    con mascheramento mosse legali e fix simmetrico arrocco max(e1g1, e1h1).
    """
    n_puzzles = len(puzzles)
    evaluator = FastChessEvaluator(
        run_name=run_name,
        backend=backend,
        batch_size=batch_size,
        mat_weight=0.0,
        n_loops_override=n_loops,
    )
    active_backend = evaluator.backend

    solved = [False] * n_puzzles
    move1_ok = [False] * n_puzzles
    ai_is_white = [True] * n_puzzles
    total_ai_evals = 0

    t0 = time.perf_counter()
    try:
        # Inizializza le scacchiere applicando la mossa avversaria iniziale Moves[0]
        active: list[tuple[int, chess.Board, list[chess.Move], int]] = []
        for idx, p in enumerate(puzzles):
            board = chess.Board(p["fen"])
            moves = [chess.Move.from_uci(u) for u in p["moves"]]
            board.push(moves[0])
            ai_is_white[idx] = (board.turn == chess.WHITE)
            active.append((idx, board, moves, 1))

        chunk_size = max(batch_size * 16, 1024)
        wave = 0
        while active:
            wave += 1
            next_active: list[tuple[int, chess.Board, list[chess.Move], int]] = []

            for start in range(0, len(active), chunk_size):
                chunk = active[start : start + chunk_size]
                boards = [item[1] for item in chunk]
                policy_logits, _ = evaluator.eval_boards(boards, deduplicate=False)
                total_ai_evals += len(chunk)

                for i, (pidx, board, moves, step_idx) in enumerate(chunk):
                    legal_moves = list(board.legal_moves)
                    if not legal_moves:
                        continue

                    logits = extract_legal_logits(board, legal_moves, policy_logits[i])
                    chosen = legal_moves[int(np.argmax(logits))]
                    expected = moves[step_idx]

                    is_ok, is_mate = _check_move_correct(board, chosen, expected)
                    if step_idx == 1:
                        move1_ok[pidx] = is_ok

                    if not is_ok:
                        continue

                    if is_mate or (step_idx + 1 >= len(moves)):
                        solved[pidx] = True
                        continue

                    # Applica la mossa dell'AI e la risposta avversaria successiva
                    board.push(expected)
                    board.push(moves[step_idx + 1])
                    if step_idx + 2 >= len(moves):
                        solved[pidx] = True
                    else:
                        next_active.append((pidx, board, moves, step_idx + 2))

            active = next_active
    finally:
        evaluator.close()
        del evaluator
        gc.collect()

    elapsed_s = time.perf_counter() - t0
    return {
        "solved": solved,
        "move1_ok": move1_ok,
        "ai_is_white": ai_is_white,
        "elapsed_s": elapsed_s,
        "total_ai_moves": total_ai_evals,
        "total_nodes": total_ai_evals,
        "backend": active_backend,
    }


class TensorRTPlanEvaluator:
    """Valutatore TensorRT 11.5 (.plan) con CUDA Graphs per BatchedMCTSEngine."""

    BUCKETS = (1, 8, 16, 24, 32, 48, 64)

    def __init__(self, plan_path: Path, mat_weight: float = 0.05):
        import tensorrt as trt
        import torch

        self._torch = torch
        self._trt = trt
        self.plan_path = Path(plan_path).resolve()
        if not self.plan_path.is_file():
            raise FileNotFoundError(f"File TensorRT .plan non trovato: {self.plan_path}")
        self.mat_weight = float(mat_weight)
        self.backend = f"trt_plan({self.plan_path.name})"

        dtype_map = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT64: torch.int64,
            trt.DataType.BOOL: torch.bool,
        }
        if hasattr(trt.DataType, "BF16"):
            dtype_map[trt.DataType.BF16] = torch.bfloat16

        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.plan_path.read_bytes())
        self._ctx = self._engine.create_execution_context()
        self._stream = torch.cuda.Stream()
        self._in_dt = dtype_map[self._engine.get_tensor_dtype("board_tokens")]
        self._graphs: dict[int, tuple] = {}

        for bs in self.BUCKETS:
            x = torch.zeros((bs, SEQ_LEN), dtype=self._in_dt, device="cuda")
            self._ctx.set_input_shape("board_tokens", (bs, SEQ_LEN))
            self._ctx.set_tensor_address("board_tokens", x.data_ptr())
            outs = {}
            for idx in range(self._engine.num_io_tensors):
                name = self._engine.get_tensor_name(idx)
                if name == "board_tokens":
                    continue
                shape = tuple(self._ctx.get_tensor_shape(name))
                dt = dtype_map[self._engine.get_tensor_dtype(name)]
                t = torch.empty(shape, dtype=dt, device="cuda")
                self._ctx.set_tensor_address(name, t.data_ptr())
                outs[name] = t
            with torch.cuda.stream(self._stream):
                for _ in range(3):
                    self._ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            self._stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self._stream):
                self._ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            self._stream.synchronize()
            self._graphs[bs] = (g, x, outs["policy_logits"], outs["value_wp"])

    @staticmethod
    def _pick_bucket(n: int) -> int:
        for b in TensorRTPlanEvaluator.BUCKETS:
            if n <= b:
                return b
        return 64

    @staticmethod
    def _material_wp(board: chess.Board) -> float:
        vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
        w_mat = sum(len(board.pieces(pt, chess.WHITE)) * v for pt, v in vals.items())
        b_mat = sum(len(board.pieces(pt, chess.BLACK)) * v for pt, v in vals.items())
        diff = (w_mat - b_mat) if board.turn == chess.WHITE else (b_mat - w_mat)
        return 1.0 / (1.0 + math.exp(-0.25 * diff))

    def eval_boards(self, boards: list[chess.Board], deduplicate: bool = False) -> tuple[np.ndarray, np.ndarray]:
        n = len(boards)
        if n == 0:
            return np.empty((0, NUM_MOVES), dtype=np.float32), np.empty((0,), dtype=np.float32)

        pol_out = np.empty((n, NUM_MOVES), dtype=np.float32)
        val_out = np.empty((n,), dtype=np.float32)
        torch = self._torch

        for start in range(0, n, 64):
            chunk = boards[start : start + 64]
            m = len(chunk)
            bs = self._pick_bucket(m)
            g, x_buf, p_buf, v_buf = self._graphs[bs]
            tok = np.zeros((bs, SEQ_LEN), dtype=np.int64)
            for i, b in enumerate(chunk):
                enc = encode_board_fast(b)
                tok[i] = enc[0] if isinstance(enc, tuple) else enc
            with torch.cuda.stream(self._stream):
                x_buf.copy_(torch.from_numpy(tok).to(dtype=self._in_dt))
                g.replay()
            self._stream.synchronize()
            pol_out[start : start + m] = p_buf[:m].float().cpu().numpy()
            wp = v_buf[:m].float().cpu().numpy()
            if self.mat_weight > 0.0:
                for i, b in enumerate(chunk):
                    wp[i] = (1.0 - self.mat_weight) * wp[i] + self.mat_weight * self._material_wp(b)
            val_out[start : start + m] = wp

        return pol_out, val_out

    def close(self) -> None:
        self._graphs.clear()
        self._ctx = None
        self._engine = None
        self._runtime = None


def eval_trt_plan_mcts_mode(
    puzzles: list[dict],
    run_name: str,
    trt_path: Path,
    sims: int = 800,
    batch_size: int = 32,
) -> dict:
    """Valuta un file TensorRT 11.5 (.plan) via BatchedMCTSEngine sui puzzle Lichess."""
    evaluator = TensorRTPlanEvaluator(trt_path, mat_weight=0.05)
    engine = BatchedMCTSEngine(
        run_name=run_name,
        backend="trt",
        batch_size=batch_size,
        mat_weight=0.05,
        evaluator=evaluator,
    )

    n_puzzles = len(puzzles)
    solved = [False] * n_puzzles
    move1_ok = [False] * n_puzzles
    ai_is_white = [True] * n_puzzles
    total_ai_moves = 0
    total_nodes = 0

    t0 = time.perf_counter()
    log_every = max(1, min(100, n_puzzles // 5))
    try:
        for idx, p in enumerate(puzzles):
            engine.reset_tree(clear_cache=True)
            board = chess.Board(p["fen"])
            moves = [chess.Move.from_uci(u) for u in p["moves"]]
            board.push(moves[0])
            ai_is_white[idx] = (board.turn == chess.WHITE)

            step_idx = 1
            puzzle_solved = False
            while step_idx < len(moves):
                chosen, _, _, evals = engine.choose_move(board, simulations=sims)
                total_ai_moves += 1
                total_nodes += max(sims, int(evals))

                expected = moves[step_idx]
                if chosen is None or chosen not in board.legal_moves:
                    is_ok, is_mate = False, False
                else:
                    is_ok, is_mate = _check_move_correct(board, chosen, expected)

                if step_idx == 1:
                    move1_ok[idx] = is_ok
                if not is_ok:
                    break
                if is_mate or (step_idx + 1 >= len(moves)):
                    puzzle_solved = True
                    break

                board.push(expected)
                board.push(moves[step_idx + 1])
                step_idx += 2
                if step_idx >= len(moves):
                    puzzle_solved = True
                    break

            solved[idx] = puzzle_solved
            done = idx + 1
            if done % log_every == 0 or done == n_puzzles:
                cur_solved = sum(1 for s in solved[:done] if s)
                dt = max(time.perf_counter() - t0, 1e-9)
                print(
                    f"  [TRT-MCTS] {done:5d}/{n_puzzles} | Risolti: {cur_solved}/{done} "
                    f"({100.0 * cur_solved / done:5.1f}%) | {dt:6.1f}s ({done / dt:5.2f} puz/s)",
                    flush=True,
                )
        elapsed_s = time.perf_counter() - t0
    finally:
        engine.close()
        gc.collect()

    return {
        "solved": solved,
        "move1_ok": move1_ok,
        "ai_is_white": ai_is_white,
        "elapsed_s": elapsed_s,
        "total_ai_moves": total_ai_moves,
        "total_nodes": total_nodes,
        "backend": evaluator.backend,
    }


def eval_uci_mode(
    puzzles: list[dict],
    run_name: str,
    sims: int = 800,
    batch_size: int = 32,
    early_stop: bool = True,
    uci_exe_path: Path | None = None,
    n_loops: int | None = None,
) -> dict:
    """
    Valuta il motore nativo C++20 `engine_native/minichess_uci.exe`
    riutilizzando una singola sessione UCI (`ucinewgame` tra un puzzle e l'altro).
    """
    uci_exe = (uci_exe_path or (BASE_DIR / "engine_native" / "minichess_uci.exe")).resolve()
    if not uci_exe.is_file():
        raise FileNotFoundError(f"Eseguibile motore UCI nativo non trovato: {uci_exe}")

    onnx_model = (RUNS_DIR / run_name / "model_fp16.onnx").resolve()
    if not onnx_model.is_file():
        from export_onnx import export_and_verify

        print(f"[PUZZLES] model_fp16.onnx assente in {onnx_model.parent}, esportazione automatica...", flush=True)
        export_and_verify(run_name=run_name, out_path=onnx_model, n_loops=n_loops)

    n_puzzles = len(puzzles)
    solved = [False] * n_puzzles
    move1_ok = [False] * n_puzzles
    ai_is_white = [True] * n_puzzles
    total_ai_moves = 0
    total_nodes = 0

    engine = chess.engine.SimpleEngine.popen_uci(str(uci_exe))
    try:
        engine.configure(
            {
                "ModelPath": str(onnx_model),
                "BatchSize": int(batch_size),
                "EarlyStop": bool(early_stop),
            }
        )
        engine.ping()

        t0 = time.perf_counter()
        log_every = max(1, min(100, n_puzzles // 10))
        for idx, p in enumerate(puzzles):
            board = chess.Board(p["fen"])
            moves = [chess.Move.from_uci(u) for u in p["moves"]]
            board.push(moves[0])
            ai_is_white[idx] = (board.turn == chess.WHITE)

            step_idx = 1
            puzzle_solved = False
            while step_idx < len(moves):
                res = engine.play(
                    board,
                    chess.engine.Limit(nodes=sims),
                    game=idx,  # Cambia ad ogni puzzle -> invia automaticamente `ucinewgame`
                    info=chess.engine.INFO_ALL,
                )
                total_ai_moves += 1
                total_nodes += int(res.info.get("nodes", sims))

                chosen = res.move
                expected = moves[step_idx]
                if chosen is None or chosen not in board.legal_moves:
                    is_ok, is_mate = False, False
                else:
                    is_ok, is_mate = _check_move_correct(board, chosen, expected)

                if step_idx == 1:
                    move1_ok[idx] = is_ok

                if not is_ok:
                    break

                if is_mate or (step_idx + 1 >= len(moves)):
                    puzzle_solved = True
                    break

                board.push(expected)
                board.push(moves[step_idx + 1])
                step_idx += 2
                if step_idx >= len(moves):
                    puzzle_solved = True
                    break

            solved[idx] = puzzle_solved

            done = idx + 1
            if done % log_every == 0 or done == n_puzzles:
                cur_solved = sum(1 for s in solved[:done] if s)
                dt = max(time.perf_counter() - t0, 1e-9)
                print(
                    f"  [UCI] {done:5d}/{n_puzzles} | Risolti: {cur_solved}/{done} ({100.0 * cur_solved / done:5.1f}%) "
                    f"| {dt:6.1f}s ({done / dt:5.2f} puz/s)",
                    flush=True,
                )

        elapsed_s = time.perf_counter() - t0
    finally:
        try:
            engine.quit()
        except Exception:
            pass

    return {
        "solved": solved,
        "move1_ok": move1_ok,
        "ai_is_white": ai_is_white,
        "elapsed_s": elapsed_s,
        "total_ai_moves": total_ai_moves,
        "total_nodes": total_nodes,
        "backend": f"uci_native({uci_exe.name})",
    }


def compute_metrics(puzzles: list[dict], eval_out: dict) -> dict:
    n = len(puzzles)
    solved = eval_out["solved"]
    move1_ok = eval_out["move1_ok"]
    ai_is_white = eval_out["ai_is_white"]

    n_solved = sum(1 for s in solved if s)
    n_move1 = sum(1 for m in move1_ok if m)
    ratings = [p["rating"] for p in puzzles]
    mle_elo, mle_ci95 = estimate_puzzle_mle_elo(ratings, solved)

    # Breakdown per fascia di Rating
    by_rating: dict[str, dict] = {}
    for label, lo, hi in RATING_BUCKETS:
        idxs = [i for i, p in enumerate(puzzles) if lo <= p["rating"] < hi]
        cnt = len(idxs)
        s_cnt = sum(1 for i in idxs if solved[i])
        m1_cnt = sum(1 for i in idxs if move1_ok[i])
        by_rating[label] = {
            "count": cnt,
            "solved": s_cnt,
            "solved_pct": round(100.0 * s_cnt / cnt, 2) if cnt else 0.0,
            "move1_correct": m1_cnt,
            "move1_pct": round(100.0 * m1_cnt / cnt, 2) if cnt else 0.0,
        }

    # Breakdown per top temi tattici
    by_theme: dict[str, dict] = {}
    for theme in TOP_THEMES:
        idxs = [i for i, p in enumerate(puzzles) if theme in p["themes"]]
        cnt = len(idxs)
        s_cnt = sum(1 for i in idxs if solved[i])
        m1_cnt = sum(1 for i in idxs if move1_ok[i])
        by_theme[theme] = {
            "count": cnt,
            "solved": s_cnt,
            "solved_pct": round(100.0 * s_cnt / cnt, 2) if cnt else 0.0,
            "move1_correct": m1_cnt,
            "move1_pct": round(100.0 * m1_cnt / cnt, 2) if cnt else 0.0,
        }

    # Diagnostica colore (Bianco vs Nero) per verifica assenza bug di flip
    by_side: dict[str, dict] = {}
    for side_lbl, is_w in (("white", True), ("black", False)):
        idxs = [i for i in range(n) if ai_is_white[i] == is_w]
        cnt = len(idxs)
        s_cnt = sum(1 for i in idxs if solved[i])
        m1_cnt = sum(1 for i in idxs if move1_ok[i])
        by_side[side_lbl] = {
            "count": cnt,
            "solved": s_cnt,
            "solved_pct": round(100.0 * s_cnt / cnt, 2) if cnt else 0.0,
            "move1_correct": m1_cnt,
            "move1_pct": round(100.0 * m1_cnt / cnt, 2) if cnt else 0.0,
        }

    elapsed_s = max(float(eval_out["elapsed_s"]), 1e-9)
    total_ai_moves = int(eval_out["total_ai_moves"])
    total_nodes = int(eval_out["total_nodes"])

    return {
        "n_puzzles": n,
        "solved": n_solved,
        "solved_pct": round(100.0 * n_solved / n, 2) if n else 0.0,
        "move1_correct": n_move1,
        "move1_pct": round(100.0 * n_move1 / n, 2) if n else 0.0,
        "puzzle_elo_mle": mle_elo,
        "puzzle_elo_ci95": mle_ci95,
        "by_rating": by_rating,
        "by_theme": by_theme,
        "by_side": by_side,
        "timing": {
            "elapsed_s": round(elapsed_s, 3),
            "puzzles_per_sec": round(n / elapsed_s, 2),
            "total_ai_moves": total_ai_moves,
            "ms_per_move": round((elapsed_s * 1000.0) / max(1, total_ai_moves), 3),
            "total_nodes": total_nodes,
            "nps": round(total_nodes / elapsed_s, 1),
        },
    }


def print_summary(report: dict, out_path: Path) -> None:
    m = report["metrics"]
    t = m["timing"]
    print("=" * 78)
    hdr_extra = (
        f"sims={report['sims']}, B={report['batch_size']}, early_stop={report['early_stop']}"
        if report["mode"] == "uci"
        else f"B={report['batch_size']}, backend={report['backend']}"
    )
    print(f"[LICHESS PUZZLES] Run={report['run_name']} | Mode={report['mode']} ({hdr_extra})")
    print(f"                  Dataset={report['dataset']} | N={m['n_puzzles']:,}")
    print("-" * 78)
    print(f"  Puzzle risolti totali : {m['solved']:6,d} / {m['n_puzzles']:,d}  ({m['solved_pct']:6.2f}%)")
    print(f"  Mossa #1 esatta       : {m['move1_correct']:6,d} / {m['n_puzzles']:,d}  ({m['move1_pct']:6.2f}%)")
    print(f"  Lichess Puzzle Elo    : {m['puzzle_elo_mle']:6.1f}  +/- {m['puzzle_elo_ci95']:.1f}  (95% CI, MLE logistico)")
    w_s, b_s = m["by_side"]["white"], m["by_side"]["black"]
    print(
        f"  Colore AI             : Bianco {w_s['solved_pct']:5.1f}% ({w_s['solved']}/{w_s['count']}) | "
        f"Nero {b_s['solved_pct']:5.1f}% ({b_s['solved']}/{b_s['count']})"
    )
    print(
        f"  Tempo / Velocita'     : {t['elapsed_s']:.2f}s | {t['puzzles_per_sec']:.1f} puz/s | "
        f"{t['ms_per_move']:.2f} ms/mossa | {t['nps']:,.0f} NPS"
    )
    print("-" * 78)
    print("  Breakdown per fascia di Rating:")
    print(f"    {'Fascia':<12s} | {'Puzzle':>7s} | {'Risolti':>15s} | {'Mossa #1':>15s}")
    for label, _, _ in RATING_BUCKETS:
        b = m["by_rating"][label]
        print(
            f"    {label:<12s} | {b['count']:7,d} | {b['solved']:6,d} ({b['solved_pct']:5.1f}%) | "
            f"{b['move1_correct']:6,d} ({b['move1_pct']:5.1f}%)"
        )
    print("-" * 78)
    print("  Breakdown per top temi tattici:")
    print(f"    {'Tema':<12s} | {'Puzzle':>7s} | {'Risolti':>15s} | {'Mossa #1':>15s}")
    for theme in TOP_THEMES:
        b = m["by_theme"][theme]
        print(
            f"    {theme:<12s} | {b['count']:7,d} | {b['solved']:6,d} ({b['solved_pct']:5.1f}%) | "
            f"{b['move1_correct']:6,d} ({b['move1_pct']:5.1f}%)"
        )
    print("-" * 78)
    print(f"  Report salvato in: {out_path}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valutazione checkpoint MiniChess (v1 e v2) sui puzzle ufficiali Lichess."
    )
    parser.add_argument("--run_name", type=str, required=True, help="Nome checkpoint in runs/ (es. minichess_v2_2d_r1)")
    parser.add_argument("--mode", type=str, default="policy", choices=["policy", "uci"], help="Modalità valutazione")
    parser.add_argument("--n", type=int, default=10000, help="Numero di puzzle da valutare (default: 10000)")
    parser.add_argument("--sims", type=int, default=800, help="Simulazioni MCTS per mossa in modalità uci (default: 800)")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size GPU (default: 128 in policy, 32 in uci)",
    )
    parser.add_argument(
        "--early_stop",
        type=parse_bool,
        default=True,
        help="Abilita EarlyStop nel motore UCI nativo (default: true)",
    )
    parser.add_argument(
        "--parquet",
        type=str,
        default="data_chess/lichess_puzzles_10k.parquet",
        help="Percorso parquet puzzle Lichess (fallback automatico a HuggingFace datasets)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["onnx", "trt", "cudagraph", "eager"],
        help="Backend inferenza: {onnx,trt} in modalità uci (default: onnx); {cudagraph,trt,eager} in policy (default: cudagraph)",
    )
    parser.add_argument(
        "--trt_path",
        type=str,
        default=None,
        help="Percorso esplicito al file TensorRT .plan quando --backend trt",
    )
    parser.add_argument(
        "--uci_exe",
        type=str,
        default=str(BASE_DIR / "engine_native" / "minichess_uci.exe"),
        help="Percorso eseguibile UCI nativo per modalità uci",
    )
    parser.add_argument(
        "--n_loops",
        type=int,
        default=None,
        help="Override opzionale n_loops per checkpoint LoopRes",
    )
    args = parser.parse_args()

    batch_size = args.batch_size if args.batch_size is not None else (128 if args.mode == "policy" else 32)

    parquet_path = Path(args.parquet)
    if not parquet_path.is_absolute():
        parquet_path = BASE_DIR / parquet_path

    puzzles, dataset_src = load_puzzles(parquet_path, args.n)
    if not puzzles:
        raise RuntimeError("Nessun puzzle caricato.")

    if args.mode == "policy":
        policy_backend = args.backend if args.backend in ("cudagraph", "trt", "eager") else "cudagraph"
        eval_out = eval_policy_mode(
            puzzles=puzzles,
            run_name=args.run_name,
            batch_size=batch_size,
            backend=policy_backend,
            n_loops=args.n_loops,
        )
    else:
        uci_backend = args.backend or ("trt" if args.trt_path else "onnx")
        if uci_backend == "trt":
            trt_plan = (
                Path(args.trt_path)
                if args.trt_path
                else (RUNS_DIR / args.run_name / "model_fp16.plan")
            )
            if not trt_plan.is_absolute():
                trt_plan = BASE_DIR / trt_plan
            eval_out = eval_trt_plan_mcts_mode(
                puzzles=puzzles,
                run_name=args.run_name,
                trt_path=trt_plan,
                sims=args.sims,
                batch_size=batch_size,
            )
        else:
            eval_out = eval_uci_mode(
                puzzles=puzzles,
                run_name=args.run_name,
                sims=args.sims,
                batch_size=batch_size,
                early_stop=args.early_stop,
                uci_exe_path=Path(args.uci_exe),
                n_loops=args.n_loops,
            )

    metrics = compute_metrics(puzzles, eval_out)

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / f"puzzles_{args.mode}_{len(puzzles)}.json"

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": args.run_name,
        "mode": args.mode,
        "backend": eval_out["backend"],
        "dataset": dataset_src,
        "n_requested": args.n,
        "batch_size": batch_size,
        "sims": args.sims if args.mode == "uci" else 0,
        "early_stop": args.early_stop if args.mode == "uci" else None,
        "metrics": metrics,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report, out_path)


if __name__ == "__main__":
    main()
