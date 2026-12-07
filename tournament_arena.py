import gc
import json
import math
import time
import argparse
from datetime import datetime
from itertools import combinations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
ARENA_PGN_PATH = BASE_DIR / "games_history" / "arena_tournament.pgn"
ARENA_REPORT_PATH = RUNS_DIR / "arena_report.json"
NATIVE_UCI_EXE = BASE_DIR / "engine_native" / "minichess_uci.exe"


class _UciArenaEngine:
    """Wrapper UCI per engine_native/minichess_uci.exe compatibile con play_arena_game()."""

    def __init__(
        self,
        uci_exe: Path,
        onnx_path: Path,
        mat_weight: float = 0.05,
        contempt: float = 0.08,
        batch_size: int = 64,
    ):
        import chess.engine

        self._eng = chess.engine.SimpleEngine.popen_uci(str(Path(uci_exe).resolve()))
        self._eng.configure(
            {
                "ModelPath": str(Path(onnx_path).resolve()),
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

    def choose_move(self, board, simulations: int = 800):
        import chess.engine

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

# Stesse 5 aperture bilanciate standard di bench_elo.py
BALANCED_OPENINGS = [
    ("Italian Game",          ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]),
    ("Queen's Gambit Decl.",  ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"]),
    ("Open Sicilian",         ["e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6"]),
    ("Caro-Kann Exchange",    ["e2e4", "c7c6", "d2d4", "d7d5", "e4d5", "c6d5"]),
    ("Four Knights English",  ["c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6"]),
]

# Aperture tattiche acute a rotazione per gli spareggi Armageddon
ARMAGEDDON_OPENINGS = [
    ("Sicilian Najdorf",      ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]),
    ("King's Indian Defense", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6"]),
    ("Grunfeld Defense",      ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5", "e2e4", "d5c3", "b2c3", "f8g7"]),
]

# Tappe architetturali principali in ordine di priorità (dalla più recente/significativa)
MILESTONE_KEYWORDS = (
    "r8_final",
    "r7_30m",
    "r6_spatial12",
    "r5_loopres",
    "r4",
    "r3c",
    "r2",
    "r1",
)


def _best_bench_elo(run_dir: Path) -> tuple[float | None, str]:
    """Legge l'eventuale migliore estimated_elo_mle da bench_elo_*.json nella cartella della run."""
    best_elo = None
    best_tag = ""
    for jf in sorted(run_dir.glob("bench_elo_*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        elo = data.get("estimated_elo_mle")
        if elo is not None and (best_elo is None or float(elo) > best_elo):
            best_elo = float(elo)
            sims = data.get("sims")
            lvl = data.get("level")
            best_tag = f"MCTS-{sims}" if sims else f"L{lvl}"
    return best_elo, best_tag


def discover_valid_runs(runs_dir: Path = RUNS_DIR) -> list[dict]:
    """Rileva tutte le run valide contenenti best_model.safetensors, ordinate per data di modifica decrescente."""
    if not runs_dir.is_dir():
        return []
    found = []
    for d in runs_dir.iterdir():
        if not d.is_dir():
            continue
        weights = d / "best_model.safetensors"
        if not weights.is_file():
            continue
        stat = weights.stat()
        elo, elo_tag = _best_bench_elo(d)
        found.append({
            "name": d.name,
            "path": str(weights),
            "size_mb": round(stat.st_size / (1024 * 1024), 1),
            "mtime": stat.st_mtime,
            "mtime_str": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            "bench_elo": elo,
            "bench_tag": elo_tag,
        })
    found.sort(key=lambda r: r["mtime"], reverse=True)
    return found


def select_auto_runs(valid_runs: list[dict], max_runs: int = 4) -> list[str]:
    """
    Seleziona automaticamente fino a max_runs run valide privilegiando le tappe più
    significative/recenti (inclusa r8_final se presente).
    """
    max_runs = max(2, int(max_runs))
    if len(valid_runs) <= max_runs:
        return [r["name"] for r in valid_runs]

    selected: list[str] = []
    used: set[str] = set()

    # 1) Prima garantisci le tappe chiave (es. r8_final, r7_30m, r6_spatial12, r5_loopres, ...)
    for kw in MILESTONE_KEYWORDS:
        if len(selected) >= max_runs:
            break
        matches = [r for r in valid_runs if kw in r["name"].lower() and r["name"] not in used]
        if matches:
            # Tra eventuali match della stessa tappa, prendi la più recente
            chosen = matches[0]["name"]
            selected.append(chosen)
            used.add(chosen)

    # 2) Eventuale completamento con le run più recenti rimanenti
    for r in valid_runs:
        if len(selected) >= max_runs:
            break
        if r["name"] not in used:
            selected.append(r["name"])
            used.add(r["name"])

    return selected


def estimate_relative_elos_mle(run_names: list[str], pair_stats: dict[tuple[str, str], dict]) -> dict[str, float]:
    """
    Stima l'Elo relativo di ciascun modello tramite Maximum Likelihood (modello Bradley-Terry / logistico)
    centrato a media 0.0. Usa una leggera regolarizzazione di Laplace (+0.25 pt su 0.5 partite virtuali)
    per garantire convergenza finita anche in caso di 100% o 0%.
    """
    n = len(run_names)
    if n == 0:
        return {}
    if n == 1:
        return {run_names[0]: 0.0}

    idx = {name: i for i, name in enumerate(run_names)}
    ratings = [0.0] * n
    ln10_400 = math.log(10.0) / 400.0
    reg_games = 0.25  # prior debole centrato su 0.0 (0.125 pt / 0.25 partite)

    # Aggrega matrice giochi/punteggi
    games_mat = [[0.0] * n for _ in range(n)]
    score_mat = [[0.0] * n for _ in range(n)]
    for (a, b), st in pair_stats.items():
        if a not in idx or b not in idx:
            continue
        ia, ib = idx[a], idx[b]
        g = float(st["games"])
        sa = float(st["score_a"])
        sb = g - sa
        games_mat[ia][ib] += g
        games_mat[ib][ia] += g
        score_mat[ia][ib] += sa
        score_mat[ib][ia] += sb

    # Ottimizzazione iterativa Newton-Raphson per coordinata
    for _ in range(80):
        max_step = 0.0
        for i in range(n):
            grad = 0.0
            hess = 0.0
            # Prior debole verso rating 0
            p0 = 1.0 / (1.0 + 10.0 ** (-ratings[i] / 400.0))
            grad += (0.5 * reg_games - reg_games * p0) * ln10_400
            hess += reg_games * p0 * (1.0 - p0) * (ln10_400 ** 2)

            for j in range(n):
                if i == j or games_mat[i][j] <= 0:
                    continue
                g = games_mat[i][j]
                s = score_mat[i][j]
                p = 1.0 / (1.0 + 10.0 ** ((ratings[j] - ratings[i]) / 400.0))
                grad += (s - g * p) * ln10_400
                hess += g * p * (1.0 - p) * (ln10_400 ** 2)

            if hess > 1e-12:
                step = max(-150.0, min(150.0, grad / hess))
                ratings[i] += step
                max_step = max(max_step, abs(step))

        mean_r = sum(ratings) / n
        ratings = [r - mean_r for r in ratings]
        if max_step < 1e-4:
            break

    return {name: round(ratings[i], 1) for i, name in enumerate(run_names)}


def play_arena_game(
    white_name: str,
    black_name: str,
    white_engine,
    black_engine,
    opening_name: str,
    opening_moves: list[str],
    sims: int,
    round_num: int,
    max_plies: int = 240,
    white_sims: int | None = None,
    black_sims: int | None = None,
    armageddon: bool = False,
    round_label: str | None = None,
) -> tuple[dict, str]:
    """Gioca una singola partita tra due motori MCTS e restituisce (statistiche, stringa PGN)."""
    import chess
    import chess.pgn

    w_sims = max(1, int(white_sims)) if white_sims is not None else max(1, int(sims))
    b_sims = max(1, int(black_sims)) if black_sims is not None else max(1, int(sims))

    white_engine.reset_tree(clear_cache=False)
    black_engine.reset_tree(clear_cache=False)

    board = chess.Board()
    white_castled_15 = False
    black_castled_15 = False

    for uci in opening_moves:
        mv = chess.Move.from_uci(uci)
        if mv in board.legal_moves:
            if board.is_castling(mv) and board.fullmove_number <= 15:
                if board.turn == chess.WHITE:
                    white_castled_15 = True
                else:
                    black_castled_15 = True
            board.push(mv)

    t0 = time.perf_counter()
    white_ms_sum = 0.0
    white_moves_n = 0
    black_ms_sum = 0.0
    black_moves_n = 0

    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        is_w = (board.turn == chess.WHITE)
        eng = white_engine if is_w else black_engine
        mv, _wp, ms, _nodes = eng.choose_move(board, simulations=(w_sims if is_w else b_sims))
        if mv is None or mv not in board.legal_moves:
            legal = list(board.legal_moves)
            if not legal:
                break
            mv = legal[0]
        if board.is_castling(mv) and board.fullmove_number <= 15:
            if is_w:
                white_castled_15 = True
            else:
                black_castled_15 = True
        board.push(mv)
        if is_w:
            white_ms_sum += ms
            white_moves_n += 1
        else:
            black_ms_sum += ms
            black_moves_n += 1

    elapsed_s = time.perf_counter() - t0
    out = board.outcome(claim_draw=True)
    if out is None:
        result_str = "1/2-1/2"
        white_score = 0.5
        termination = "MAX_PLIES"
        is_checkmate = False
    else:
        result_str = board.result(claim_draw=True)
        termination = out.termination.name
        is_checkmate = (out.termination == chess.Termination.CHECKMATE)
        if out.winner == chess.WHITE:
            white_score = 1.0
        elif out.winner == chess.BLACK:
            white_score = 0.0
        else:
            white_score = 0.5

    if armageddon and white_score == 0.5:
        result_str = "0-1"
        white_score = 0.0
        termination = "ARMAGEDDON_DRAW"
        is_checkmate = False

    pgn_game = chess.pgn.Game.from_board(board)
    pgn_game.headers["Event"] = (
        "MiniChess-22M Round-Robin Arena (Armageddon)"
        if armageddon
        else "MiniChess-22M Round-Robin Arena"
    )
    pgn_game.headers["Site"] = "Local"
    pgn_game.headers["Date"] = datetime.now().strftime("%Y.%m.%d")
    pgn_game.headers["Round"] = round_label if round_label is not None else str(round_num)
    pgn_game.headers["White"] = f"MiniChess-{white_name}"
    pgn_game.headers["Black"] = f"MiniChess-{black_name}"
    pgn_game.headers["Result"] = result_str
    pgn_game.headers["Opening"] = opening_name
    pgn_game.headers["Termination"] = termination
    pgn_game.headers["Simulations"] = f"W:{w_sims}/B:{b_sims}" if w_sims != b_sims else str(w_sims)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    pgn_str = pgn_game.accept(exporter)

    record = {
        "round": round_num,
        "white": white_name,
        "black": black_name,
        "opening": opening_name,
        "result": result_str,
        "white_score": white_score,
        "black_score": 1.0 - white_score,
        "plies": len(board.move_stack),
        "termination": termination,
        "is_checkmate": is_checkmate,
        "is_armageddon": armageddon,
        "white_sims": w_sims,
        "black_sims": b_sims,
        "white_castled_15": white_castled_15,
        "black_castled_15": black_castled_15,
        "avg_white_ms": round(white_ms_sum / max(1, white_moves_n), 1),
        "avg_black_ms": round(black_ms_sum / max(1, black_moves_n), 1),
        "elapsed_s": round(elapsed_s, 1),
    }
    return record, pgn_str


def print_tournament_summary(
    run_names: list[str],
    standings: list[dict],
    h2h: dict[str, dict[str, dict]],
    strategic: dict[str, dict],
):
    print("\n" + "=" * 92)
    print("  1. CLASSIFICA FINALE & ELO RELATIVO (MLE)")
    print("=" * 92)
    print(f"{'#':>2}  {'Modello':<26} {'Pts':>7} {'G':>4} {'W-D-L':>11} {'Score%':>8} {'Elo Rel.':>10}")
    print("-" * 92)
    for rank, row in enumerate(standings, start=1):
        wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
        elo_s = f"{row['rel_elo']:+6.1f}"
        print(
            f"{rank:>2}  {row['run']:<26} {row['score']:>7.1f} {row['games']:>4} "
            f"{wdl:>11} {row['score_pct']:>7.1f}% {elo_s:>10}"
        )

    print("\n" + "=" * 92)
    print("  2. MATRICE SCONTRI DIRETTI (W-D-L dal punto di vista della riga)")
    print("=" * 92)
    short = {r: (r[-14:] if len(r) > 14 else r) for r in run_names}
    header = f"{'Modello':<22}" + "".join(f"{short[c]:>15}" for c in run_names)
    print(header)
    print("-" * len(header))
    for r in run_names:
        cells = []
        for c in run_names:
            if r == c:
                cells.append(f"{'---':>15}")
            else:
                st = h2h[r][c]
                cells.append(f"{st['w']}-{st['d']}-{st['l']}".rjust(15))
        print(f"{r:<22}" + "".join(cells))

    print("\n" + "=" * 104)
    print("  3. ANALISI STRATEGICA PER MODELLO")
    print("=" * 104)
    print(
        f"{'Modello':<24} {'Matti%':>8} {'Patte%':>8} {'Ply medi':>9} "
        f"{'Arrocco<=15':>12} {'Bianco (pts)':>16} {'Nero (pts)':>16}"
    )
    print("-" * 104)
    for row in standings:
        r = row["run"]
        st = strategic[r]
        w_str = f"{st['white_score_pct']:5.1f}% ({st['white_score']:.1f}/{st['white_games']})"
        b_str = f"{st['black_score_pct']:5.1f}% ({st['black_score']:.1f}/{st['black_games']})"
        print(
            f"{r:<24} {st['mate_pct']:>7.1f}% {st['draw_pct']:>7.1f}% {st['avg_plies']:>9.1f} "
            f"{st['castle_15_pct']:>11.1f}% {w_str:>16} {b_str:>16}"
        )
    print("=" * 104)


def main():
    parser = argparse.ArgumentParser(description="MiniChess-22M Round-Robin Tournament Arena")
    parser.add_argument(
        "--runs",
        type=str,
        default="auto",
        help="Lista di run separate da virgole, oppure 'auto' per selezione automatica (default: auto)",
    )
    parser.add_argument(
        "--max_runs",
        type=int,
        default=4,
        help="Numero massimo di run selezionate con --runs auto (default: 4)",
    )
    parser.add_argument(
        "--list_runs",
        action="store_true",
        help="Stampa tutte le run valide rilevate (con best_model.safetensors) ed esce",
    )
    parser.add_argument("--sims", type=int, default=800, help="Simulazioni MCTS per mossa (default: 800)")
    parser.add_argument(
        "--games_per_pair",
        type=int,
        default=4,
        help="Numero di partite per coppia con colori alternati (default: 4)",
    )
    parser.add_argument("--mat_weight", type=float, default=0.05, help="Peso ancora materiale (default: 0.05)")
    parser.add_argument(
        "--contempt",
        type=float,
        default=0.08,
        help="Fattore contempt MCTS anti-patta/ripetizione (default: 0.08)",
    )
    parser.add_argument(
        "--decisive",
        dest="decisive",
        action="store_true",
        default=True,
        help="In caso di patta gioca spareggio Armageddon per avere sempre un vincitore netto (default: True)",
    )
    parser.add_argument(
        "--allow_draws",
        dest="decisive",
        action="store_false",
        help="Disattiva gli spareggi Armageddon e mantiene le patte nel punteggio",
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["auto", "uci", "python"],
        default="auto",
        help="Motore torneo: auto (C++20 UCI se tutte le run hanno model_fp16.onnx, altrimenti Python), uci o python (default: auto)",
    )
    parser.add_argument("--backend", type=str, default="cudagraph", help="Backend evaluator Python (default: cudagraph)")
    parser.add_argument(
        "--append_pgn",
        action="store_true",
        help="Appende al file games_history/arena_tournament.pgn esistente invece di inizializzarlo pulito",
    )
    args = parser.parse_args()

    valid_runs = discover_valid_runs(RUNS_DIR)

    if args.list_runs:
        print(f"Run valide rilevate in {RUNS_DIR} ({len(valid_runs)}):")
        print(f"{'Run':<28} {'Peso MB':>8} {'Modifica':<18} {'Bench Elo':<18}")
        print("-" * 76)
        for r in valid_runs:
            elo_s = f"~{r['bench_elo']:.1f} ({r['bench_tag']})" if r["bench_elo"] is not None else "N/D"
            print(f"{r['name']:<28} {r['size_mb']:>8.1f} {r['mtime_str']:<18} {elo_s:<18}")
        auto_sel = select_auto_runs(valid_runs, max_runs=args.max_runs)
        print("-" * 76)
        print(f"Selezione automatica (--runs auto --max_runs {args.max_runs}): {', '.join(auto_sel)}")
        return

    valid_names = {r["name"] for r in valid_runs}
    if args.runs.strip().lower() == "auto":
        selected_runs = select_auto_runs(valid_runs, max_runs=args.max_runs)
    else:
        selected_runs = [x.strip() for x in args.runs.split(",") if x.strip()]
        missing = [x for x in selected_runs if x not in valid_names]
        if missing:
            raise SystemExit(
                f"[ERRORE] Run non trovate o prive di best_model.safetensors: {', '.join(missing)}"
            )

    if len(selected_runs) < 2:
        raise SystemExit("[ERRORE] Servono almeno 2 run valide per disputare un torneo round-robin.")

    # Selezione motore: C++20 UCI se disponibile per tutte le run selezionate, altrimenti fallback Python
    missing_onnx = [r for r in selected_runs if not (RUNS_DIR / r / "model_fp16.onnx").is_file()]
    uci_ready = NATIVE_UCI_EXE.is_file() and len(missing_onnx) == 0
    if args.engine == "uci":
        if not NATIVE_UCI_EXE.is_file():
            raise SystemExit(f"[ERRORE] --engine uci richiesto ma {NATIVE_UCI_EXE} non trovato.")
        if missing_onnx:
            raise SystemExit(
                f"[ERRORE] --engine uci richiesto ma manca model_fp16.onnx in: {', '.join(missing_onnx)}"
            )
        use_uci = True
    elif args.engine == "python":
        use_uci = False
    else:
        use_uci = uci_ready

    active_engine_mode = "uci" if use_uci else "python"
    active_backend_label = "C++20 CUDA+Graph (UCI)" if use_uci else f"Python ({args.backend})"

    # Import lazy di torch e BatchedMCTSEngine solo se serve il backend Python
    torch = None
    BatchedMCTSEngine = None
    if not use_uci:
        import torch as _torch
        from mcts_engine import BatchedMCTSEngine as _BatchedMCTSEngine

        torch = _torch
        BatchedMCTSEngine = _BatchedMCTSEngine

    ARENA_PGN_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARENA_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not args.append_pgn:
        ARENA_PGN_PATH.write_text("", encoding="utf-8")

    pairs = list(combinations(selected_runs, 2))
    total_games = len(pairs) * args.games_per_pair
    print("=" * 84)
    print(f"[ARENA] Torneo Round-Robin: {', '.join(selected_runs)}")
    print(
        f"[ARENA] Coppie: {len(pairs)} | Partite/coppia: {args.games_per_pair} "
        f"(totale: {total_games}) | sims={args.sims} | mat_weight={args.mat_weight} | "
        f"contempt={args.contempt} | decisive={args.decisive} | engine={active_backend_label}"
    )
    print("=" * 84)

    all_games: list[dict] = []
    pair_stats: dict[tuple[str, str], dict] = {}
    h2h: dict[str, dict[str, dict]] = {
        r: {c: {"w": 0, "d": 0, "l": 0, "score": 0.0, "games": 0} for c in selected_runs if c != r}
        for r in selected_runs
    }
    model_agg: dict[str, dict] = {
        r: {
            "games": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "score": 0.0,
            "mate_games": 0,
            "mate_wins": 0,
            "mate_losses": 0,
            "plies_sum": 0,
            "castle_15": 0,
            "white_games": 0,
            "white_score": 0.0,
            "black_games": 0,
            "black_score": 0.0,
        }
        for r in selected_runs
    }

    t_start = time.perf_counter()
    game_idx = 0
    armageddon_idx = 0

    for pair_idx, (run_a, run_b) in enumerate(pairs, start=1):
        print(f"\n[COPPIA {pair_idx}/{len(pairs)}] Caricamento {run_a} vs {run_b} ({active_backend_label})...")
        if use_uci:
            eng_a = _UciArenaEngine(
                uci_exe=NATIVE_UCI_EXE,
                onnx_path=RUNS_DIR / run_a / "model_fp16.onnx",
                mat_weight=args.mat_weight,
                contempt=args.contempt,
                batch_size=64,
            )
            eng_b = _UciArenaEngine(
                uci_exe=NATIVE_UCI_EXE,
                onnx_path=RUNS_DIR / run_b / "model_fp16.onnx",
                mat_weight=args.mat_weight,
                contempt=args.contempt,
                batch_size=64,
            )
        else:
            eng_a = BatchedMCTSEngine(
                run_name=run_a,
                backend=args.backend,
                batch_size=32,
                mat_weight=args.mat_weight,
                contempt=args.contempt,
            )
            eng_b = BatchedMCTSEngine(
                run_name=run_b,
                backend=args.backend,
                batch_size=32,
                mat_weight=args.mat_weight,
                contempt=args.contempt,
            )
        pst = {"games": 0, "score_a": 0.0, "w_a": 0, "d": 0, "l_a": 0}
        try:
            for g in range(args.games_per_pair):
                game_idx += 1
                op_name, op_moves = BALANCED_OPENINGS[(g // 2) % len(BALANCED_OPENINGS)]
                if g % 2 == 0:
                    w_name, b_name, w_eng, b_eng = run_a, run_b, eng_a, eng_b
                else:
                    w_name, b_name, w_eng, b_eng = run_b, run_a, eng_b, eng_a

                rec, pgn_str = play_arena_game(
                    white_name=w_name,
                    black_name=b_name,
                    white_engine=w_eng,
                    black_engine=b_eng,
                    opening_name=op_name,
                    opening_moves=op_moves,
                    sims=args.sims,
                    round_num=game_idx,
                )

                with open(ARENA_PGN_PATH, "a", encoding="utf-8") as pf:
                    pf.write(pgn_str + "\n\n")

                if args.decisive and rec["white_score"] == 0.5:
                    print(
                        f"  [G{game_idx:02d}/{total_games:02d}] {w_name} (W) vs {b_name} (B) | "
                        f"{op_name:<20} | {rec['result']:<7} ({rec['termination']}, {rec['plies']} ply, {rec['elapsed_s']:.1f}s) -> ARMAGEDDON"
                    )
                    arm_op_name, arm_op_moves = ARMAGEDDON_OPENINGS[armageddon_idx % len(ARMAGEDDON_OPENINGS)]
                    armageddon_idx += 1
                    arm_w_sims = max(1, int(args.sims * 1.3))
                    arm_b_sims = max(1, int(args.sims))
                    arm_rec, arm_pgn = play_arena_game(
                        white_name=w_name,
                        black_name=b_name,
                        white_engine=w_eng,
                        black_engine=b_eng,
                        opening_name=arm_op_name,
                        opening_moves=arm_op_moves,
                        sims=args.sims,
                        round_num=game_idx,
                        white_sims=arm_w_sims,
                        black_sims=arm_b_sims,
                        armageddon=True,
                        round_label=f"{game_idx}.A",
                    )
                    with open(ARENA_PGN_PATH, "a", encoding="utf-8") as pf:
                        pf.write(arm_pgn + "\n\n")
                    arm_rec["regulation_draw"] = rec
                    final_rec = arm_rec
                    if arm_rec["termination"] == "ARMAGEDDON_DRAW":
                        res_tag = f"{arm_rec['result']} [{arm_rec['termination']}]"
                    else:
                        res_tag = f"{arm_rec['result']:<7} (ARMAGEDDON/{arm_rec['termination']})"
                    print(
                        f"  [G{game_idx:02d}A]     {w_name} (W,{arm_w_sims}) vs {b_name} (B,{arm_b_sims}) | "
                        f"{arm_op_name:<20} | {res_tag}, {arm_rec['plies']} ply, {arm_rec['elapsed_s']:.1f}s"
                    )
                else:
                    final_rec = rec
                    print(
                        f"  [G{game_idx:02d}/{total_games:02d}] {w_name} (W) vs {b_name} (B) | "
                        f"{op_name:<20} | {rec['result']:<7} ({rec['termination']}, {rec['plies']} ply, {rec['elapsed_s']:.1f}s)"
                    )

                all_games.append(final_rec)

                ws = final_rec["white_score"]
                bs = final_rec["black_score"]
                score_a = ws if w_name == run_a else bs
                pst["games"] += 1
                pst["score_a"] += score_a
                if score_a == 1.0:
                    pst["w_a"] += 1
                elif score_a == 0.5:
                    pst["d"] += 1
                else:
                    pst["l_a"] += 1

                # Aggiorna H2H
                h2h[w_name][b_name]["games"] += 1
                h2h[w_name][b_name]["score"] += ws
                h2h[b_name][w_name]["games"] += 1
                h2h[b_name][w_name]["score"] += bs
                if ws == 1.0:
                    h2h[w_name][b_name]["w"] += 1
                    h2h[b_name][w_name]["l"] += 1
                elif ws == 0.0:
                    h2h[w_name][b_name]["l"] += 1
                    h2h[b_name][w_name]["w"] += 1
                else:
                    h2h[w_name][b_name]["d"] += 1
                    h2h[b_name][w_name]["d"] += 1

                # Aggiorna metriche strategiche
                for name, sc, is_w, castled in (
                    (w_name, ws, True, final_rec["white_castled_15"]),
                    (b_name, bs, False, final_rec["black_castled_15"]),
                ):
                    m = model_agg[name]
                    m["games"] += 1
                    m["score"] += sc
                    m["plies_sum"] += final_rec["plies"]
                    if sc == 1.0:
                        m["wins"] += 1
                        if final_rec["is_checkmate"]:
                            m["mate_wins"] += 1
                    elif sc == 0.5:
                        m["draws"] += 1
                    else:
                        m["losses"] += 1
                        if final_rec["is_checkmate"]:
                            m["mate_losses"] += 1
                    if final_rec["is_checkmate"]:
                        m["mate_games"] += 1
                    if castled:
                        m["castle_15"] += 1
                    if is_w:
                        m["white_games"] += 1
                        m["white_score"] += sc
                    else:
                        m["black_games"] += 1
                        m["black_score"] += sc
        finally:
            # Libera completamente VRAM, buffer pinned e CUDA Graph Pool Dynamo prima della coppia successiva
            if hasattr(eng_a, "close"):
                eng_a.close()
            if hasattr(eng_b, "close"):
                eng_b.close()
            del eng_a
            del eng_b
            if torch is not None:
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            else:
                gc.collect()

        pair_stats[(run_a, run_b)] = pst

    rel_elos = estimate_relative_elos_mle(selected_runs, pair_stats)

    standings = []
    strategic = {}
    for r in selected_runs:
        m = model_agg[r]
        g = max(1, m["games"])
        standings.append({
            "run": r,
            "games": m["games"],
            "wins": m["wins"],
            "draws": m["draws"],
            "losses": m["losses"],
            "score": round(m["score"], 1),
            "score_pct": round(100.0 * m["score"] / g, 1),
            "rel_elo": rel_elos[r],
        })
        strategic[r] = {
            "mate_pct": round(100.0 * m["mate_wins"] / g, 1),
            "mated_pct": round(100.0 * m["mate_losses"] / g, 1),
            "mate_win_pct": round(100.0 * m["mate_wins"] / max(1, m["wins"]), 1) if m["wins"] > 0 else 0.0,
            "draw_pct": round(100.0 * m["draws"] / g, 1),
            "avg_plies": round(m["plies_sum"] / g, 1),
            "castle_15_pct": round(100.0 * m["castle_15"] / g, 1),
            "white_score_pct": round(100.0 * m["white_score"] / max(1, m["white_games"]), 1),
            "black_score_pct": round(100.0 * m["black_score"] / max(1, m["black_games"]), 1),
            "white_score": round(m["white_score"], 1),
            "white_games": m["white_games"],
            "black_score": round(m["black_score"], 1),
            "black_games": m["black_games"],
        }

    standings.sort(key=lambda x: (x["score"], x["rel_elo"]), reverse=True)
    print_tournament_summary(selected_runs, standings, h2h, strategic)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "runs": selected_runs,
        "sims": args.sims,
        "games_per_pair": args.games_per_pair,
        "mat_weight": args.mat_weight,
        "contempt": args.contempt,
        "decisive": args.decisive,
        "armageddon_games": armageddon_idx,
        "engine": active_engine_mode,
        "backend": active_backend_label,
        "total_games": len(all_games),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "pgn_path": str(ARENA_PGN_PATH),
        "standings": standings,
        "head_to_head": h2h,
        "strategic_analysis": strategic,
        "games": all_games,
    }
    ARENA_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[ARENA OK] PGN salvati in: {ARENA_PGN_PATH}")
    print(f"[ARENA OK] Report JSON salvato in: {ARENA_REPORT_PATH}")


if __name__ == "__main__":
    main()
