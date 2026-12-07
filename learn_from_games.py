import time
import argparse
from pathlib import Path

import numpy as np
import chess
import chess.pgn
import chess.engine

from minichess import (
    BASE_DIR,
    DATA_DIR,
    RECORD_DTYPE,
    VALUE_BINS,
    UCI_TO_ID,
    encode_fen_fast,
    flip_uci,
    cp_mate_to_winprob,
)
from bench_elo import ensure_stockfish

DEFAULT_PGN = BASE_DIR / "games_played.pgn"
DEFAULT_OUT = DATA_DIR / "mistakes.bin"


def detect_ai_colors(headers: chess.pgn.Headers) -> tuple[bool, bool]:
    w = headers.get("White", "").lower()
    b = headers.get("Black", "").lower()
    markers = ("minichess", "hostile", "ai")
    ai_w = any(m in w for m in markers)
    ai_b = any(m in b for m in markers)
    if not ai_w and not ai_b:
        # Se il PGN non specifica i nomi standard, analizza entrambi i colori
        return True, True
    return ai_w, ai_b


def analyze_pgn_blunders(
    pgn_path: Path,
    out_path: Path,
    depth: int = 14,
    blunder_cp: float = 120.0,
    threads: int = 2,
):
    if not pgn_path.exists() or pgn_path.stat().st_size == 0:
        print(f"[LEARN] File PGN non trovato o vuoto: {pgn_path}")
        print("        Gioca prima qualche partita con play_hostile.py per generare games_played.pgn.")
        return 0

    sf_exe = ensure_stockfish()
    sf = chess.engine.SimpleEngine.popen_uci(str(sf_exe))
    sf.configure({"Threads": threads, "Hash": 64, "UCI_LimitStrength": False})

    records = []
    games_count = 0
    ai_moves_checked = 0
    blunders_found = 0
    t0 = time.perf_counter()

    print("=" * 76)
    print(f"[LEARN] Analisi partite da {pgn_path.name} con {sf_exe.name} (depth={depth}, soglia>{blunder_cp:.0f} cp)")
    print("=" * 76)

    try:
        with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                games_count += 1
                ai_w, ai_b = detect_ai_colors(game.headers)
                board = game.board()
                lvl = game.headers.get("Level", "?")
                res = game.headers.get("Result", "*")

                game_blunders = 0
                for ply_idx, mv in enumerate(game.mainline_moves(), 1):
                    turn_color = board.turn
                    is_ai_move = (turn_color == chess.WHITE and ai_w) or (turn_color == chess.BLACK and ai_b)
                    if not is_ai_move:
                        board.push(mv)
                        continue

                    ai_moves_checked += 1
                    fen_before = board.fen()

                    info_before = sf.analyse(board, chess.engine.Limit(depth=depth))
                    pv = info_before.get("pv", [])
                    if not pv:
                        board.push(mv)
                        continue

                    best_mv = pv[0]
                    if mv == best_mv:
                        # MiniChess ha già giocato la mossa migliore di Stockfish -> 0 cp persi
                        board.push(mv)
                        continue

                    pov_before = info_before["score"].pov(turn_color)
                    cp_before = pov_before.score(mate_score=4000)

                    board.push(mv)
                    if board.is_checkmate():
                        cp_after = 4000
                    elif board.is_game_over(claim_draw=True):
                        cp_after = 0
                    else:
                        info_after = sf.analyse(board, chess.engine.Limit(depth=depth))
                        cp_after = info_after["score"].pov(turn_color).score(mate_score=4000)

                    if cp_before is None or cp_after is None:
                        continue

                    cp_loss = float(cp_before - cp_after)
                    if cp_loss > blunder_cp:
                        tokens, is_white = encode_fen_fast(fen_before)
                        if tokens is None:
                            continue
                        best_uci = best_mv.uci()
                        canon_uci = best_uci if is_white else flip_uci(best_uci)
                        mid = UCI_TO_ID.get(canon_uci)
                        if mid is None:
                            continue

                        w_score = info_before["score"].white()
                        mate_w = w_score.mate()
                        cp_w = w_score.score() if mate_w is None else None
                        wp = cp_mate_to_winprob(cp_w, mate_w, is_white)
                        if wp is None:
                            continue
                        vbin = min(VALUE_BINS - 1, max(0, int(wp * VALUE_BINS)))

                        rec = np.empty(1, dtype=RECORD_DTYPE)
                        rec["tokens"][0] = tokens
                        rec["move_id"][0] = mid
                        rec["val_bin"][0] = vbin
                        records.append(rec[0])

                        blunders_found += 1
                        game_blunders += 1
                        side_tag = "W" if turn_color == chess.WHITE else "B"
                        print(
                            f"  [G{games_count:02d} L{lvl} ply {ply_idx:03d} ({side_tag})] "
                            f"Giocata {mv.uci()} vs Best {best_uci} | Persi {cp_loss:6.0f} cp "
                            f"({cp_before:+.0f} -> {cp_after:+.0f})"
                        )

                print(f"  -> Partita {games_count} (L{lvl}, {res}): {game_blunders} blunder estratti.")
    finally:
        sf.quit()

    dt = time.perf_counter() - t0
    if records:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.array(records, dtype=RECORD_DTYPE)
        arr.tofile(out_path)
        print("=" * 76)
        print(f"[LEARN OK] Partite lette: {games_count} | Mosse AI analizzate: {ai_moves_checked}")
        print(f"           Blunder (>{blunder_cp:.0f} cp) salvati: {len(arr)} -> {out_path} ({out_path.stat().st_size:,} byte)")
        print(f"           Tempo analisi: {dt:.1f}s")
        print("=" * 76)
    else:
        print("=" * 76)
        print(f"[LEARN OK] Partite lette: {games_count} | Mosse AI analizzate: {ai_moves_checked} | Nessun blunder >{blunder_cp:.0f} cp ({dt:.1f}s)")
        print("=" * 76)

    return blunders_found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Estrae i blunder di MiniChess da games_played.pgn in data_chess/mistakes.bin")
    p.add_argument("--pgn", type=str, default=str(DEFAULT_PGN), help="File PGN delle partite giocate")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="File binario RECORD_DTYPE di output")
    p.add_argument("--depth", type=int, default=14, help="Profondità Stockfish per l'analisi (default: 14)")
    p.add_argument("--blunder_cp", type=float, default=120.0, help="Soglia centipawn persi per estrarre un blunder (default: 120)")
    p.add_argument("--threads", type=int, default=2, help="Thread CPU per Stockfish")
    args = p.parse_args()

    analyze_pgn_blunders(
        pgn_path=Path(args.pgn),
        out_path=Path(args.out),
        depth=args.depth,
        blunder_cp=args.blunder_cp,
        threads=args.threads,
    )
