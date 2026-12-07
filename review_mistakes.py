import os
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

DEFAULT_PGN_PATH = BASE_DIR / "games_history" / "arena_tournament.pgn"
MISTAKES_BIN_PATH = DATA_DIR / "mistakes.bin"
STOCKFISH_EXE = BASE_DIR / "stockfish" / "stockfish-windows-x86-64-universal.exe"


def resolve_stockfish_exe() -> Path:
    """Trova stockfish-windows-x86-64-universal.exe (con fallback nella cartella stockfish/)."""
    if STOCKFISH_EXE.is_file():
        return STOCKFISH_EXE
    sf_dir = BASE_DIR / "stockfish"
    if sf_dir.is_dir():
        cands = sorted(sf_dir.glob("stockfish*.exe"))
        if cands:
            return cands[0]
    raise FileNotFoundError(
        f"Eseguibile Stockfish non trovato: atteso {STOCKFISH_EXE}"
    )


def sf_score_to_stm_wp(score: chess.engine.PovScore, turn: chess.Color) -> float:
    """Converte uno score Stockfish in Win Probability [0, 1] usando esattamente cp_mate_to_winprob di minichess.py."""
    w_sc = score.white()
    mate_w = w_sc.mate()
    cp_w = w_sc.score() if mate_w is None else None
    wp = cp_mate_to_winprob(cp_w, mate_w, turn == chess.WHITE)
    return 0.5 if wp is None else float(wp)


def load_existing_mistakes(bin_path: Path) -> tuple[np.ndarray, set[bytes]]:
    """Carica record esistenti da mistakes.bin (72 byte/record) e restituisce l'insieme dei token per deduplica."""
    if not bin_path.is_file() or bin_path.stat().st_size == 0:
        return np.empty((0,), dtype=RECORD_DTYPE), set()
    size = bin_path.stat().st_size
    n_valid = size // RECORD_DTYPE.itemsize
    rem = size % RECORD_DTYPE.itemsize
    if rem != 0:
        print(
            f"[REVIEW WARN] {bin_path} ha {rem} byte residui non allineati a {RECORD_DTYPE.itemsize}B: "
            f"carico solo i primi {n_valid:,} record integri."
        )
    if n_valid == 0:
        return np.empty((0,), dtype=RECORD_DTYPE), set()
    arr = np.fromfile(bin_path, dtype=RECORD_DTYPE, count=n_valid)
    seen = {arr["tokens"][i].tobytes() for i in range(len(arr))}
    return arr, seen


def atomic_save_mistakes(out_path: Path, existing_arr: np.ndarray, new_records: list[np.ndarray]) -> int:
    """Salva existing_arr + new_records in modo atomico via .bin.tmp + fsync + os.replace (esattamente N * 72 byte)."""
    parts = ([existing_arr] if len(existing_arr) > 0 else []) + list(new_records)
    if not parts:
        return 0
    combined = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    assert combined.dtype == RECORD_DTYPE and combined.itemsize == 72
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".bin.tmp")
    with open(tmp_path, "wb") as bf:
        combined.tofile(bf)
        bf.flush()
        os.fsync(bf.fileno())
    expected_bytes = len(combined) * 72
    actual_bytes = tmp_path.stat().st_size
    if actual_bytes != expected_bytes:
        tmp_path.unlink(missing_ok=True)
        raise IOError(f"Dimensione tmp errata: {actual_bytes} != {expected_bytes}")
    os.replace(tmp_path, out_path)
    return len(combined)


def encode_mistake_record(fen: str, best_uci: str, wp_stm: float) -> tuple[np.ndarray | None, bytes | None]:
    """Codifica una posizione corretta (FEN, mossa migliore Stockfish, WP) nel record binario da 72 byte di minichess.py."""
    tokens, is_white = encode_fen_fast(fen)
    if tokens is None:
        return None, None
    canon_uci = best_uci if is_white else flip_uci(best_uci)
    mid = UCI_TO_ID.get(canon_uci)
    if mid is None:
        return None, None
    vbin = min(VALUE_BINS - 1, max(0, int(wp_stm * VALUE_BINS)))
    rec = np.zeros((1,), dtype=RECORD_DTYPE)
    rec["tokens"][0] = tokens
    rec["move_id"][0] = mid
    rec["val_bin"][0] = vbin
    return rec, tokens.tobytes()


def analyze_pgn_mistakes(
    pgn_path: Path,
    depth: int = 16,
    min_wp_drop: float = 0.12,
    target_player: str = "MiniChess",
    out_path: Path = MISTAKES_BIN_PATH,
    threads: int = 4,
    hash_mb: int = 256,
    skip_opening_plies: int = 6,
):
    if not pgn_path.is_file():
        raise FileNotFoundError(f"File PGN non trovato: {pgn_path}")

    sf_path = resolve_stockfish_exe()
    assert RECORD_DTYPE.itemsize == 72, f"RECORD_DTYPE deve essere 72 byte, trovato {RECORD_DTYPE.itemsize}"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_arr, seen_tokens = load_existing_mistakes(out_path)

    print("=" * 88)
    print(f"[REVIEW] PGN: {pgn_path}")
    print(
        f"[REVIEW] Stockfish: {sf_path.name} | depth={depth} | "
        f"min_wp_drop={min_wp_drop:.2f} | target_player='{target_player}' | skip_plies={skip_opening_plies}"
    )
    print(f"[REVIEW] Record già presenti in {out_path}: {len(existing_arr):,} ({RECORD_DTYPE.itemsize} byte/record)")
    print("=" * 88)

    engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))
    try:
        try:
            engine.configure({"Threads": max(1, int(threads)), "Hash": max(16, int(hash_mb)), "UCI_LimitStrength": False})
        except Exception:
            pass

        limit = chess.engine.Limit(depth=depth)
        target_lc = target_player.strip().lower()

        games_scanned = 0
        moves_checked = 0
        blunders: list[dict] = []
        new_records: list[np.ndarray] = []
        duplicates_skipped = 0
        t0 = time.perf_counter()

        with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                games_scanned += 1
                white_name = game.headers.get("White", "?")
                black_name = game.headers.get("Black", "?")
                check_white = (not target_lc) or (target_lc in white_name.lower())
                check_black = (not target_lc) or (target_lc in black_name.lower())
                if not (check_white or check_black):
                    continue

                skip_n = max(0, int(skip_opening_plies)) if game.headers.get("Opening") else 0
                board = game.board()
                cached_eval: tuple[str, dict] | None = None

                for ply_idx, mv in enumerate(game.mainline_moves(), start=1):
                    turn = board.turn
                    is_target_turn = (turn == chess.WHITE and check_white) or (turn == chess.BLACK and check_black)
                    if ply_idx <= skip_n or not is_target_turn or mv not in board.legal_moves or board.legal_moves.count() <= 1:
                        board.push(mv)
                        cached_eval = None
                        continue

                    moves_checked += 1
                    fen_before = board.fen()
                    fen_key_before = " ".join(fen_before.split()[:4])
                    move_num = board.fullmove_number
                    played_san = board.san(mv)
                    played_uci = mv.uci()

                    if cached_eval is not None and cached_eval[0] == fen_key_before:
                        info_before = cached_eval[1]
                    else:
                        info_before = engine.analyse(board, limit, game=games_scanned)
                    pv = info_before.get("pv") or []
                    best_mv = pv[0] if pv else None
                    wp_before = sf_score_to_stm_wp(info_before["score"], turn)

                    board.push(mv)
                    cached_eval = None

                    if best_mv is None or best_mv == mv:
                        continue

                    if board.is_checkmate():
                        wp_after = 1.0
                    elif board.is_game_over(claim_draw=True):
                        wp_after = 0.5
                    else:
                        info_after = engine.analyse(board, limit, game=games_scanned)
                        wp_after = sf_score_to_stm_wp(info_after["score"], turn)
                        # Riusa l'analisi come info_before del ply successivo in self-play
                        cached_eval = (" ".join(board.fen().split()[:4]), info_after)

                    wp_drop = wp_before - wp_after
                    # Filtra falsi blunder (posizioni già perse <=4% o ancora stravinte >=90% dopo la mossa)
                    if wp_drop >= min_wp_drop and wp_before > 0.04 and wp_after < 0.90:
                        best_uci = best_mv.uci()
                        b_tmp = chess.Board(fen_before)
                        best_san = b_tmp.san(best_mv) if best_mv in b_tmp.legal_moves else best_uci
                        player_name = white_name if turn == chess.WHITE else black_name
                        side_tag = "W" if turn == chess.WHITE else "B"

                        rec, tok_key = encode_mistake_record(fen_before, best_uci, wp_before)
                        saved_status = "skip-encode"
                        if rec is not None and tok_key is not None:
                            if tok_key in seen_tokens:
                                duplicates_skipped += 1
                                saved_status = "dup"
                            else:
                                seen_tokens.add(tok_key)
                                new_records.append(rec)
                                saved_status = "new"

                        blunders.append({
                            "game": games_scanned,
                            "move_num": move_num,
                            "side": side_tag,
                            "player": player_name,
                            "played_san": played_san,
                            "played_uci": played_uci,
                            "best_san": best_san,
                            "best_uci": best_uci,
                            "wp_before": wp_before,
                            "wp_after": wp_after,
                            "wp_drop": wp_drop,
                            "status": saved_status,
                        })
                        print(
                            f"  [BLUNDER] G{games_scanned:02d} m.{move_num:>2}{side_tag} ({player_name}) | "
                            f"giocata {played_san:<7} -> SF {best_san:<7} | "
                            f"WP {wp_before*100:5.1f}% -> {wp_after*100:5.1f}% (drop {wp_drop*100:5.1f}%) [{saved_status}]"
                        )
    finally:
        engine.quit()

    if new_records:
        total_saved = atomic_save_mistakes(out_path, existing_arr, new_records)
    else:
        total_saved = len(existing_arr)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 88)
    print("  RIEPILOGO REVISIONE ERRORI STOCKFISH")
    print("=" * 88)
    print(f"  Partite analizzate      : {games_scanned}")
    print(f"  Mosse target controllate: {moves_checked}")
    print(f"  Blunder reali trovati   : {len(blunders)} (drop >= {min_wp_drop*100:.1f}%)")
    print(f"  Nuovi record salvati    : {len(new_records)} (duplicati saltati: {duplicates_skipped})")
    print(f"  Totale in mistakes.bin  : {total_saved:,} record ({total_saved * RECORD_DTYPE.itemsize:,} byte)")
    print(f"  Tempo totale            : {elapsed:.1f}s")
    print("=" * 88)


def main():
    parser = argparse.ArgumentParser(
        description="Revisione partite PGN con Stockfish e salvataggio blunder in data_chess/mistakes.bin (72 byte/record)"
    )
    parser.add_argument(
        "--pgn",
        type=str,
        default=str(DEFAULT_PGN_PATH),
        help=f"Percorso file PGN da analizzare (default: {DEFAULT_PGN_PATH})",
    )
    parser.add_argument("--depth", type=int, default=16, help="Profondità analisi Stockfish (default: 16)")
    parser.add_argument(
        "--min_wp_drop",
        type=float,
        default=0.12,
        help="Calo minimo di Win Probability per considerare una mossa blunder (default: 0.12)",
    )
    parser.add_argument(
        "--target_player",
        type=str,
        default="MiniChess",
        help="Sottostringa del nome giocatore da analizzare negli header White/Black (default: MiniChess)",
    )
    parser.add_argument(
        "--skip_opening_plies",
        type=int,
        default=6,
        help="Ply iniziali di apertura forzata da saltare se l'header Opening è presente (default: 6)",
    )
    args = parser.parse_args()

    analyze_pgn_mistakes(
        pgn_path=Path(args.pgn),
        depth=args.depth,
        min_wp_drop=args.min_wp_drop,
        target_player=args.target_player,
        skip_opening_plies=args.skip_opening_plies,
    )


if __name__ == "__main__":
    main()
