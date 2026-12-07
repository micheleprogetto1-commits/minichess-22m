import argparse
import subprocess
import sys
import time
from pathlib import Path

import chess
import numpy as np

from minichess import BASE_DIR, SEQ_LEN, encode_fen_fast
from trt_backend import encode_board_fast


CURATED_EDGE_FENS = [
    # Startpos Bianco e dopo 1.e4 Nero (pseudo-ep non legale -> token 29)
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    # En-passant reale legale per il Bianco (colonne varie)
    "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    "rnbqkbnr/1ppppppp/8/pP6/8/8/P1PPPPPP/RNBQKBNR w KQkq a6 0 3",
    "rnbqkbnr/ppppppp1/8/6Pp/8/8/PPPPPP1P/RNBQKBNR w KQkq h6 0 3",
    # En-passant reale legale per il Nero (flip verticale + colonna invariata)
    "rnbqkbnr/pppp1ppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
    "rnbqkbnr/p1pppppp/8/8/Pp6/8/1PPPPPPP/RNBQKBNR b KQkq a3 0 3",
    "rnbqkbnr/pppppp1p/8/8/6pP/8/PPPPPPP1/RNBQKBNR b KQkq h3 0 3",
    # En-passant inchiodato orizzontalmente (Perft Pos 3: presa e.p. illegale -> token 29)
    "8/8/3p4/KPp4r/1R3p1k/8/4P1P1/8 w - - 0 2",
    # Combinazioni asimmetriche di diritti d'arrocco (Bianco e Nero al tratto)
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R w Kq - 4 8",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R b Kq - 4 8",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R w Qk - 4 8",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R b Qk - 4 8",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R b K - 4 8",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R w q - 4 8",
    # Promozioni imminenti e pezzi già promossi (Bianco e Nero)
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "1rbq1rk1/p1P2ppp/2n5/8/8/2N5/P1p2PPP/1RBQ1RK1 w - - 0 15",
    "1rbq1rk1/p1P2ppp/2n5/8/8/2N5/P1p2PPP/1RBQ1RK1 b - - 0 15",
    "2Q2rk1/5ppp/8/8/8/8/5PPP/2q2RK1 b - - 0 28",
]


def build_200_test_fens(target_count: int = 200, seed: int = 2026) -> list[str]:
    rng = np.random.default_rng(seed)
    seen: set[str] = set()
    fens: list[str] = []

    def try_add(board: chess.Board) -> bool:
        fen = board.fen()
        key = " ".join(fen.split()[:4])
        if key in seen:
            return False
        seen.add(key)
        fens.append(fen)
        return True

    for raw_fen in CURATED_EDGE_FENS:
        b = chess.Board(raw_fen)
        try_add(b)

    # Raccolta mirata per garantire ricca copertura di EP reali, arrocchi e promozioni
    ep_collected = sum(1 for f in fens if f.split()[3] != "-")
    promo_collected = 4

    while len(fens) < target_count:
        b = chess.Board()
        max_plies = int(rng.integers(12, 130))
        for _ in range(max_plies):
            if b.is_game_over():
                break
            legal = list(b.legal_moves)

            # Favorisce promozioni, arrocchi e spinte doppie per massimizzare casi speciali
            special = [
                m
                for m in legal
                if m.promotion is not None
                or b.is_castling(m)
                or b.is_en_passant(m)
            ]
            if special and rng.random() < 0.45:
                mv = special[int(rng.integers(0, len(special)))]
            else:
                mv = legal[int(rng.integers(0, len(legal)))]

            b.push(mv)

            has_ep = b.has_legal_en_passant()
            has_promo_ready = any(m.promotion is not None for m in b.legal_moves)
            if has_ep and ep_collected < 35:
                if try_add(b):
                    ep_collected += 1
                    if len(fens) >= target_count:
                        break
            elif has_promo_ready and promo_collected < 30:
                if try_add(b):
                    promo_collected += 1
                    if len(fens) >= target_count:
                        break
            elif rng.random() < 0.18:
                if try_add(b) and len(fens) >= target_count:
                    break

    return fens[:target_count]


def dump_tokens_cpp(exe_path: Path, fen: str) -> np.ndarray:
    proc = subprocess.run(
        [str(exe_path), "--dump-tokens", fen],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"minichess_uci.exe --dump-tokens fallito su FEN={fen!r} (rc={proc.returncode}): {proc.stderr}"
        )
    vals = [int(x) for x in proc.stdout.strip().split()]
    if len(vals) != SEQ_LEN:
        raise ValueError(f"Lunghezza token C++ errata ({len(vals)} != {SEQ_LEN}) per FEN={fen!r}")
    return np.array(vals, dtype=np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verifica parità bit-per-bit al 100% tra minichess_uci.exe --dump-tokens e Python"
    )
    parser.add_argument(
        "--exe",
        type=str,
        default=str(BASE_DIR / "engine_native" / "minichess_uci.exe"),
        help="Percorso di minichess_uci.exe",
    )
    parser.add_argument("--count", type=int, default=200, help="Numero di FEN da testare (default: 200)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    exe_path = Path(args.exe).resolve()
    if not exe_path.is_file():
        print(f"[ERRORE] Eseguibile non trovato: {exe_path}", file=sys.stderr)
        return 1

    fens = build_200_test_fens(target_count=args.count, seed=args.seed)
    n_white = sum(1 for f in fens if f.split()[1] == "w")
    n_black = len(fens) - n_white
    n_castle = sum(1 for f in fens if f.split()[2] != "-")
    n_ep = sum(1 for f in fens if f.split()[3] != "-")
    n_promo = sum(
        1 for f in fens if any(m.promotion is not None for m in chess.Board(f).legal_moves)
    )

    print("=" * 76)
    print(f"[TEST ENCODING PARITY] Eseguibile: {exe_path}")
    print(
        f"  FEN totali: {len(fens)} | Bianco={n_white}, Nero={n_black} | "
        f"Con arrocco={n_castle} | Con EP legale={n_ep} | Con promozioni={n_promo}"
    )
    print("-" * 76)

    t0 = time.perf_counter()
    passed = 0
    mismatches: list[tuple[int, str, np.ndarray, np.ndarray]] = []

    for idx, fen in enumerate(fens):
        board = chess.Board(fen)
        py_fen_tok, _ = encode_fen_fast(fen)
        py_brd_tok, _ = encode_board_fast(board)
        assert np.array_equal(py_fen_tok, py_brd_tok), f"Inconsistenza interna Python su {fen}"

        cpp_tok = dump_tokens_cpp(exe_path, fen)
        if np.array_equal(py_fen_tok, cpp_tok):
            passed += 1
        else:
            mismatches.append((idx, fen, py_fen_tok, cpp_tok))

    dt = time.perf_counter() - t0
    pct = 100.0 * passed / max(1, len(fens))
    print(f"  Risultato : {passed}/{len(fens)} ({pct:.2f}%) posizioni identiche bit-per-bit in {dt:.2f}s")

    if mismatches:
        print(f"[FALLITO] Trovate {len(mismatches)} discrepanze:")
        for idx, fen, py_t, cpp_t in mismatches[:5]:
            diff_pos = np.where(py_t != cpp_t)[0].tolist()
            print(f"  #{idx} FEN: {fen}")
            print(f"    Indici diversi: {diff_pos}")
            print(f"    Python: {py_t.tolist()}")
            print(f"    C++   : {cpp_t.tolist()}")
        print("=" * 76)
        return 1

    print("  [100% PARITY OK] Tutti i 69 token (scacchiera canonica, flip Nero, arrocchi, EP) coincidono!")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
