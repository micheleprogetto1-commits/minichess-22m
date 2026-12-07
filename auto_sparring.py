"""
Entrypoint compatto a zero codice duplicato collegato a sparring_trainer.py
(compatibile con HostileChessEngine, minichess.py e data_chess/mistakes.bin).
"""
from sparring_trainer import build_arg_parser, run_sparring_loop


def main():
    parser = build_arg_parser(
        "Auto-Sparring Active Learning per MiniChess-22M (wrapper diretto di sparring_trainer.py)"
    )
    args = parser.parse_args()
    run_sparring_loop(args)


if __name__ == "__main__":
    main()
