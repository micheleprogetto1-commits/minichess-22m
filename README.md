# MiniChessFormer-2D (v2.0)

A **21.78M-parameter Chess Transformer** (`12L`, `d_model=384`, `12` heads, `d_head=32`, 2D Relative Positional Bias `225+35`, Lc0-style shared-projection Smolgen, ReLU² FFN) trained from scratch in **5 hours (0.88 epochs, 3.67 GB VRAM)** on a single **RTX 5050 Laptop GPU (8 GB)**.

With a C++20 + ONNX Runtime CUDA Graph MCTS engine (`5,000` sims, ~1.0 s/move) it scored **`+38 =22 -0` over 60 games** against Stockfish `UCI_LimitStrength` 2400–3150 (Stockfish at 0.05 s/move, 1 thread), for a pooled-tier estimate of **`3120 ± 137` Elo (MLE)** on the 2850–3150 gauntlet.

No tablebases, no opening book beyond a 5-opening benchmark suite. v1 (`r8_final`, 22.19M, ~2643 Elo) is kept below for comparison.

---

## Results (v2, `minichess_v2_2d_r1`)

Setup: C++20 UCI engine, `5,000` sims/move, `BatchSize=32`, `Contempt=0.05`; Stockfish `UCI_LimitStrength` with `UCI_Elo` tier, `0.05 s/move`, `Hash=32`, `Threads=1`. 5 balanced openings (Italian, QGD, Open Sicilian, Caro-Kann Exchange, Four Knights English), both colours. Games not finished in 220 plies are adjudicated by a depth-12 full-strength Stockfish eval (±250 cp).

| Gauntlet | Score | W-D-L | Notes | Raw log |
| :--- | :---: | :---: | :--- | :--- |
| SF 2400 / 2550 / 2700 (30 games) | **29.5 / 30** | `+29 =1 -0` | `10.0/10` vs SF 2700, 29 checkmates. MLE (`3200`) is clamped by the Elo ceiling of the tier set, not meaningful. | [`bench_elo_uci5000_2400_2700.json`](runs/minichess_v2_2d_r1/bench_elo_uci5000_2400_2700.json) |
| SF 2850 / 3000 / 3150 (30 games) | **19.5 / 30** | `+9 =21 -0` | `7.5/10` vs 2850, `6.5/10` vs 3000, `5.5/10` vs 3150. **`3120 ± 137` Elo MLE**, avg `4,917` NPS. | [`bench_elo_uci5000_2850_3150.json`](runs/minichess_v2_2d_r1/bench_elo_uci5000_2850_3150.json) |
| **Total** | **49 / 60** | **`+38 =22 -0`** | | |

> **Caveats.** Stockfish `UCI_Elo` (capped at 3190, 50 ms/move here) is **not** equal-clock CCRL Elo, and these numbers should not be read as CCRL ratings. 10 games per tier is a small sample; draws dominate against the strongest tiers. An earlier, separate 8-game run vs SF 3000/3150 ([`bench_elo_uci5000.json`](runs/minichess_v2_2d_r1/bench_elo_uci5000.json), not part of the 60 above) went `+0 =7 -1`, the loss being an `ADJUDICATED_LOSS` at the 220-ply cap. Next milestones: a clock-controlled `fastchess` CCRL gauntlet, native TensorRT FP8/INT8, MCGS and Syzygy.

### v1 vs v2 (same 30M-position dataset)

| | v1 `r8_final` | v2 `minichess_v2_2d_r1` |
| :--- | :---: | :---: |
| Params | 22.19M | **21.78M** |
| Training VRAM | 4.10 GB | **3.67 GB** |
| Val Loss | 5.2474 | **4.7991** |
| Top-1 policy accuracy | 24.89% | **30.94%** |
| Top-3 policy accuracy | 54.65% | **64.38%** |
| Score vs SF 2400–2700 (30 games) | 18.5 / 30 | **29.5 / 30** |
| Elo (MLE, SF `UCI_Elo`) | 2643 | **3120** (2850–3150 gauntlet) |

The two Elo figures come from different tier sets (v1: 2400–2700, v2: 2850–3150) and are not a controlled like-for-like measurement. The like-for-like row is the score vs SF 2400–2700.

### Training curve

![v2 training curve](assets/curva_chess_v2_2d_r1.png)

v1 curves: [`r8_final`](assets/curva_chess_r8_final.png), [`r7_30m`](assets/curva_chess_r7_30m.png).

### Games

[`showcase_pgn/`](showcase_pgn/) contains only real games produced by this repo, nothing hand-written.

- [`v2_vs_sf3000_3150_real_games_no_wins.pgn`](showcase_pgn/v2_vs_sf3000_3150_real_games_no_wins.pgn): the 8 games of the separate 5,000-sim run vs SF 3000/3150 above: 7 draws (4 threefold, 3 at the 220-ply cap) and 1 adjudicated loss. **No wins**; included because they are real high-level games, not because they flatter the engine.
- [`v2_vs_sf3000_black_checkmate_34moves.pgn`](showcase_pgn/v2_vs_sf3000_black_checkmate_34moves.pgn): a checkmate win vs SF 3000 from a 2-game `--save_pgn` smoke test at **800 sims**, not the 5,000-sim gauntlet.

The 5,000-sim gauntlets (38 wins) predate `--save_pgn` and exist only as JSON logs. `r8_final` vs `r7_30m` arena games are also in the folder.

---

## Quickstart (3 commands)

```bash
pip install -r requirements.txt
python download_weights.py            # v2 by default; use --version v1 for r8_final
python play_hostile.py --run_name minichess_v2_2d_r1
```

`play_hostile.py` opens a local web board (`http://127.0.0.1:8000`) and uses `engine_native/minichess_uci.exe` if compiled, otherwise falls back to Python GPU MCTS (`mcts_engine.py`).

### Build the native C++20 engine (Windows / MSVC + CUDA)

Requires VS 2022 Build Tools (MSVC C++20), CMake ≥ 3.24, CUDA 12/13 + cuDNN 9 DLLs (resolved from `.venv` PyTorch or `CUDA_PATH`). `CMakeLists.txt` fetches ONNX Runtime GPU.

```powershell
# From a VS 2022 x64 Native Tools prompt (or after vcvars64.bat)
cmake -S engine_native -B engine_native/build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build engine_native/build --config Release

python test_encoding_parity.py          # 200/200 FEN token parity
.\engine_native\minichess_uci.exe --perft

# Reproduce the v2 gauntlets (optionally dump all games with --save_pgn games.pgn)
python bench_elo.py --engine uci --run_name minichess_v2_2d_r1 --elos 2850,3000,3150 --games_per_elo 10 --sims 5000 --batch_size 32 --contempt 0.05 --save_pgn games.pgn
```

---

## Architecture & native engine

- **Model (`config.json`)**: `arch=chessformer2d`, `d_model=384`, `n_layers=12`, `n_heads=12` (`d_head=32`), `d_ff=1152`, ReLU² FFN, 2D relative positional bias (`225+35` learned entries), Smolgen (shared projection, `16`/square, bottleneck `128`, hidden `64`), spatial policy head (`d_head_spatial=128`). `21.78M` params.
- **Input (69 tokens)**: 64 squares (side-to-move perspective, vertical flip for Black) + 4 castling tokens + 1 legal en-passant file token (`29` = none).
- **Outputs**: 1,968-move canonical UCI policy logits + scalar win probability `value_wp`.
- **`engine_native/chess.hpp`**: header-only BMI2 `_pext_u64` bitboard movegen, **`184.9M` Perft NPS**, incremental Zobrist hash, exact legal e.p. pin check.
- **`engine_native/main.cpp`** (v2.0):
  - FP16 ONNX Runtime CUDA Graphs, `CudaPinned` IoBinding, batch buckets `{1, 8, 16, 24, 32, 48, 64}`; PyTorch-vs-ONNX `max_err = 3.0e-4`; `200/200` FEN encoding parity.
  - **Lc0 dynamic `c_puct`**: `c_init + c_factor·ln((N + c_base + 1)/c_base)`, defaults `1.75 / 2.50 / 19652` (`CPuctInit`, `CPuctFactor`, `CPuctBase`).
  - **Exact terminal / mate certainty propagation**: `PROVEN_WIN/LOSS/DRAW` propagated up the tree with shortest-mate preference; avoids stalemate traps (solves K+Q vs K mate-in-2 in 161 nodes).
  - **Smart early stopping** (`EarlyStop`, default on, `go nodes N` only): stops once ≥40% of the budget is spent, `N1 > N2 + remaining` and `Q1 ≥ Q2 − 0.01`. On a forced queen recapture: **`-47.5%` nodes, `1.80x` speedup** (single position, same move chosen).
  - 65,536-entry 4-way LRU transposition table, PUCT + FPU reduction, 2-fold repetition draw detection scored at `0.5 − contempt`, hash-verified tree reuse.

---

## Engineering & failure log

1. **Castling token bug (`e1h1` vs `e1g1`).** Lichess/Chess960 data encodes castling as king-to-rook, standard UCI emits king-destination. Castling got near-zero probability and the king stayed central. Taking `max(logit[e1g1], logit[e1h1])` (and the queenside pair) at legal-move extraction fixed it without retraining.

2. **Negative result: weight-tied recurrence (`LoopRes 18L`, `n_loops=2`).** Looping a shared middle block twice worsened validation loss by **`+0.26`** vs a plain 12-layer spatial stack and slowed inference. Dropping recurrence and spending the capacity on the spatial policy head unlocked ~1930 → 2600+ Elo in v1.

3. **Windows WDDM silent VRAM spill and display-off throttling.** At `B=512` WDDM did not raise OOM; it paged tensors to system RAM over PCIe and slowed training **6×**. Turning the laptop display off triggered power-plan GPU throttling, halving throughput (`1.5k → 0.7k pos/s`) until power settings were locked.

4. **C++ port and `OnnxRMSNorm` FP32 stash.** Direct FP16 ONNX export drifted in RMSNorm variance accumulation. An explicit FP32 variance stash (`export_onnx.py`) brought v1 PyTorch-vs-ONNX divergence to `max_err = 6.58e-4` (v2: `3.0e-4`), alongside `200/200` bit-exact FEN encoding parity (castling, pinned e.p., promotions, Black-to-move flips).

5. **MCTS 2-fold repetition blindness; why `B=32 DB=OFF` beat `B=64 DB=ON`.**
   - Checking only 3-fold repetition let a second visit hit the static TT and back up a winning eval for shuffling: up to `8/8` threefold draws in early UCI runs. Treating 2-fold repetitions (history or current path since the last irreversible move) as draw leaves at `0.5 − contempt`, plus validating `expected_counts == game_hash_counts` before tree reuse, cut threefold draws to `3/30` in the v1 5000-sim benchmark.
   - `B=64` with double buffering kept 128 leaves under virtual loss and deflected half of all waves off the principal variation (`SelDepth 8.8 → 7.5`). `B=32`, `DB=OFF` cut in-flight virtual loss 4×, gained `+1.3` ply of depth and improved tactical NPS (`16.8k–20.6k` vs `14.5k–19.4k`).

6. **2D inductive bias + Smolgen, and the MCTS solver (v2).**
   - Replacing flat positional handling with a 2D relative positional bias (`225+35`) and shared-projection Smolgen, with ReLU² FFN, lowered validation loss by **`-0.45`** (`5.2474 → 4.7991`) and raised Top-1 by **`+6.05%`** (`24.89% → 30.94%`) at fewer parameters and less VRAM, in a single 0.88-epoch run. In the 60-game gauntlet it had zero losses. Caveat: this is one training run and one seed; the architecture ablation was not isolated component by component.
   - The v1 engine could stumble into stalemate or drag won endgames to the ply cap because terminal knowledge was only backed up as averaged values. The proven-state solver plus shortest-mate preference addresses this; early stopping spends the saved nodes where the position is not forced. The early-stop speedup was measured on one forced-recapture position and the solver on one KQ vs K position; neither is a broad benchmark, and the effect of dynamic `c_puct` on Elo was not ablated.

---

## Repository layout

- `engine_native/` — C++20 UCI engine (`main.cpp`, `chess.hpp`, `CMakeLists.txt`, `uci_vocab.txt`)
- `play_hostile.py` — local web UI (native UCI or Python MCTS)
- `mcts_engine.py`, `trt_backend.py` — Python batched MCTS and CUDA Graph / TensorRT evaluator
- `bench_elo.py`, `tournament_arena.py` — Stockfish `UCI_Elo` MLE benchmark (`--save_pgn`) and round-robin arena
- `export_onnx.py`, `test_encoding_parity.py` — FP16 ONNX exporter and 200-FEN parity test
- `download_weights.py` — Hugging Face downloader (`--version {v2,v1}`)
- `assets/`, `showcase_pgn/` — training curves and real PGNs
- `runs/minichess_v2_2d_r1/` — `config.json`, `history.json`, benchmark JSONs (weights on Hugging Face)
