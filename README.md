# MiniChess-22M

A **22.19M-parameter Chess Transformer** trained from scratch on a single **NVIDIA RTX 5050 Laptop GPU (8 GB VRAM)**, reaching **`2643 ± 135 Elo`** against Stockfish `UCI_LimitStrength` (**`6.5/10` vs Stockfish 2700**, 5 checkmates), powered by a custom **C++20 + ONNX Runtime CUDA Graph** UCI engine hitting **~7,000 NPS** (`10,023 NPS` peak, `175.7M` Perft NPS).

No endgame tablebases, no opening book beyond the standard 5-opening benchmark suite, no Stockfish-labeled distillation at inference time—just a 12-layer Transformer (`d_model=384`, 6 heads, spatial policy head) paired with batched PUCT MCTS.

---

## Benchmark Progression (vs Stockfish `UCI_Elo`)

All Elo numbers below are Maximum Likelihood (MLE) estimates from the raw JSON logs in `runs/`, played across 5 balanced openings (Italian, QGD, Open Sicilian, Caro-Kann Exchange, Four Knights English) as both White and Black (`sf_time = 0.05s/move`, `Hash = 32 MB`, `Threads = 1`).

| Run | Architecture / Training Milestone | Search Engine | Elo (MLE ± 95% CI) | Avg NPS | Source |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `r3c` | 22M baseline Transformer | Python Hostile L10 | `1632 ± 153` | — | `runs/minichess_22m_r3c/bench_elo_L10.json` |
| `r4` | Extended pretraining + policy/value calibration | Python MCTS-800 | `1804 ± 157` | 1,444 | `runs/minichess_22m_r4/bench_elo_mcts800.json` |
| `r5_loopres` | LoopRes architecture (`n_loops=1` override) | Python MCTS-1200 | `1930 ± 183` | 2,643 | `runs/minichess_22m_r5_loopres/bench_elo_mcts1200_loops1.json` |
| `r6_spatial12` | 12L + Spatial Policy Head (`d_head=128`) | Python MCTS-2400 | `2280 ± 174` | 2,477 | `runs/minichess_22m_r6_spatial12/bench_elo_mcts2400.json` |
| `r7_30m` | 30M-position training scale-up | Python MCTS-2400 | `2535 ± 139` | 2,230 | `runs/minichess_22m_r7_30m/bench_elo_mcts2400.json` |
| **`r8_final`** | **Final 12L Spatial Transformer (22.19M params)** | **C++20 UCI MCTS-5000 (`B=32`, `Contempt=0.05`)** | **`2643 ± 135`** | **6,964** *(10,023 peak)* | [`runs/minichess_22m_r8_final/bench_elo_uci5000.json`](runs/minichess_22m_r8_final/bench_elo_uci5000.json) |

### `r8_final` @ C++20 UCI MCTS-5000 Tier Breakdown (30 games)

Raw log: [`runs/minichess_22m_r8_final/bench_elo_uci5000.json`](runs/minichess_22m_r8_final/bench_elo_uci5000.json) (`mat_weight=0.04`, `contempt=0.05`, `batch_size=32`, `DoubleBuffer=false`):

| Opponent | Score | W-D-L | White / Black | Perf Elo | Avg NPS | Peak Game NPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stockfish 2400 | **7.5 / 10** | `+7 =1 -2` | W: 3.5/5 · B: 4.0/5 | 2591 | 6,591 | 7,329 |
| Stockfish 2550 | **4.5 / 10** | `+4 =1 -5` | W: 3.0/5 · B: 1.5/5 | 2515 | 6,600 | 7,619 |
| Stockfish 2700 | **6.5 / 10** | `+5 =3 -2` | W: 3.5/5 · B: 3.0/5 | 2808 | 7,701 | **10,023** |
| **Total (30 games)** | **18.5 / 30 (61.7%)** | **`+16 =5 -9`** | **16 checkmates · 3 threefold draws** | **`2643 ± 135` MLE** | **6,964** | **10,023** |

*Note on variance:* With 10 games per tier, individual tier scores fluctuate (notice `4.5/10` vs SF 2550 alongside `6.5/10` vs SF 2700); the pooled 30-game logistic MLE (`2643 ± 135`, 95% CI) is the reliable estimate.

### Training Curves

| `r8_final` | `r7_30m` |
| :---: | :---: |
| ![r8_final training curve](assets/curva_chess_r8_final.png) | ![r7_30m training curve](assets/curva_chess_r7_30m.png) |

Real C++20 Arena checkmate games between `r8_final` and `r7_30m` are in [`showcase_pgn/`](showcase_pgn/) (aggregate tournament report: [`runs/arena_report.json`](runs/arena_report.json)).

---

## Quickstart (3 Commands)

```bash
pip install -r requirements.txt
python download_weights.py
python play_hostile.py --run_name minichess_22m_r8_final
```

`play_hostile.py` opens a local web chessboard (`http://127.0.0.1:8000`) and automatically uses `engine_native/minichess_uci.exe` if compiled, falling back to Python GPU MCTS (`mcts_engine.py`) otherwise.

### Optional: Build the Native C++20 UCI Engine (Windows / MSVC + CUDA)

Requires Visual Studio 2022 Build Tools (MSVC C++20), CMake ≥ 3.24, and CUDA 12/13 + cuDNN 9 DLLs (automatically resolved from `.venv` PyTorch or `CUDA_PATH`). `CMakeLists.txt` fetches ONNX Runtime GPU automatically.

```powershell
# From a VS 2022 x64 Native Tools Command Prompt (or after calling vcvars64.bat)
cmake -S engine_native -B engine_native/build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build engine_native/build --config Release

# Verify bit-for-bit token parity (200/200 FENs), Perft (175.7M nps), and CUDA Graph speed
python test_encoding_parity.py
.\engine_native\minichess_uci.exe --perft
.\engine_native\minichess_uci.exe --bench 5000 32

# Reproduce the Stockfish benchmark
python bench_elo.py --engine uci --run_name minichess_22m_r8_final --elos 2400,2550,2700 --games_per_elo 10 --sims 5000 --batch_size 32 --contempt 0.05 --mat_weight 0.04
```

---

## Architecture & Native Engine Overview

- **Model (`config.json`)**: `d_model=384`, `n_layers=12`, `n_heads=6`, `d_ff=1536`, `n_loops=1`, `spatial_policy=true` (`d_head_spatial=128`), `22.19M` parameters.
- **Input encoding (69 tokens)**: 64 canonical board squares (side-to-move perspective, vertical flip for Black) + 4 castling right tokens + 1 legal en-passant file token (`29` if no legal e.p.).
- **Output heads**: 1,968-move canonical UCI policy logits + scalar side-to-move win probability `value_wp`.
- **Native engine (`engine_native/`)**:
  - `chess.hpp`: header-only BMI2 `_pext_u64` bitboard movegen (`175.7M` Perft NPS on RTX 5050 Laptop CPU), incremental Zobrist hashing, exact legal e.p. pin check.
  - `main.cpp`: UCI protocol, 65,536-entry 4-way set-associative LRU Transposition Table, ONNX Runtime GPU with `CudaPinned` `IoBinding` and pre-captured CUDA Graphs for batch buckets `{1, 8, 16, 24, 32, 48, 64}`, PUCT + FPU reduction, 2-fold repetition draw detection with `Contempt`, and hash-verified Tree Reuse.

---

## Engineering & Failure Log

Real bugs, negative experiments, and profiling surprises encountered while pushing this from ~1600 to ~2643 Elo on an 8 GB laptop GPU:

1. **The Castling Token Bug (`e1h1` vs `e1g1`)**
   Lichess/Chess960 training data encodes castling as king-to-rook (`e1h1`, `e1a1`), whereas standard UCI movegen emits king-destination (`e1g1`, `e1c1`). Before fixing this, castling moves received near-zero probability mass and the engine kept its king in the center. Taking `max(logit[e1g1], logit[e1h1])` (and `max(logit[e1c1], logit[e1a1])`) during legal-move extraction immediately restored normal castling without retraining.

2. **Negative Experiment: Weight-Tied Recurrence (`LoopRes 18L`, `n_loops=2`)**
   Looping a shared middle block twice (`18` effective layers via `n_loops=2`) sounded great on paper for 22M parameters, but degraded validation loss by **`+0.26`** compared to a clean 12-layer spatial stack (`n_loops=1`) and slowed inference. Dropping recurrence (`n_loops=1`) and investing capacity into the spatial policy head (`r6_spatial12` → `r8_final`) unlocked the jump from ~1930 to 2600+ Elo.

3. **Windows WDDM Silent VRAM Spill & Display-Off Throttling**
   - On Windows WDDM with 8 GB VRAM, pushing training batch size to `B=512` did **not** raise CUDA OOM—WDDM silently paged tensors into system RAM over PCIe, slowing training by **6×**. Keeping working sets strictly inside physical VRAM eliminated the cliff.
   - Turning off the laptop display triggered Windows modern-standby / power-plan GPU throttling, silently halving throughput from **`1.5k pos/s` → `0.7k pos/s`** mid-run until power settings and AC Turbo mode were locked.

4. **C++20 Port & `OnnxRMSNorm` FP32 Stash**
   Exporting the PyTorch model directly to FP16 ONNX introduced numerical drift in RMSNorm variance accumulation. Rewriting the export layer (`export_onnx.py`) with an explicit FP32 variance stash (`OnnxRMSNorm`) brought PyTorch-vs-ONNX policy/value divergence down to **`max_err = 6.58e-4`**, paired with **`200/200` bit-for-bit FEN encoding parity** (`test_encoding_parity.py`) across castling, pinned en-passant, promotions, and Black-to-move flips.

5. **MCTS 2-Fold Repetition Blindness & Why `BatchSize=32 DB=OFF` Beat `BatchSize=64 DB=ON`**
   - Checking only 3-fold repetition (`rep_cnt >= 3`) caused a severe failure mode: reaching a previously seen position for the **2nd** time bypassed the draw check, hit the static neural Transposition Table, and backed up a winning eval (e.g. `+900 cp`) for shuffling—producing up to **`8/8` `THREEFOLD_REPETITION` draws** in early UCI runs. Treating **2-fold repetitions** (in game history or along the current search path, after the last irreversible move) as draw leaves scored at `0.5 - contempt` from root's perspective—plus validating `expected_counts == game_hash_counts` before Tree Reuse—cut threefold draws to **`3/30`** in the 5000-sim benchmark.
   - Profiling `BatchSize=64` with 2-slot Double Buffering (`DB=ON`) vs `BatchSize=32` synchronous (`DB=OFF`) on AC Turbo revealed that C++20 CPU selection takes only ~45 µs per 32-leaf wave—less than OS mutex/condvar thread wake-up overhead. Meanwhile `B=64 DB=ON` kept **128 leaves simultaneously in Virtual Loss** and deflected half of all waves off the principal variation (`SelDepth` dropped from `8.8` to `7.5`). Switching to **`BatchSize=32, DB=OFF`** cut in-flight Virtual Loss by **4×** (`32` vs `128`), gained **`+1.3` ply** average tactical depth, and improved tactical NPS (`16.8k–20.6k NPS` vs `14.5k–19.4k NPS`).

---

## Repository Layout

- `engine_native/` — C++20 UCI engine (`main.cpp`, `chess.hpp`, `CMakeLists.txt`, `uci_vocab.txt`)
- `play_hostile.py` — Interactive local Web UI (auto-detects native UCI or Python MCTS)
- `mcts_engine.py`, `trt_backend.py` — Python batched MCTS and CUDA Graph / TensorRT evaluator
- `bench_elo.py`, `tournament_arena.py` — Stockfish `UCI_Elo` MLE benchmark and round-robin arena
- `export_onnx.py`, `test_encoding_parity.py` — FP16 ONNX exporter and 200-FEN C++/Python parity test
- `download_weights.py` — Hugging Face weight downloader for `minichess_22m_r8_final`
- `assets/`, `showcase_pgn/` — Training curves and real checkmate PGNs
