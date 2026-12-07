import io
import gc
import math
import copy
import json
import time
import argparse
import importlib.util
from pathlib import Path

import chess
import chess.polyglot
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from minichess import (
    RUNS_DIR,
    SEQ_LEN,
    NUM_MOVES,
    VALUE_BINS,
    MiniChessTransformer,
    encode_fen_fast,
)


def _fill_board_tokens(board: chess.Board, buf: bytearray) -> bool:
    """Riempie buf[0..68] (azzerato) leggendo direttamente i bitboard di chess.Board."""
    is_white = board.turn == chess.WHITE
    w_occ = board.occupied_co[chess.WHITE]
    b_occ = board.occupied_co[chess.BLACK]

    if is_white:
        own_occ, opp_occ = w_occ, b_occ
        flip = 0
    else:
        own_occ, opp_occ = b_occ, w_occ
        flip = 56

    for pt, bb_pt in (
        (1, board.pawns),
        (2, board.knights),
        (3, board.bishops),
        (4, board.rooks),
        (5, board.queens),
        (6, board.kings),
    ):
        bb = bb_pt & own_occ
        while bb:
            lsb = bb & -bb
            buf[(lsb.bit_length() - 1) ^ flip] = pt
            bb ^= lsb
        bb = bb_pt & opp_occ
        pt_opp = pt + 6
        while bb:
            lsb = bb & -bb
            buf[(lsb.bit_length() - 1) ^ flip] = pt_opp
            bb ^= lsb

    cr = board.clean_castling_rights()
    if is_white:
        buf[64] = 14 if (cr & chess.BB_H1) else 13
        buf[65] = 16 if (cr & chess.BB_A1) else 15
        buf[66] = 18 if (cr & chess.BB_H8) else 17
        buf[67] = 20 if (cr & chess.BB_A8) else 19
    else:
        buf[64] = 14 if (cr & chess.BB_H8) else 13
        buf[65] = 16 if (cr & chess.BB_A8) else 15
        buf[66] = 18 if (cr & chess.BB_H1) else 17
        buf[67] = 20 if (cr & chess.BB_A1) else 19

    ep = board.ep_square
    if ep is not None and board.has_legal_en_passant():
        buf[68] = 21 + (ep & 7)
    else:
        buf[68] = 29

    return is_white


def encode_board_fast(board: chess.Board) -> tuple[np.ndarray, bool]:
    """
    Codifica chess.Board in 69 token uint8 (prospettiva canonica: sempre tratto al Bianco)
    leggendo direttamente i bitboard, bit-per-bit identica a encode_fen_fast(board.fen()).
    """
    buf = bytearray(SEQ_LEN)
    is_white = _fill_board_tokens(board, buf)
    return np.frombuffer(buf, dtype=np.uint8), is_white


def board_material_wp(board: chess.Board) -> float:
    """Calcola la win-prob materiale direttamente dai bitboard (identica a fen_material_wp(board.fen()))."""
    w = board.occupied_co[chess.WHITE]
    b = board.occupied_co[chess.BLACK]
    diff = (
        100 * ((board.pawns & w).bit_count() - (board.pawns & b).bit_count())
        + 320 * ((board.knights & w).bit_count() - (board.knights & b).bit_count())
        + 330 * ((board.bishops & w).bit_count() - (board.bishops & b).bit_count())
        + 500 * ((board.rooks & w).bit_count() - (board.rooks & b).bit_count())
        + 900 * ((board.queens & w).bit_count() - (board.queens & b).bit_count())
    )
    if board.turn == chess.BLACK:
        diff = -diff
    if diff > 2500:
        diff = 2500
    elif diff < -2500:
        diff = -2500
    return 1.0 / (1.0 + math.exp(-0.00368208 * diff))


def load_chess_model(
    run_dir: Path | str,
    n_loops_override: int | None = None,
) -> nn.Module:
    """
    Legge config.json e i pesi safetensors da run_dir (o RUNS_DIR / run_dir):
    istanzia MiniChessFormer2D se config['arch'] == 'chessformer2d',
    MiniChessLoopRes se config['arch'] == 'loopres', altrimenti MiniChessTransformer.
    Se n_loops_override è specificato su arch='loopres', forza il numero di iterazioni del Core.
    """
    run_path = Path(run_dir)
    if not run_path.exists() and not run_path.is_absolute():
        cand = RUNS_DIR / run_path
        if cand.exists():
            run_path = cand

    cfg_path = run_path / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json non trovato in {run_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    weights_file = run_path / "best_model.safetensors"
    if not weights_file.exists():
        weights_file = run_path / "model.safetensors"
    if not weights_file.exists():
        raise FileNotFoundError(f"Nessun file pesi trovato in {run_path}")

    arch = str(cfg.get("arch", "")).lower()
    if arch == "chessformer2d":
        from minichess_v2 import MiniChessFormer2D

        model: nn.Module = MiniChessFormer2D(**cfg)
    elif arch == "loopres":
        from minichess_loopres import MiniChessLoopRes

        cfg_eff = dict(cfg)
        if n_loops_override is not None:
            cfg_eff["n_loops"] = max(1, int(n_loops_override))
        model = MiniChessLoopRes(**cfg_eff)
    else:
        tf_keys = {"d_model", "n_layers", "n_heads", "d_ff"}
        tf_cfg = {k: v for k, v in cfg.items() if k in tf_keys}
        model = MiniChessTransformer(**tf_cfg)

    model.load_state_dict(load_file(str(weights_file)))
    model.eval()
    return model


_MAT_VAL = {
    "P": 100, "N": 320, "B": 330, "R": 500, "Q": 900,
    "p": -100, "n": -320, "b": -330, "r": -500, "q": -900,
}


def fen_material_wp(fen: str) -> float:
    """Calcola la win-prob materiale da FEN (identica a board_material_wp, senza import incrociati)."""
    sp1 = fen.find(" ")
    placement = fen[:sp1]
    side = fen[sp1 + 1]
    diff = 0
    for ch in placement:
        v = _MAT_VAL.get(ch)
        if v:
            diff += v
    if side == "b":
        diff = -diff
    if diff > 2500:
        diff = 2500
    elif diff < -2500:
        diff = -2500
    return 1.0 / (1.0 + math.exp(-0.00368208 * diff))


class _EvalGraphModule(nn.Module):
    """Wrapper statico che fonde MiniChessTransformer + riduzione HL-Gauss WinProb nel grafo."""

    def __init__(self, model: MiniChessTransformer, device: torch.device):
        super().__init__()
        self.model = model
        bin_vals = (torch.arange(VALUE_BINS, device=device, dtype=torch.float32) + 0.5) / float(VALUE_BINS)
        self.register_buffer("bin_vals", bin_vals, persistent=False)

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p_logits, v_logits = self.model(idx)
        wp = (F.softmax(v_logits, dim=-1) * self.bin_vals[None, :]).sum(dim=-1)
        return p_logits, wp


class FastChessEvaluator:
    """
    Backend di inferenza veloce per MiniChessTransformer su RTX 5050 (Blackwell):
      - 'cudagraph': torch.compile(mode='reduce-overhead') su tensore statico [batch_size, 69] int64
      - 'trt'      : compilazione FP16 tramite torch_tensorrt / tensorrt_rtx con fallback a 'cudagraph'
      - 'eager'    : fallback standard BF16 in torch.inference_mode()
    """

    def __init__(
        self,
        run_name: str,
        backend: str = "cudagraph",
        batch_size: int = 32,
        mat_weight: float = 0.05,
        model: MiniChessTransformer | None = None,
        n_loops_override: int | None = None,
    ):
        req_backend = backend.lower().strip()
        if req_backend not in ("cudagraph", "trt", "eager"):
            raise ValueError(f"Backend non valido: {backend!r}. Valori ammessi: 'cudagraph', 'trt', 'eager'.")

        torch.set_float32_matmul_precision("high")
        self.run_name = run_name
        self.batch_size = max(1, int(batch_size))
        self.mat_weight = float(mat_weight)
        self.n_loops_override = (
            max(1, int(n_loops_override)) if n_loops_override is not None else None
        )

        if model is not None:
            first_param = next(model.parameters())
            self.device = first_param.device
            base_model = model
            if self.n_loops_override is not None and hasattr(base_model, "n_loops"):
                base_model.n_loops = self.n_loops_override
            base_model.eval()
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            run_dir = RUNS_DIR / run_name
            base_model = load_chess_model(run_dir, n_loops_override=self.n_loops_override)

        self._compiled_fn = None
        self._trt_runner = None
        self._static_x: torch.Tensor | None = None
        self._host_x: torch.Tensor | None = None
        self._host_x_np: np.ndarray | None = None
        self._host_p: torch.Tensor | None = None
        self._host_p_np: np.ndarray | None = None
        self._host_wp: torch.Tensor | None = None
        self._host_wp_np: np.ndarray | None = None

        if self.device.type != "cuda":
            if req_backend != "eager":
                print(f"[FAST EVAL] Avviso: CUDA non disponibile, fallback da '{req_backend}' a 'eager' su CPU.")
            self.model = base_model.to(self.device).eval()
            self.eval_mod = _EvalGraphModule(self.model, self.device).eval()
            self.backend = "eager"
            return

        trt_src_model = copy.deepcopy(base_model) if req_backend == "trt" else None

        # Se i pesi condivisi sono già su CUDA in BF16, .to() è un no-op e mantiene gli stessi tensori in VRAM
        bf16_base = base_model.to(device=self.device, dtype=torch.bfloat16).eval()
        self.model = bf16_base
        self.eval_mod = _EvalGraphModule(bf16_base, self.device).eval()
        self._alloc_static_buffers()

        if req_backend == "trt":
            try:
                if not self._try_init_trt(trt_src_model):
                    self._try_init_cudagraph()
            finally:
                del trt_src_model
        elif req_backend == "cudagraph":
            self._try_init_cudagraph()
        else:
            self.backend = "eager"

    def _alloc_static_buffers(self) -> None:
        self._static_x = torch.zeros((self.batch_size, SEQ_LEN), dtype=torch.int64, device=self.device)
        self._host_x = torch.zeros((self.batch_size, SEQ_LEN), dtype=torch.int64, pin_memory=True)
        self._host_x_np = self._host_x.numpy()
        self._scratch_buf = bytearray(SEQ_LEN)
        self._scratch_np = np.frombuffer(self._scratch_buf, dtype=np.uint8)
        self._host_p = torch.empty((self.batch_size, NUM_MOVES), dtype=torch.float32, pin_memory=True)
        self._host_p_np = self._host_p.numpy()
        self._host_wp = torch.empty((self.batch_size,), dtype=torch.float32, pin_memory=True)
        self._host_wp_np = self._host_wp.numpy()

    def close(self) -> None:
        """Rilascia esplicitamente grafi compilati, modelli e buffer pinned/CUDA per evitare VRAM leak."""
        self._compiled_fn = None
        self._trt_runner = None
        self._static_x = None
        self._host_x = None
        self._host_x_np = None
        self._scratch_buf = None
        self._scratch_np = None
        self._host_p = None
        self._host_p_np = None
        self._host_wp = None
        self._host_wp_np = None
        self.eval_mod = None
        self.model = None

    def _try_init_trt(self, fp32_cpu_model: MiniChessTransformer) -> bool:
        has_torch_trt = importlib.util.find_spec("torch_tensorrt") is not None
        has_trt_rtx = importlib.util.find_spec("tensorrt_rtx") is not None
        if not has_torch_trt and not has_trt_rtx:
            print(
                "[FAST EVAL] Avviso: né 'torch_tensorrt' né 'tensorrt_rtx' risultano installati. "
                "Fallback automatico a 'cudagraph'."
            )
            return False

        fp16_base = copy.deepcopy(fp32_cpu_model).to(device=self.device, dtype=torch.float16).eval()
        fp16_mod = _EvalGraphModule(fp16_base, self.device).eval()

        if has_torch_trt:
            try:
                import torch_tensorrt  # type: ignore

                with torch.inference_mode():
                    trt_gm = torch_tensorrt.compile(
                        fp16_mod,
                        inputs=[torch_tensorrt.Input(shape=(self.batch_size, SEQ_LEN), dtype=torch.int64)],
                        enabled_precisions={torch.float16},
                        truncate_long_and_double=True,
                    )
                    for _ in range(2):
                        _ = trt_gm(self._static_x)
                    torch.cuda.synchronize()
                self._trt_runner = trt_gm
                self.backend = "trt"
                return True
            except Exception as exc:
                print(f"[FAST EVAL] Avviso: compilazione torch_tensorrt FP16 fallita ({exc}). Fallback a 'cudagraph'.")
                return False

        try:
            import tensorrt_rtx as trt  # type: ignore

            onnx_buf = io.BytesIO()
            with torch.inference_mode():
                torch.onnx.export(
                    fp16_mod,
                    (self._static_x,),
                    onnx_buf,
                    input_names=["idx"],
                    output_names=["policy_logits", "winprob"],
                    opset_version=18,
                    do_constant_folding=True,
                )

            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            net_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            network = builder.create_network(net_flags)
            parser = trt.OnnxParser(network, logger)
            if not parser.parse(onnx_buf.getvalue()):
                errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(errs)

            config = builder.create_builder_config()
            if hasattr(trt.BuilderFlag, "FP16"):
                config.set_flag(trt.BuilderFlag.FP16)
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("build_serialized_network ha restituito None")

            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(serialized)
            context = engine.create_execution_context()

            out_p = torch.empty((self.batch_size, NUM_MOVES), dtype=torch.float32, device=self.device)
            out_wp = torch.empty((self.batch_size,), dtype=torch.float32, device=self.device)
            context.set_tensor_address("idx", int(self._static_x.data_ptr()))
            context.set_tensor_address("policy_logits", int(out_p.data_ptr()))
            context.set_tensor_address("winprob", int(out_wp.data_ptr()))

            def _run_trt_rtx(
                x_static: torch.Tensor,
                _keepalive=(logger, runtime, engine),
            ) -> tuple[torch.Tensor, torch.Tensor]:
                context.set_tensor_address("idx", int(x_static.data_ptr()))
                stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
                if not context.execute_async_v3(stream_ptr):
                    raise RuntimeError("tensorrt_rtx execute_async_v3 fallita")
                return out_p, out_wp

            with torch.inference_mode():
                for _ in range(2):
                    _ = _run_trt_rtx(self._static_x)
                torch.cuda.synchronize()

            self._trt_runner = _run_trt_rtx
            self.backend = "trt"
            return True
        except Exception as exc:
            print(f"[FAST EVAL] Avviso: compilazione tensorrt_rtx FP16 fallita ({exc}). Fallback a 'cudagraph'.")
            return False

    def _try_init_cudagraph(self) -> None:
        try:
            compiled = torch.compile(self.eval_mod, mode="reduce-overhead", dynamic=False)
            with torch.inference_mode():
                for _ in range(3):
                    if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                        torch.compiler.cudagraph_mark_step_begin()
                    _ = compiled(self._static_x)
                torch.cuda.synchronize()
            self._compiled_fn = compiled
            self.backend = "cudagraph"
        except Exception as exc:
            print(f"[FAST EVAL] Avviso: compilazione cudagraph fallita ({exc}). Fallback automatico a 'eager'.")
            self._compiled_fn = None
            self.backend = "eager"

    def _run_static_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.backend == "trt" and self._trt_runner is not None:
            return self._trt_runner(self._static_x)
        if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        return self._compiled_fn(self._static_x)

    @torch.inference_mode()
    def eval_fens(self, fens: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """
        Valuta una lista di FEN restituendo (policy_logits_np [N, 1968], winprob_np [N]):
          - deduplica automaticamente i FEN identici (sui 4 campi scacchistici canonici);
          - applica il blending materiale (1 - mat_weight) * neural_wp + mat_weight * mat_wp.
        """
        n_in = len(fens)
        if n_in == 0:
            return (
                np.empty((0, NUM_MOVES), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        uniq_map: dict[str, int] = {}
        uniq_fens: list[str] = []
        inv_idx = np.empty(n_in, dtype=np.int32)
        for i, fen in enumerate(fens):
            parts = fen.split()
            key = f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}" if len(parts) >= 4 else fen
            uid = uniq_map.get(key)
            if uid is None:
                uid = len(uniq_fens)
                uniq_map[key] = uid
                uniq_fens.append(key)
            inv_idx[i] = uid

        n_u = len(uniq_fens)
        uniq_p = np.empty((n_u, NUM_MOVES), dtype=np.float32)
        uniq_wp = np.empty((n_u,), dtype=np.float32)

        if self.backend in ("cudagraph", "trt"):
            bs = self.batch_size
            host_np = self._host_x_np
            for start in range(0, n_u, bs):
                end = min(start + bs, n_u)
                k = end - start
                for j in range(k):
                    tok, _ = encode_fen_fast(uniq_fens[start + j])
                    if tok is None:
                        raise ValueError(f"FEN non valido: {uniq_fens[start + j]!r}")
                    host_np[j] = tok
                if k < bs:
                    host_np[k:] = 0

                self._static_x.copy_(self._host_x, non_blocking=True)
                p_t, wp_t = self._run_static_batch()
                uniq_p[start:end] = p_t[:k].detach().cpu().numpy()
                uniq_wp[start:end] = wp_t[:k].detach().cpu().numpy()
        else:
            arrs = np.empty((n_u, SEQ_LEN), dtype=np.int64)
            for j, uf in enumerate(uniq_fens):
                tok, _ = encode_fen_fast(uf)
                if tok is None:
                    raise ValueError(f"FEN non valido: {uf!r}")
                arrs[j] = tok
            eager_bs = max(self.batch_size, 256)
            for start in range(0, n_u, eager_bs):
                end = min(start + eager_bs, n_u)
                x = torch.from_numpy(arrs[start:end]).to(self.device, dtype=torch.int64)
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        p_t, wp_t = self.eval_mod(x)
                else:
                    p_t, wp_t = self.eval_mod(x)
                uniq_p[start:end] = p_t.detach().cpu().numpy()
                uniq_wp[start:end] = wp_t.detach().cpu().numpy()

        if self.mat_weight != 0.0:
            mat_wps = np.fromiter(
                (fen_material_wp(uf) for uf in uniq_fens),
                dtype=np.float32,
                count=n_u,
            )
            uniq_wp = (1.0 - self.mat_weight) * uniq_wp + self.mat_weight * mat_wps

        if n_u == n_in:
            return uniq_p, uniq_wp
        return uniq_p[inv_idx], uniq_wp[inv_idx]

    @torch.inference_mode()
    def eval_boards(
        self,
        boards: list[chess.Board],
        *,
        deduplicate: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Valuta direttamente una lista di chess.Board senza generare stringhe FEN:
          - deduplica opzionalmente tramite Zobrist hash intero;
          - codifica i token direttamente dai bitboard in memoria pinned;
          - sovrappone il calcolo di board_material_wp su CPU all'esecuzione GPU.
        """
        n_in = len(boards)
        if n_in == 0:
            return (
                np.empty((0, NUM_MOVES), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        if deduplicate and n_in > 1:
            uniq_map: dict[int, int] = {}
            uniq_boards: list[chess.Board] = []
            inv_idx = np.empty(n_in, dtype=np.int32)
            for i, b in enumerate(boards):
                zh = chess.polyglot.zobrist_hash(b)
                uid = uniq_map.get(zh)
                if uid is None:
                    uid = len(uniq_boards)
                    uniq_map[zh] = uid
                    uniq_boards.append(b)
                inv_idx[i] = uid
        else:
            uniq_boards = boards
            inv_idx = None

        n_u = len(uniq_boards)
        uniq_p = np.empty((n_u, NUM_MOVES), dtype=np.float32)
        uniq_wp = np.empty((n_u,), dtype=np.float32)
        use_mat = self.mat_weight != 0.0
        mat_wps = np.empty((n_u,), dtype=np.float32) if use_mat else None

        if self.backend in ("cudagraph", "trt"):
            bs = self.batch_size
            host_np = self._host_x_np
            host_p = self._host_p
            host_p_np = self._host_p_np
            host_wp = self._host_wp
            host_wp_np = self._host_wp_np
            stream = torch.cuda.current_stream(self.device)

            scratch_buf = self._scratch_buf
            scratch_np = self._scratch_np
            zero_bytes = b"\x00" * SEQ_LEN
            for start in range(0, n_u, bs):
                end = min(start + bs, n_u)
                k = end - start
                for j in range(k):
                    scratch_buf[:] = zero_bytes
                    _fill_board_tokens(uniq_boards[start + j], scratch_buf)
                    host_np[j] = scratch_np
                if k < bs:
                    host_np[k:] = 0

                self._static_x.copy_(self._host_x, non_blocking=True)
                p_t, wp_t = self._run_static_batch()
                host_p[:k].copy_(p_t[:k], non_blocking=True)
                host_wp[:k].copy_(wp_t[:k], non_blocking=True)

                # Sovrappone il calcolo materiale su CPU mentre la GPU esegue il batch
                if use_mat:
                    for j in range(k):
                        mat_wps[start + j] = board_material_wp(uniq_boards[start + j])

                stream.synchronize()
                uniq_p[start:end] = host_p_np[:k]
                uniq_wp[start:end] = host_wp_np[:k]
        else:
            arrs = np.empty((n_u, SEQ_LEN), dtype=np.int64)
            for j, ub in enumerate(uniq_boards):
                buf = bytearray(SEQ_LEN)
                _fill_board_tokens(ub, buf)
                arrs[j] = np.frombuffer(buf, dtype=np.uint8)
                if use_mat:
                    mat_wps[j] = board_material_wp(ub)
            eager_bs = max(self.batch_size, 256)
            for start in range(0, n_u, eager_bs):
                end = min(start + eager_bs, n_u)
                x = torch.from_numpy(arrs[start:end]).to(self.device, dtype=torch.int64)
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        p_t, wp_t = self.eval_mod(x)
                else:
                    p_t, wp_t = self.eval_mod(x)
                uniq_p[start:end] = p_t.detach().cpu().numpy()
                uniq_wp[start:end] = wp_t.detach().cpu().numpy()

        if use_mat:
            uniq_wp = (1.0 - self.mat_weight) * uniq_wp + self.mat_weight * mat_wps

        if inv_idx is None or n_u == n_in:
            return uniq_p, uniq_wp
        return uniq_p[inv_idx], uniq_wp[inv_idx]


def _generate_bench_fens(target_count: int = 64, seed: int = 42) -> list[str]:
    """Genera target_count FEN scacchistici legali e distinti per benchmark senza deduplicazione banale."""
    rng = np.random.default_rng(seed)
    seen_keys: set[str] = set()
    fens: list[str] = []
    while len(fens) < target_count:
        board = chess.Board()
        for _ in range(48):
            if board.is_game_over():
                break
            fen = board.fen()
            key = fen.rsplit(" ", 2)[0]
            if key not in seen_keys:
                seen_keys.add(key)
                fens.append(fen)
                if len(fens) >= target_count:
                    break
            legal = list(board.legal_moves)
            board.push(legal[int(rng.integers(0, len(legal)))])
    return fens


def run_cli_benchmark(
    run_name: str,
    backend: str = "cudagraph",
    mat_weight: float = 0.05,
    warmup: int = 25,
    iters: int = 120,
    n_loops: int | None = None,
) -> None:
    batch_sizes = (1, 16, 32, 64)
    fens_pool = _generate_bench_fens(max(batch_sizes), seed=42)
    boards_pool = [chess.Board(f) for f in fens_pool]
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    loops_tag = f" | n_loops={n_loops}" if n_loops is not None else ""

    print("=" * 76)
    print(f"[BENCH trt_backend] Run={run_name}{loops_tag} | Richiesto='{backend}' | Device={dev_name}")
    print(f"                    PyTorch={torch.__version__} | Warmup={warmup} | Iters={iters}")
    print("-" * 76)
    print(f"{'Batch':>6s} | {'Backend Attivo':<14s} | {'Latenza Batch':>14s} | {'Latenza/Pos':>12s} | {'Throughput':>14s}")
    print("-" * 76)

    for b in batch_sizes:
        ev = FastChessEvaluator(
            run_name=run_name,
            backend=backend,
            batch_size=b,
            mat_weight=mat_weight,
            n_loops_override=n_loops,
        )
        batch_boards = boards_pool[:b]

        for _ in range(warmup):
            _ = ev.eval_boards(batch_boards, deduplicate=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = ev.eval_boards(batch_boards, deduplicate=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-9)

        ms_batch = (dt / iters) * 1000.0
        ms_pos = ms_batch / b
        nps = (b * iters) / dt
        print(
            f"{b:6d} | {ev.backend:<14s} | {ms_batch:11.3f} ms | {ms_pos:9.3f} ms | {nps:10,.0f} NPS",
            flush=True,
        )

        del ev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("=" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backend inferenza veloce MiniChess-22M (CUDAGraph / TRT / Eager)")
    parser.add_argument("--bench", action="store_true", help="Esegue il benchmark di latenza e NPS a B=1,16,32,64")
    parser.add_argument("--run_name", type=str, default="minichess_22m_r4", help="Nome cartella modello in runs/")
    parser.add_argument("--backend", type=str, default="cudagraph", choices=["cudagraph", "trt", "eager"])
    parser.add_argument("--mat_weight", type=float, default=0.05, help="Peso dell'ancora materiale (default: 0.05)")
    parser.add_argument("--n_loops", type=int, default=None, help="Override n_loops per modelli LoopRes (es. 1 per 12L+Spatial)")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=120)
    args = parser.parse_args()

    if not args.bench:
        parser.print_help()
        return
    run_cli_benchmark(
        run_name=args.run_name,
        backend=args.backend,
        mat_weight=args.mat_weight,
        warmup=args.warmup,
        iters=args.iters,
        n_loops=args.n_loops,
    )


if __name__ == "__main__":
    main()
