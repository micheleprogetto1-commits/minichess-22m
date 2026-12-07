import argparse
import copy
import subprocess
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from minichess import (
    BASE_DIR,
    ID_TO_UCI,
    NUM_MOVES,
    RUNS_DIR,
    SEQ_LEN,
    VALUE_BINS,
    encode_fen_fast,
)
from trt_backend import _EvalGraphModule, _generate_bench_fens, load_chess_model

_CUSTOM_SYMBOLICS_REGISTERED = False


def _register_onnx_opset23_symbolics() -> None:
    """
    Registra i symbolic nativi ONNX Opset 23 per:
      - aten::rms_norm -> RMSNormalization (singolo kernel CUDA fuso, accumulo FP32 stash_type=1)
      - aten::scaled_dot_product_attention -> Attention (FlashAttention nativo in ORT 1.32 CUDA EP)
    """
    global _CUSTOM_SYMBOLICS_REGISTERED
    if _CUSTOM_SYMBOLICS_REGISTERED:
        return

    fp32_eps = float(torch.finfo(torch.float32).eps)

    def _sym_rms_norm(g, x, normalized_shape, weight, eps):
        return g.op(
            "RMSNormalization",
            x,
            weight,
            axis_i=-1,
            epsilon_f=fp32_eps,
            stash_type_i=1,
        )

    def _sym_sdpa(
        g,
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa=None,
    ):
        if attn_mask is not None and attn_mask.type().kind() != "NoneType":
            return g.op("Attention", query, key, value, attn_mask)
        return g.op("Attention", query, key, value)

    torch.onnx.register_custom_op_symbolic("aten::rms_norm", _sym_rms_norm, 23)
    torch.onnx.register_custom_op_symbolic(
        "aten::scaled_dot_product_attention", _sym_sdpa, 23
    )
    _CUSTOM_SYMBOLICS_REGISTERED = True


class _OnnxCleanSelfAttention(nn.Module):
    """
    Riscrive BidirectionalSelfAttention eliminando Shape/Concat/Div dinamici su CPU:
    usa torch.split con dimensione statica d_model e reshape(-1, 69, ...) compatibile al 100% con CUDA Graphs.
    """

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.n_heads = int(attn.n_heads)
        self.head_dim = int(attn.head_dim)
        self.d_model = self.n_heads * self.head_dim
        self.qkv = attn.qkv
        self.proj = attn.proj
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = torch.split(self.qkv(x), self.d_model, dim=-1)
        q = q.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.proj(out.transpose(1, 2).reshape(-1, SEQ_LEN, self.d_model))


class _OnnxCleanChessFormer2DAttention(nn.Module):
    """
    Versione ONNX Shape=0 / CUDA-Graph-friendly di ChessFormer2DAttention:
      - Pre-ripiega il 2D Relative Positional Bias in un tensore costante [1, n_heads, 69, 69] FP16
      - Usa il proiettore Smolgen condiviso pre-paddato [69*69, smolgen_hidden] eliminando Pad/Shape dinamici
      - Emette l'operatore nativo ONNX Opset 23 Attention(Q, K, V, attn_mask)
    """

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.n_heads = int(attn.n_heads)
        self.head_dim = int(attn.head_dim)
        self.d_model = self.n_heads * self.head_dim
        self.use_smolgen = bool(attn.use_smolgen)
        self.smol_per_sq = int(attn.smol_per_sq)
        self.smolgen_hidden = int(attn.smolgen_hidden)

        self.qkv = attn.qkv
        self.proj = attn.proj
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm

        static_rel_bias = (
            attn.rel_pos_bias[:, attn.rel_pos_idx]
            .reshape(1, self.n_heads, SEQ_LEN, SEQ_LEN)
            .detach()
            .clone()
        )
        self.register_buffer("static_rel_bias", static_rel_bias, persistent=False)

        self.smol_compress = attn.smol_compress
        self.smol_fc1 = attn.smol_fc1
        self.smol_norm1 = attn.smol_norm1
        self.smol_fc2 = attn.smol_fc2
        self.smol_norm2 = attn.smol_norm2

    def forward(
        self,
        x: torch.Tensor,
        padded_smol_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = torch.split(self.qkv(x), self.d_model, dim=-1)
        q = q.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)

        if self.use_smolgen and padded_smol_weight is not None:
            s = self.smol_compress(x[:, :64]).reshape(-1, 64 * self.smol_per_sq)
            s = self.smol_norm1(F.silu(self.smol_fc1(s)))
            s = self.smol_norm2(
                self.smol_fc2(s).reshape(-1, self.n_heads, self.smolgen_hidden)
            ).to(v.dtype)
            attn_bias = (
                F.linear(s, padded_smol_weight).reshape(
                    -1, self.n_heads, SEQ_LEN, SEQ_LEN
                )
                + self.static_rel_bias
            )
        else:
            attn_bias = self.static_rel_bias

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, is_causal=False
        )
        return self.proj(out.transpose(1, 2).reshape(-1, SEQ_LEN, self.d_model))


class _OnnxSpatialPolicyHead(nn.Module):
    """
    Versione ONNX/CUDA-Graph-friendly di SpatialPolicyHead:
    sostituisce l'indicizzazione avanzata 2D con Gather 1D piatto e reshape(-1, ...).
    """

    def __init__(self, sp: nn.Module):
        super().__init__()
        self.scale = float(sp.scale)
        self.q_proj = sp.q_proj
        self.k_proj = sp.k_proj
        self.promo_proj = sp.promo_proj

        flat_move = (sp.move_from_sq * 64 + sp.move_to_sq).to(torch.long)
        promo_chan = (sp.move_promo_id - 1).clamp_min(0)
        flat_promo = (sp.move_to_sq * 4 + promo_chan).to(torch.long)
        promo_mask = (sp.move_promo_id > 0).to(torch.float32)

        self.register_buffer("flat_move", flat_move, persistent=False)
        self.register_buffer("flat_promo", flat_promo, persistent=False)
        self.register_buffer("promo_mask", promo_mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = x[:, :64]
        q = self.q_proj(x_sq).float()
        k = self.k_proj(x_sq).float()
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        move_logits = scores.reshape(-1, 4096)[:, self.flat_move]

        promo_sq = self.promo_proj(x_sq).float()
        promo_logits = (
            promo_sq.reshape(-1, 256)[:, self.flat_promo] * self.promo_mask[None, :]
        )
        return move_logits + promo_logits


class _OnnxLoopResAggregator(nn.Module):
    """
    Versione ONNX/CUDA-Graph-friendly di LoopResAggregator:
    sostituisce Einsum con MatMul standard mantenendo key_norm nativo RMSNormalization.
    """

    def __init__(self, agg: nn.Module):
        super().__init__()
        self.d_model = int(agg.d_model)
        self.d_loop = int(agg.d_loop)
        self.max_sources = int(agg.max_sources)
        self.key_norm = agg.key_norm
        self.content_q = agg.content_q
        self.loop_q = agg.loop_q
        self.rel_bias = agg.rel_bias

    def forward(
        self,
        sources: list[torch.Tensor],
        src_ids: list[int],
        loop_keys: torch.Tensor,
    ) -> torch.Tensor:
        s_len = len(sources)
        if s_len == 1:
            return sources[0]

        v_stack = torch.stack(sources, dim=1)  # [B, S, T, D]
        k_content = self.key_norm(v_stack).float()
        content_logits = torch.matmul(
            k_content, self.content_q.float().unsqueeze(-1)
        ).squeeze(-1) * (self.d_model**-0.5)

        lk = torch.stack([loop_keys[i] for i in src_ids], dim=0).float()
        loop_logits = torch.matmul(
            lk, self.loop_q.float().unsqueeze(-1)
        ).squeeze(-1) * (self.d_loop**-0.5)

        bias = self.rel_bias[self.max_sources - s_len :].float()
        logits = content_logits + loop_logits[None, :, None] + bias[None, :, None]
        alpha = F.softmax(logits, dim=1).to(v_stack.dtype)
        return (v_stack * alpha.unsqueeze(-1)).sum(dim=1)


class _OnnxExportEvalModule(nn.Module):
    """
    Wrapper finale per model_fp16.onnx:
      - Input : board_tokens [B, 69] int64
      - Output: policy_logits [B, 1968] float32, value_wp [B] float32 (HL-Gauss 128 bin fuso)
    """

    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__()
        self.model = model
        bin_vals = (
            torch.arange(VALUE_BINS, device=device, dtype=torch.float32) + 0.5
        ) / float(VALUE_BINS)
        self.register_buffer("bin_vals", bin_vals, persistent=False)

    def forward(self, board_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p_logits, v_logits = self.model(board_tokens)
        policy_logits = p_logits.float()
        value_wp = (
            F.softmax(v_logits.float(), dim=-1) * self.bin_vals[None, :]
        ).sum(dim=-1)
        return policy_logits, value_wp


def _prepare_onnx_export_model(
    base_model: nn.Module,
    device: torch.device,
) -> _OnnxExportEvalModule:
    model_fp16 = copy.deepcopy(base_model).to(device=device, dtype=torch.float16).eval()

    is_v2 = str(getattr(model_fp16, "arch", "")).lower() == "chessformer2d"
    if is_v2:
        if getattr(model_fp16, "smolgen_proj", None) is not None:
            smol_w = model_fp16.smolgen_proj.weight.detach()
            h_dim = smol_w.shape[1]
            padded_2d = torch.zeros(
                (SEQ_LEN, SEQ_LEN, h_dim),
                dtype=smol_w.dtype,
                device=smol_w.device,
            )
            padded_2d[:64, :64, :] = smol_w.reshape(64, 64, h_dim)
            padded_proj = nn.Linear(h_dim, SEQ_LEN * SEQ_LEN, bias=False).to(
                device=smol_w.device,
                dtype=smol_w.dtype,
            )
            padded_proj.weight = nn.Parameter(
                padded_2d.reshape(SEQ_LEN * SEQ_LEN, h_dim),
                requires_grad=False,
            )
            model_fp16.smolgen_proj = padded_proj

        for blk in model_fp16.blocks:
            blk.attn = _OnnxCleanChessFormer2DAttention(blk.attn)
    else:
        for blk in model_fp16.blocks:
            blk.attn = _OnnxCleanSelfAttention(blk.attn)

    if getattr(model_fp16, "spatial_policy", None) is not None:
        model_fp16.spatial_policy = _OnnxSpatialPolicyHead(model_fp16.spatial_policy)

    if getattr(model_fp16, "core_res", None) is not None:
        model_fp16.core_res = nn.ModuleList(
            [_OnnxLoopResAggregator(agg) for agg in model_fp16.core_res]
        )

    if getattr(model_fp16, "coda_res", None) is not None:
        model_fp16.coda_res = _OnnxLoopResAggregator(model_fp16.coda_res)

    return _OnnxExportEvalModule(model_fp16, device).eval()


def export_uci_vocab(vocab_path: Path) -> None:
    if len(ID_TO_UCI) != NUM_MOVES:
        raise RuntimeError(f"Vocabolario UCI inatteso: {len(ID_TO_UCI)} != {NUM_MOVES}")
    if vocab_path.is_file() and vocab_path.read_text(encoding="utf-8").splitlines() == list(ID_TO_UCI):
        print(f"[VOCAB] Vocabolario UCI già aggiornato ({len(ID_TO_UCI)} mosse): {vocab_path}")
        return
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text("\n".join(ID_TO_UCI) + "\n", encoding="utf-8")
    print(f"[VOCAB] Esportate {len(ID_TO_UCI)} mosse canoniche in: {vocab_path}")


def _find_native_uci_exe() -> Path | None:
    candidates = [
        BASE_DIR / "engine_native" / "minichess_uci.exe",
        BASE_DIR / "engine_native" / "build" / "Release" / "minichess_uci.exe",
        BASE_DIR / "engine_native" / "build" / "minichess_uci.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _run_onnx_via_native_exe(
    uci_exe: Path,
    onnx_path: Path,
    tokens_batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    bsz = tokens_batch.shape[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_bin = tmp / "in_tokens.bin"
        out_p_bin = tmp / "out_policy.bin"
        out_v_bin = tmp / "out_value.bin"
        np.ascontiguousarray(tokens_batch, dtype=np.int64).tofile(in_bin)

        cmd = [
            str(uci_exe),
            "--eval-raw",
            str(onnx_path),
            str(in_bin),
            str(out_p_bin),
            str(out_v_bin),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"minichess_uci.exe --eval-raw fallito (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
        out_p = np.fromfile(out_p_bin, dtype=np.float32).reshape(bsz, NUM_MOVES)
        out_v = np.fromfile(out_v_bin, dtype=np.float32).reshape(bsz)
        return out_p, out_v


def export_and_verify(
    run_name: str = "minichess_22m_r8_final",
    out_path: Path | None = None,
    vocab_path: Path | None = None,
    n_loops: int | None = None,
    opset: int = 23,
    tol: float = 1e-3,
) -> Path:
    t0 = time.perf_counter()
    _register_onnx_opset23_symbolics()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_candidate = Path(run_name)
    if run_candidate.exists():
        run_dir = run_candidate.resolve()
    else:
        run_dir = (RUNS_DIR / run_name).resolve()

    if out_path is None:
        onnx_path = run_dir / "model_fp16.onnx"
    else:
        onnx_path = Path(out_path).resolve()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    if vocab_path is None:
        vocab_path = BASE_DIR / "engine_native" / "uci_vocab.txt"
    export_uci_vocab(Path(vocab_path).resolve())

    print(f"[EXPORT] Caricamento checkpoint da: {run_dir} (device={device})")
    base_model = load_chess_model(run_dir, n_loops_override=n_loops)

    pt_fp16_raw = (
        copy.deepcopy(base_model).to(device=device, dtype=torch.float16).eval()
    )
    pt_ref = _EvalGraphModule(pt_fp16_raw, device).eval()
    export_mod = _prepare_onnx_export_model(base_model, device)

    dummy_tokens = torch.zeros((4, SEQ_LEN), dtype=torch.int64, device=device)
    print(f"[EXPORT] Esportazione ONNX FP16 (opset={opset}, dynamic batch 1..64) -> {onnx_path}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        with torch.inference_mode():
            torch.onnx.export(
                export_mod,
                (dummy_tokens,),
                str(onnx_path),
                input_names=["board_tokens"],
                output_names=["policy_logits", "value_wp"],
                dynamic_axes={
                    "board_tokens": {0: "batch_size"},
                    "policy_logits": {0: "batch_size"},
                    "value_wp": {0: "batch_size"},
                },
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    inp_info = proto.graph.input[0]
    out_p_info = proto.graph.output[0]
    out_v_info = proto.graph.output[1]
    assert inp_info.name == "board_tokens" and inp_info.type.tensor_type.elem_type == onnx.TensorProto.INT64
    assert out_p_info.name == "policy_logits" and out_p_info.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert out_v_info.name == "value_wp" and out_v_info.type.tensor_type.elem_type == onnx.TensorProto.FLOAT

    op_counts = Counter(n.op_type for n in proto.graph.node)
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[ONNX OK] Modello verificato da onnx.checker ({size_mb:.2f} MB, {len(proto.graph.node)} nodi, "
        f"Shape={op_counts.get('Shape', 0)}, RMSNorm={op_counts.get('RMSNormalization', 0)}, "
        f"Attention={op_counts.get('Attention', 0)}) in {time.perf_counter() - t0:.2f}s"
    )
    if op_counts.get("Shape", 0) != 0:
        raise AssertionError(f"Trovati nodi Shape dinamici nel grafo ONNX: {op_counts.get('Shape', 0)} != 0")

    uci_exe = _find_native_uci_exe()
    fens_64 = _generate_bench_fens(64, seed=2026)
    tokens_64 = np.stack([encode_fen_fast(f)[0] for f in fens_64]).astype(np.int64)

    if uci_exe is not None:
        print(f"[VERIFY] Verifica numerica ONNX Runtime GPU via {uci_exe.name} su batch dinamici B=1, 16, 32, 64...")
        max_val_err = 0.0
        max_pol_rel_err = 0.0
        max_pol_prob_mae = 0.0
        max_pol_raw_abs = 0.0
        top1_matches = 0
        top1_total = 0

        for bsz in (1, 16, 32, 64):
            batch_np = tokens_64[:bsz]
            batch_t = torch.from_numpy(batch_np).to(device=device, dtype=torch.int64)
            with torch.inference_mode():
                pt_p_t, pt_v_t = pt_ref(batch_t)
                pt_probs = F.softmax(pt_p_t, dim=-1).detach().cpu().numpy()

            pt_p = pt_p_t.detach().cpu().numpy()
            pt_v = pt_v_t.detach().cpu().numpy()
            ox_p, ox_v = _run_onnx_via_native_exe(uci_exe, onnx_path, batch_np)
            ox_probs = F.softmax(torch.from_numpy(ox_p), dim=-1).numpy()

            v_err = float(np.max(np.abs(pt_v - ox_v)))
            p_raw_abs = float(np.max(np.abs(pt_p - ox_p)))
            # Errore relativo allo span dei logit (in FP16 su [-20,+35], 1 ULP hardware è 0.03125)
            logit_span = float(np.max(pt_p) - np.min(pt_p))
            p_rel_err = p_raw_abs / max(logit_span, 1.0)
            p_prob_mae = float(np.mean(np.abs(pt_probs - ox_probs)))

            max_val_err = max(max_val_err, v_err)
            max_pol_rel_err = max(max_pol_rel_err, p_rel_err)
            max_pol_prob_mae = max(max_pol_prob_mae, p_prob_mae)
            max_pol_raw_abs = max(max_pol_raw_abs, p_raw_abs)

            top1_matches += int(np.sum(np.argmax(pt_p, axis=-1) == np.argmax(ox_p, axis=-1)))
            top1_total += bsz
            print(
                f"  Batch B={bsz:2d} -> value_wp max_err={v_err:.6e} | "
                f"policy prob_mae={p_prob_mae:.6e} | policy rel_max_err={p_rel_err:.6e} "
                f"(raw FP16 logit diff={p_raw_abs:.4f})"
            )

        print(
            f"[VERIFY SUMMARY] value_wp max_err={max_val_err:.6e} (< {tol:.0e}) | "
            f"policy prob_mae={max_pol_prob_mae:.6e} (< {tol:.0e}) | "
            f"Top-1 agreement={top1_matches}/{top1_total} ({100.0 * top1_matches / top1_total:.1f}%)"
        )
        if max_val_err >= tol or max_pol_prob_mae >= tol:
            raise AssertionError(
                f"Errore fuori tolleranza ({tol}): value_wp={max_val_err:.6e}, policy_prob_mae={max_pol_prob_mae:.6e}"
            )
    else:
        print("[VERIFY] minichess_uci.exe non trovato: salto verifica GPU runtime (onnx.checker già superato).")

    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Esporta qualsiasi checkpoint MiniChess-22M in ONNX FP16 dinamico (1..64) + uci_vocab.txt"
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="minichess_22m_r8_final",
        help="Nome della cartella in runs/ (default: minichess_22m_r8_final)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Percorso file ONNX di output (default: runs/<run_name>/model_fp16.onnx)",
    )
    parser.add_argument(
        "--vocab_out",
        type=str,
        default=None,
        help="Percorso file uci_vocab.txt (default: engine_native/uci_vocab.txt)",
    )
    parser.add_argument(
        "--n_loops",
        type=int,
        default=None,
        help="Override opzionale di n_loops per modelli LoopRes",
    )
    parser.add_argument("--opset", type=int, default=23)
    args = parser.parse_args()

    export_and_verify(
        run_name=args.run_name,
        out_path=Path(args.out) if args.out else None,
        vocab_path=Path(args.vocab_out) if args.vocab_out else None,
        n_loops=args.n_loops,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
