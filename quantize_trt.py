import argparse
import copy
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import tensorrt as trt
import torch
import modelopt.torch.quantization as mtq

from minichess import BASE_DIR, NUM_MOVES, RECORD_DTYPE, RUNS_DIR, SEQ_LEN
from trt_backend import _EvalGraphModule, load_chess_model


TRUNK_MATMUL_RE = re.compile(
    r"^/model/blocks\.(\d+)/(attn/(qkv|proj)|mlp/(fc1|fc2))/MatMul$"
)

DTYPE_MAP = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT64: torch.int64,
    trt.DataType.BOOL: torch.bool,
}
if hasattr(trt.DataType, "BF16"):
    DTYPE_MAP[trt.DataType.BF16] = torch.bfloat16


def load_stratified_positions(
    val_bin_path: Path, n_calib: int = 2048, n_eval: int = 1000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Estrae posizioni reali stratificate per fase di gioco (apertura/mediogioco/finale) da val.bin."""
    mm = np.memmap(val_bin_path, dtype=RECORD_DTYPE, mode="r")
    tokens_all = np.asarray(mm["tokens"], dtype=np.uint8)
    n_total = len(tokens_all)
    piece_counts = np.sum(tokens_all[:, :64] > 0, axis=1)

    buckets = [
        np.where(piece_counts >= 26)[0],                          # Apertura
        np.where((piece_counts >= 14) & (piece_counts < 26))[0],  # Mediogioco
        np.where(piece_counts < 14)[0],                           # Finale
    ]
    rng = np.random.default_rng(seed)

    def sample_from_buckets(avail_buckets: list[np.ndarray], total_n: int):
        per_b = [total_n // 3] * 3
        for i in range(total_n % 3):
            per_b[i] += 1
        chosen = []
        rem_buckets = []
        for idx_arr, want in zip(avail_buckets, per_b):
            perm = rng.permutation(idx_arr)
            take = min(want, len(perm))
            chosen.append(perm[:take])
            rem_buckets.append(perm[take:])
        chosen_idx = np.concatenate(chosen)
        if len(chosen_idx) < total_n:
            pool = np.concatenate(rem_buckets)
            extra = rng.choice(pool, size=total_n - len(chosen_idx), replace=False)
            chosen_idx = np.concatenate([chosen_idx, extra])
            extra_set = set(extra.tolist())
            rem_buckets = [
                np.array([x for x in rb if x not in extra_set], dtype=np.int64)
                for rb in rem_buckets
            ]
        rng.shuffle(chosen_idx)
        return chosen_idx, rem_buckets

    calib_idx, rem_buckets = sample_from_buckets(buckets, n_calib)
    eval_idx, _ = sample_from_buckets(rem_buckets, n_eval)

    calib_tokens = tokens_all[calib_idx].astype(np.int64)
    eval_tokens = tokens_all[eval_idx].astype(np.int64)
    print(
        f"[DATA] Stratified val.bin ({n_total:,} pos): calib={len(calib_tokens)} "
        f"(open/mid/end ~ {np.sum(piece_counts[calib_idx]>=26)}/{np.sum((piece_counts[calib_idx]>=14)&(piece_counts[calib_idx]<26))}/{np.sum(piece_counts[calib_idx]<14)}), "
        f"held-out={len(eval_tokens)}"
    )
    return calib_tokens, eval_tokens


def calibrate_with_modelopt(
    run_dir: Path, calib_tokens: np.ndarray, fmt: str, batch_size: int = 64
) -> dict[str, tuple[float, np.ndarray]]:
    """
    Usa NVIDIA ModelOpt (modelopt.torch.quantization) per calibrare gli amax di attivazioni
    e pesi SOLO sui 48 layer lineari del trunk Transformer (qkv, proj, fc1, fc2).
    """
    base_cfg = copy.deepcopy(
        mtq.INT8_DEFAULT_CFG if fmt == "int8" else mtq.FP8_DEFAULT_CFG
    )
    # Estrae i cfg di default per input/weight dal formato list-of-dicts di ModelOpt 0.48
    act_cfg = {"num_bits": 8 if fmt == "int8" else (4, 3), "axis": None}
    w_cfg = {"num_bits": 8, "axis": 0} if fmt == "int8" else {"num_bits": (4, 3), "axis": None}
    if isinstance(base_cfg.get("quant_cfg"), list):
        for entry in base_cfg["quant_cfg"]:
            if entry.get("quantizer_name") == "*input_quantizer" and "cfg" in entry:
                act_cfg = copy.deepcopy(entry["cfg"])
            elif entry.get("quantizer_name") == "*weight_quantizer" and "cfg" in entry:
                w_cfg = copy.deepcopy(entry["cfg"])

    # Sensitivity protection: disabilita tutto tranne i 48 Linear del trunk
    quant_cfg = [{"quantizer_name": "*", "enable": False}]
    for pat in (
        "*blocks.*.attn.qkv",
        "*blocks.*.attn.proj",
        "*blocks.*.mlp.fc1",
        "*blocks.*.mlp.fc2",
    ):
        quant_cfg.append(
            {"quantizer_name": f"{pat}.input_quantizer", "cfg": copy.deepcopy(act_cfg), "enable": True}
        )
        quant_cfg.append(
            {"quantizer_name": f"{pat}.weight_quantizer", "cfg": copy.deepcopy(w_cfg), "enable": True}
        )
    base_cfg["quant_cfg"] = quant_cfg

    model = load_chess_model(run_dir).cuda().eval()
    eval_mod = _EvalGraphModule(model, torch.device("cuda")).cuda().eval()

    def forward_loop(m):
        m.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for start in range(0, len(calib_tokens), batch_size):
                batch = torch.from_numpy(calib_tokens[start : start + batch_size]).to(
                    device="cuda", dtype=torch.int64
                )
                m(batch)

    t0 = time.perf_counter()
    mtq.quantize(eval_mod, base_cfg, forward_loop=forward_loop)
    torch.cuda.synchronize()

    scales: dict[str, tuple[float, np.ndarray]] = {}
    for mod_name, mod in eval_mod.named_modules():
        if not hasattr(mod, "input_quantizer") or not hasattr(mod, "weight_quantizer"):
            continue
        if not (mod.input_quantizer.is_enabled and mod.weight_quantizer.is_enabled):
            continue
        # mod_name e.g. 'model.blocks.0.attn.qkv' -> '/model/blocks.0/attn/qkv/MatMul'
        onnx_node_name = "/" + mod_name.replace(".", "/") + "/MatMul"
        # Fix 'blocks/0' -> 'blocks.0'
        onnx_node_name = re.sub(r"/blocks/(\d+)/", r"/blocks.\1/", onnx_node_name)

        act_amax = float(mod.input_quantizer.amax.detach().float().cpu().max().item())
        act_amax = max(act_amax, 1e-5)
        w_amax = mod.weight_quantizer.amax.detach().float().cpu().numpy().reshape(-1)
        w_amax = np.maximum(w_amax, 1e-5)
        scales[onnx_node_name] = (act_amax, w_amax)

    print(
        f"[MODELOPT {fmt.upper()}] Calibrati {len(scales)} layer trunk su {len(calib_tokens)} posizioni "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    del eval_mod, model
    torch.cuda.empty_cache()
    return scales


def _make_zero_point_tensor(name: str, fmt: str, shape: list[int]) -> onnx.TensorProto:
    if fmt == "int8":
        arr = np.zeros(shape, dtype=np.int8)
        return numpy_helper.from_array(arr, name=name)
    # FLOAT8E4M3FN: byte 0x00 rappresenta 0.0 esattamente
    n_elems = int(np.prod(shape)) if shape else 1
    return helper.make_tensor(
        name=name,
        data_type=TensorProto.FLOAT8E4M3FN,
        dims=shape,
        vals=b"\x00" * n_elems,
        raw=True,
    )


def insert_explicit_qdq_onnx(
    src_onnx: Path,
    dst_onnx: Path,
    fmt: str,
    calib_scales: dict[str, tuple[float, np.ndarray]],
    include_proj: bool = True,
) -> int:
    """
    Inserisce nodi espliciti QuantizeLinear -> DequantizeLinear SOLO sui MatMul del trunk
    (qkv, proj, fc1, fc2), preservando in FP16/FP32 embedding, Smolgen, RMSNorm, Attention e teste.
    """
    model = onnx.load(str(src_onnx))
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}

    qmax = 127.0 if fmt == "int8" else 448.0
    new_nodes = []
    quantized_count = 0
    excluded_matmuls = 0

    for node in graph.node:
        if node.op_type in ("MatMul", "Gemm"):
            m_match = TRUNK_MATMUL_RE.match(node.name)
            is_proj = bool(m_match and node.name.endswith("/attn/proj/MatMul"))
            if m_match and (include_proj or not is_proj) and node.name in calib_scales and node.input[1] in init_map:
                act_in = node.input[0]
                w_in = node.input[1]
                act_amax, w_amax_arr = calib_scales[node.name]
                safe_prefix = node.name.strip("/").replace("/", "_").replace(".", "_")

                # Su attn/proj: inserisce barriera Cast(FP16->FP32) prima di QuantizeLinear per impedire
                # a Myelin (TRT 11.5) di propagare Q all'indietro dentro il nodo Attention opset-23.
                if is_proj:
                    act_fp32_out = f"{safe_prefix}_act_fp32"
                    new_nodes.append(
                        helper.make_node(
                            "Cast",
                            inputs=[act_in],
                            outputs=[act_fp32_out],
                            name=f"{safe_prefix}_act_CastFP32",
                            to=TensorProto.FLOAT,
                        )
                    )
                    q_act_in = act_fp32_out
                    q_scale_dtype = np.float32
                else:
                    q_act_in = act_in
                    q_scale_dtype = np.float16

                # 1) Activation Q -> DQ (per-tensor symmetric)
                act_scale_name = f"{safe_prefix}_act_scale"
                act_zp_name = f"{safe_prefix}_act_zp"
                act_q_out = f"{safe_prefix}_act_q"
                act_dq_out = f"{safe_prefix}_act_dq"

                act_scale_q = np.array(max(act_amax / qmax, 1e-5), dtype=q_scale_dtype)
                graph.initializer.append(numpy_helper.from_array(act_scale_q, name=act_scale_name))
                graph.initializer.append(_make_zero_point_tensor(act_zp_name, fmt, []))

                new_nodes.append(
                    helper.make_node(
                        "QuantizeLinear",
                        inputs=[q_act_in, act_scale_name, act_zp_name],
                        outputs=[act_q_out],
                        name=f"{safe_prefix}_act_QuantizeLinear",
                    )
                )
                if is_proj:
                    act_dq_scale_name = f"{safe_prefix}_act_dq_scale"
                    act_scale_dq = np.array(max(act_amax / qmax, 1e-5), dtype=np.float16)
                    graph.initializer.append(numpy_helper.from_array(act_scale_dq, name=act_dq_scale_name))
                else:
                    act_dq_scale_name = act_scale_name

                new_nodes.append(
                    helper.make_node(
                        "DequantizeLinear",
                        inputs=[act_q_out, act_dq_scale_name, act_zp_name],
                        outputs=[act_dq_out],
                        name=f"{safe_prefix}_act_DequantizeLinear",
                    )
                )

                # 2) Weight Q -> DQ (INT8: per-channel axis=1 su [K, N]; FP8: per-tensor)
                w_np = numpy_helper.to_array(init_map[w_in]).astype(np.float32)
                w_scale_name = f"{safe_prefix}_w_scale"
                w_zp_name = f"{safe_prefix}_w_zp"
                w_q_out = f"{safe_prefix}_w_q"
                w_dq_out = f"{safe_prefix}_w_dq"

                if fmt == "int8" and w_np.ndim == 2:
                    n_out = w_np.shape[1]
                    w_ch_amax = (
                        w_amax_arr
                        if len(w_amax_arr) == n_out
                        else np.maximum(np.max(np.abs(w_np), axis=0), 1e-5)
                    )
                    w_scale = np.maximum(w_ch_amax / qmax, 1e-5).astype(np.float16)
                    graph.initializer.append(numpy_helper.from_array(w_scale, name=w_scale_name))
                    graph.initializer.append(_make_zero_point_tensor(w_zp_name, fmt, [n_out]))
                    q_attrs = {"axis": 1}
                else:
                    w_amax_scalar = max(float(np.max(w_amax_arr)), float(np.max(np.abs(w_np))), 1e-5)
                    w_scale = np.array(max(w_amax_scalar / qmax, 1e-5), dtype=np.float16)
                    graph.initializer.append(numpy_helper.from_array(w_scale, name=w_scale_name))
                    graph.initializer.append(_make_zero_point_tensor(w_zp_name, fmt, []))
                    q_attrs = {}

                new_nodes.append(
                    helper.make_node(
                        "QuantizeLinear",
                        inputs=[w_in, w_scale_name, w_zp_name],
                        outputs=[w_q_out],
                        name=f"{safe_prefix}_w_QuantizeLinear",
                        **q_attrs,
                    )
                )
                new_nodes.append(
                    helper.make_node(
                        "DequantizeLinear",
                        inputs=[w_q_out, w_scale_name, w_zp_name],
                        outputs=[w_dq_out],
                        name=f"{safe_prefix}_w_DequantizeLinear",
                        **q_attrs,
                    )
                )

                # Collega il MatMul agli output dei DQ
                node.input[0] = act_dq_out
                node.input[1] = w_dq_out
                quantized_count += 1
            else:
                excluded_matmuls += 1
        new_nodes.append(node)

    del graph.node[:]
    graph.node.extend(new_nodes)
    onnx.save(model, str(dst_onnx))
    print(
        f"[QDQ {fmt.upper()}] Salvato {dst_onnx.name} | MatMul quantizzati={quantized_count}, "
        f"MatMul esclusi (Smolgen/Heads)={excluded_matmuls}"
    )
    return quantized_count


def build_trt11_plan(onnx_path: Path, plan_path: Path) -> float:
    """Compila ONNX -> TensorRT 11.5 Strongly Typed (.plan) senza flag deprecati."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TRT 11.x: unconditionally strongly typed; ZERO EXPLICIT_BATCH, ZERO BuilderFlag.FP16/INT8/FP8
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {onnx_path.name}: " + " | ".join(errs[:5]))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    profile = builder.create_optimization_profile()
    profile.set_shape("board_tokens", (1, SEQ_LEN), (32, SEQ_LEN), (64, SEQ_LEN))
    config.add_optimization_profile(profile)

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TRT 11.5 build_serialized_network failed for {onnx_path.name}")
    data = bytes(serialized)
    plan_path.write_bytes(data)
    dt = time.perf_counter() - t0
    print(f"[TRT 11.5] Built {plan_path.name} ({len(data)/1e6:.2f} MB) in {dt:.1f}s")
    return dt


def eval_onnx_runtime_132_reference(
    onnx_path: Path, eval_tokens: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Valuta le posizioni held-out usando ONNX Runtime 1.32.0 GPU via minichess_uci.exe --eval-raw."""
    uci_exe = BASE_DIR / "engine_native" / "minichess_uci.exe"
    if not uci_exe.is_file():
        raise FileNotFoundError(f"minichess_uci.exe non trovato: {uci_exe}")

    n = len(eval_tokens)
    out_p_list = []
    out_v_list = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_bin = td_path / "in.bin"
        out_p_bin = td_path / "out_p.bin"
        out_v_bin = td_path / "out_v.bin"
        # Esegue in chunk da 64 per restare nei bucket CudaPinned di minichess_uci.exe
        in_bin.write_bytes(np.ascontiguousarray(eval_tokens, dtype=np.int64).tobytes())
        proc = subprocess.run(
            [str(uci_exe), "--eval-raw", str(onnx_path), str(in_bin), str(out_p_bin), str(out_v_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"minichess_uci.exe --eval-raw fallito: {proc.stderr}\n{proc.stdout}")
        pol = np.frombuffer(out_p_bin.read_bytes(), dtype=np.float32).reshape(n, NUM_MOVES).copy()
        val = np.frombuffer(out_v_bin.read_bytes(), dtype=np.float32).reshape(n).copy()
    return pol, val


def eval_and_bench_plan(
    plan_path: Path, eval_tokens: np.ndarray, bench_bs: int = 32, bench_iters: int = 500
) -> dict:
    """Valuta un .plan su eval_tokens e misura NPS teorici a B=32 con CUDA Graph."""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan_path.read_bytes())
    ctx = engine.create_execution_context()

    inp_name = "board_tokens"
    in_dt = DTYPE_MAP[engine.get_tensor_dtype(inp_name)]

    # 1) Benchmark B=32 con CUDA Graph
    x_bench = torch.zeros((bench_bs, SEQ_LEN), dtype=in_dt, device="cuda")
    ctx.set_input_shape(inp_name, (bench_bs, SEQ_LEN))
    ctx.set_tensor_address(inp_name, x_bench.data_ptr())
    out_bufs = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if name == inp_name:
            continue
        shape = tuple(ctx.get_tensor_shape(name))
        dt = DTYPE_MAP[engine.get_tensor_dtype(name)]
        t = torch.empty(shape, dtype=dt, device="cuda")
        ctx.set_tensor_address(name, t.data_ptr())
        out_bufs[name] = t

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(50):
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    stream.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_iters):
        g.replay()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    nps = (bench_iters / dt) * bench_bs
    ms_batch = (dt / bench_iters) * 1000.0

    # 2) Inferenza sulle 1.000 posizioni held-out in batch da 32
    n = len(eval_tokens)
    pol_all = np.empty((n, NUM_MOVES), dtype=np.float32)
    val_all = np.empty((n,), dtype=np.float32)
    with torch.cuda.stream(stream):
        for start in range(0, n, bench_bs):
            end = min(start + bench_bs, n)
            cur_bs = end - start
            chunk = np.zeros((bench_bs, SEQ_LEN), dtype=np.int64)
            chunk[:cur_bs] = eval_tokens[start:end]
            x_bench.copy_(torch.from_numpy(chunk).to(dtype=in_dt))
            g.replay()
            stream.synchronize()
            pol_all[start:end] = out_bufs["policy_logits"][:cur_bs].float().cpu().numpy()
            val_all[start:end] = out_bufs["value_wp"][:cur_bs].float().cpu().numpy()

    return {
        "plan_path": plan_path,
        "size_mb": plan_path.stat().st_size / 1e6,
        "nps": nps,
        "ms_batch": ms_batch,
        "policy_logits": pol_all,
        "value_wp": val_all,
    }


def softmax_np(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(np.clip(logits - m, -80.0, 0.0))
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_parity(cand: dict, ref_pol: np.ndarray, ref_val: np.ndarray) -> dict:
    top1_cand = np.argmax(cand["policy_logits"], axis=-1)
    top1_ref = np.argmax(ref_pol, axis=-1)
    top1_agree = float(np.mean(top1_cand == top1_ref)) * 100.0
    prob_mae = float(np.mean(np.abs(softmax_np(cand["policy_logits"]) - softmax_np(ref_pol))))
    val_mae = float(np.mean(np.abs(cand["value_wp"] - ref_val)))
    return {
        "top1_pct": top1_agree,
        "prob_mae": prob_mae,
        "val_mae": val_mae,
        "nps": cand["nps"],
        "ms_batch": cand["ms_batch"],
        "size_mb": cand["size_mb"],
    }


def main():
    ap = argparse.ArgumentParser(description="Quantizzazione selettiva INT8/FP8 con ModelOpt + TensorRT 11.5")
    ap.add_argument("--run_name", default="minichess_v2_2d_r1")
    ap.add_argument("--n_calib", type=int, default=2048)
    ap.add_argument("--n_eval", type=int, default=1000)
    args = ap.parse_args()

    run_dir = RUNS_DIR / args.run_name
    trt_onnx = run_dir / "model_fp16_trt.onnx"
    src_onnx = trt_onnx if trt_onnx.is_file() else (run_dir / "model_fp16.onnx")
    fp16_plan = run_dir / "model_fp16.plan"

    print(f"[QUANT] Sorgente ONNX: {src_onnx} | TRT={trt.__version__} | Torch={torch.__version__}")
    calib_tokens, eval_tokens = load_stratified_positions(
        BASE_DIR / "data_chess" / "val.bin", n_calib=args.n_calib, n_eval=args.n_eval
    )

    if not fp16_plan.is_file():
        build_trt11_plan(src_onnx, fp16_plan)

    # Costruisci INT8 e FP8 (senza bloccare se uno fallisce)
    built_plans: dict[str, Path] = {"FP16": fp16_plan}
    errors: dict[str, str] = {}

    for fmt in ("int8", "fp8"):
        tag = fmt.upper()
        qdq_onnx = run_dir / f"model_{fmt}_qdq.onnx"
        plan_path = run_dir / f"model_{fmt}.plan"
        try:
            scales = calibrate_with_modelopt(run_dir, calib_tokens, fmt=fmt)
            try:
                insert_explicit_qdq_onnx(src_onnx, qdq_onnx, fmt=fmt, calib_scales=scales, include_proj=True)
                build_trt11_plan(qdq_onnx, plan_path)
            except Exception as e_proj:
                print(
                    f"[WARN {tag}] Build con attn/proj fallita ({e_proj}); "
                    f"riprovo senza attn/proj (36 MatMul: qkv+fc1+fc2 = 90% FLOPs trunk)..."
                )
                insert_explicit_qdq_onnx(src_onnx, qdq_onnx, fmt=fmt, calib_scales=scales, include_proj=False)
                build_trt11_plan(qdq_onnx, plan_path)
            built_plans[tag] = plan_path
        except Exception as e:
            errors[tag] = str(e)
            print(f"[ERROR {tag}] Fallito: {e}")

    print(f"[REF] Valutazione riferimento ONNX Runtime 1.32 FP16 su {len(eval_tokens)} posizioni...")
    ref_pol, ref_val = eval_onnx_runtime_132_reference(src_onnx, eval_tokens)

    results: dict[str, dict] = {}
    for tag, ppath in built_plans.items():
        print(f"[EVAL] Benchmark + parita {tag} ({ppath.name})...")
        ev = eval_and_bench_plan(ppath, eval_tokens)
        results[tag] = compute_parity(ev, ref_pol, ref_val)

    fp16_nps = results["FP16"]["nps"]
    print("\n" + "=" * 96)
    print(f"{'Engine':<10} | {'Size MB':>8} | {'Top-1 %':>8} | {'Pol Prob MAE':>12} | {'Val WP MAE':>10} | {'NPS (B=32)':>10} | {'ms/batch':>8} | {'Gate':<10}")
    print("-" * 96)

    passing_8bit = []
    for tag in ("FP16", "INT8", "FP8"):
        if tag not in results:
            print(f"{tag:<10} | {'FAILED':>8} | {'-':>8} | {'-':>12} | {'-':>10} | {'-':>10} | {'-':>8} | FAIL")
            continue
        r = results[tag]
        if tag == "FP16":
            gate = "BASELINE"
        else:
            ok = (r["top1_pct"] >= 99.0) and (r["val_mae"] < 0.004) and (r["nps"] > fp16_nps)
            gate = "PASS" if ok else "REJECT"
            if ok:
                passing_8bit.append((r["nps"], tag, built_plans[tag]))
        print(
            f"{tag:<10} | {r['size_mb']:8.2f} | {r['top1_pct']:7.2f}% | {r['prob_mae']:12.6f} | "
            f"{r['val_mae']:10.6f} | {r['nps']:10,.0f} | {r['ms_batch']:8.2f} | {gate:<10}"
        )
    print("=" * 96)

    if passing_8bit:
        passing_8bit.sort(reverse=True)
        _, win_tag, win_plan = passing_8bit[0]
        print(f"[PROMOTION] Vincitore 8-bit promosso: {win_plan.name} ({win_tag})")
    else:
        win_tag, win_plan = "FP16", fp16_plan
        print(f"[PROMOTION] Nessun engine 8-bit supera tutti i gate -> Vincitore: {win_plan.name}")

    # Rimuovi i .plan 8-bit scartati
    for tag in ("INT8", "FP8"):
        p = run_dir / f"model_{tag.lower()}.plan"
        if p.is_file() and p != win_plan:
            p.unlink()
            print(f"[CLEANUP] Rimosso {p.name} scartato.")


if __name__ == "__main__":
    main()
