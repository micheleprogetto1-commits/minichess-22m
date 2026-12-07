import os
import math
import json
import time
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_chess"
RUNS_DIR = BASE_DIR / "runs"

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(BASE_DIR / ".inductor_cache"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import save_file, load_file

from minichess import (
    SEQ_LEN,
    NUM_MOVES,
    VALUE_BINS,
    ID_TO_UCI,
    RECORD_DTYPE,
    MiniChessTransformer,
    build_hl_gauss_table,
    save_chart,
)

PROMO_CHAR_TO_ID = {"q": 1, "r": 2, "b": 3, "n": 4}


# =============================================================================
# 1. SPATIAL POLICY HEAD 64x64 (Stile Lc0 Chessformer, Zero-Init Identity-Safe)
# =============================================================================
def build_spatial_move_buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Precalcola da ID_TO_UCI i buffer costanti in coordinate canoniche (r*8 + f)
    identiche a encode_fen_fast:
      - move_from_sq [1968] : 0..63
      - move_to_sq   [1968] : 0..63
      - move_promo_id[1968] : 0=nessuna, 1=q, 2=r, 3=b, 4=n
    """
    move_from_sq = torch.empty(NUM_MOVES, dtype=torch.long)
    move_to_sq = torch.empty(NUM_MOVES, dtype=torch.long)
    move_promo_id = torch.zeros(NUM_MOVES, dtype=torch.long)

    for idx, uci in enumerate(ID_TO_UCI):
        f1 = ord(uci[0]) - 97
        r1 = int(uci[1]) - 1
        f2 = ord(uci[2]) - 97
        r2 = int(uci[3]) - 1
        move_from_sq[idx] = r1 * 8 + f1
        move_to_sq[idx] = r2 * 8 + f2
        if len(uci) == 5:
            move_promo_id[idx] = PROMO_CHAR_TO_ID[uci[4]]

    return move_from_sq, move_to_sq, move_promo_id


class SpatialPolicyHead(nn.Module):
    """
    Testa spaziale residuale 64x64 casa-partenza -> casa-arrivo sui primi 64 token.
    Zero-init su k_proj.weight e promo_proj.weight: allo step 0 spatial_logits == 0.0 esatto.
    """

    def __init__(self, d_model: int = 384, d_head: int = 128):
        super().__init__()
        self.d_model = int(d_model)
        self.d_head = int(d_head)
        self.scale = 1.0 / math.sqrt(float(self.d_head))

        move_from_sq, move_to_sq, move_promo_id = build_spatial_move_buffers()
        self.register_buffer("move_from_sq", move_from_sq, persistent=False)
        self.register_buffer("move_to_sq", move_to_sq, persistent=False)
        self.register_buffer("move_promo_id", move_promo_id, persistent=False)

        self.q_proj = nn.Linear(self.d_model, self.d_head, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_head, bias=False)
        # 4 canali promozione (1=q, 2=r, 3=b, 4=n) applicati solo dove move_promo_id > 0
        self.promo_proj = nn.Linear(self.d_model, 4, bias=False)

        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.zeros_(self.k_proj.weight)
        nn.init.zeros_(self.promo_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = x[:, :64]  # [B, 64, d_model]
        q = self.q_proj(x_sq).float()
        k = self.k_proj(x_sq).float()

        # Matrice di attenzione spaziale casa-partenza (i) -> casa-arrivo (j): [B, 64, 64]
        scores = torch.einsum("bid,bjd->bij", q, k) * self.scale
        move_logits = scores[:, self.move_from_sq, self.move_to_sq]  # [B, 1968]

        # Termine promozioni equivalente a promo_proj(x[:, move_to_sq]) filtrato per move_promo_id > 0
        promo_sq = self.promo_proj(x_sq).float()  # [B, 64, 4]
        promo_chan = (self.move_promo_id - 1).clamp_min(0)
        promo_mask = (self.move_promo_id > 0).to(dtype=promo_sq.dtype)
        promo_logits = promo_sq[:, self.move_to_sq, promo_chan] * promo_mask[None, :]

        return move_logits + promo_logits


# =============================================================================
# 2. AGGREGATORE LOOPRES (arXiv:2611.31094) + MINICHESS LOOPRES (12L -> 18L)
# =============================================================================
class LoopResAggregator(nn.Module):
    """
    Aggregatore LoopRes con Residual Window W = 1 (max 5 sorgenti recenti per B = 2):
      - Content keys normalizzate con RMSNorm(v_s) + content_q inizializzato a ZERO
      - Trainable loop-aware keys + loop_q inizializzato a ZERO
      - Bias iniziale sull'ultima sorgente per routing identity-safe allo step 0
    """

    def __init__(
        self,
        d_model: int = 384,
        d_loop: int = 64,
        max_sources: int = 5,
        init_last_bias: float = 7.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_loop = int(d_loop)
        self.max_sources = int(max_sources)

        self.key_norm = nn.RMSNorm(self.d_model)
        self.content_q = nn.Parameter(torch.zeros(self.d_model))
        self.loop_q = nn.Parameter(torch.zeros(self.d_loop))

        init_bias = torch.zeros(self.max_sources, dtype=torch.float32)
        init_bias[-1] = float(init_last_bias)
        self.rel_bias = nn.Parameter(init_bias)

    def forward(
        self,
        sources: list[torch.Tensor],
        src_ids: list[int],
        loop_keys: torch.Tensor,
    ) -> torch.Tensor:
        s_len = len(sources)
        if s_len == 1:
            return sources[0]

        V = torch.stack(sources, dim=1)  # [B, S, T, D]
        k_content = self.key_norm(V).float()
        content_logits = torch.einsum("d,bstd->bst", self.content_q.float(), k_content) * (self.d_model ** -0.5)

        lk = torch.stack([loop_keys[i] for i in src_ids], dim=0).float()  # [S, d_loop]
        loop_logits = torch.matmul(lk, self.loop_q.float()) * (self.d_loop ** -0.5)  # [S]

        bias = self.rel_bias[self.max_sources - s_len :].float()  # [S]
        logits = content_logits + loop_logits[None, :, None] + bias[None, :, None]
        alpha = F.softmax(logits, dim=1).to(V.dtype)
        return (V * alpha.unsqueeze(-1)).sum(dim=1)


class MiniChessLoopRes(MiniChessTransformer):
    """
    Retrofitting LoopRes + SpatialPolicyHead 100% compatibile con i pesi di MiniChessTransformer (r4):
      - Prelude = blocks[0..2] (3L, eseguito 1 volta)
      - Core    = B=2 blocchi (blocks[3..5] e blocks[6..8]) iterati per n_loops=2 (12L effettivi)
      - Coda    = blocks[9..11] (3L, eseguito 1 volta)
      -> Profondità effettiva = 18L nella stessa VRAM dei pesi 12L.
    """

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 12,
        n_heads: int = 6,
        d_ff: int = 1536,
        n_loops: int = 2,
        residual_window: int = 1,
        spatial_policy: bool = True,
        d_head_spatial: int = 128,
        d_loop: int = 64,
        init_last_bias: float = 7.0,
        grad_ckpt: bool = False,
        arch: str = "loopres",
        **_extra,
    ):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff)
        if n_layers != 12:
            raise ValueError(
                f"MiniChessLoopRes richiede n_layers=12 (Prelude 0..2, Core 3..5 + 6..8, Coda 9..11), ricevuto {n_layers}"
            )

        self.arch = arch
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.n_loops = max(1, int(n_loops))
        self.residual_window = max(1, int(residual_window))
        self.use_spatial_policy = bool(spatial_policy)
        self.d_head_spatial = int(d_head_spatial)
        self.d_loop = int(d_loop)
        self.grad_ckpt = bool(grad_ckpt)

        # B = 2 blocchi nel Core, Residual Window W = 1 -> max 1 + (W + 1) * B = 5 sorgenti recenti
        self.num_core_blocks = 2
        self.max_sources = 1 + (self.residual_window + 1) * self.num_core_blocks
        self.max_loops_supported = max(8, self.n_loops)
        self.max_src_ids = 1 + self.max_loops_supported * self.num_core_blocks

        # Trainable loop-aware keys per distinguere Prelude e ogni iterata (loop, core_block)
        self.loop_keys = nn.Parameter(
            torch.randn(self.max_src_ids, self.d_loop) * (self.d_loop ** -0.5)
        )
        self.core_res = nn.ModuleList(
            [
                LoopResAggregator(
                    d_model=d_model,
                    d_loop=self.d_loop,
                    max_sources=self.max_sources,
                    init_last_bias=init_last_bias,
                )
                for _ in range(self.num_core_blocks)
            ]
        )
        self.coda_res = LoopResAggregator(
            d_model=d_model,
            d_loop=self.d_loop,
            max_sources=self.max_sources,
            init_last_bias=init_last_bias,
        )

        if self.use_spatial_policy:
            self.spatial_policy = SpatialPolicyHead(d_model=d_model, d_head=self.d_head_spatial)
        else:
            self.spatial_policy = None

    def _run_block_slice(self, x: torch.Tensor, start: int, end: int) -> torch.Tensor:
        if self.grad_ckpt and self.training:
            for idx in range(start, end):
                x = checkpoint(self.blocks[idx], x, use_reentrant=False)
        else:
            for idx in range(start, end):
                x = self.blocks[idx](x)
        return x

    def forward(self, idx: torch.Tensor, n_loops: int | None = None):
        loops = self.n_loops if n_loops is None else max(1, int(n_loops))
        x = self.tok_emb(idx) + self.pos_emb

        # 1) Prelude: blocks[0..2]
        x = self._run_block_slice(x, 0, 3)
        pre_src = (x, 0)

        # 2) Core: B = 2 blocchi (blocks[3..5] e blocks[6..8]) iterati per loops step
        loop_history: list[list[tuple[torch.Tensor, int]]] = []
        for l_idx in range(loops):
            start_l = max(0, l_idx - self.residual_window)
            evict_l = start_l - 1
            if evict_l >= 0:
                loop_history[evict_l] = []

            curr_loop_srcs: list[tuple[torch.Tensor, int]] = []
            for b_idx in range(self.num_core_blocks):
                active = [pre_src]
                for past_l in range(start_l, l_idx):
                    active.extend(loop_history[past_l])
                active.extend(curr_loop_srcs)
                if len(active) > self.max_sources:
                    active = active[-self.max_sources :]

                srcs = [t for t, _ in active]
                sids = [sid for _, sid in active]
                x_in = self.core_res[b_idx](srcs, sids, self.loop_keys)

                blk_start = 3 + b_idx * 3  # b_idx=0 -> 3..5, b_idx=1 -> 6..8
                x_out = self._run_block_slice(x_in, blk_start, blk_start + 3)
                src_id = min(1 + l_idx * self.num_core_blocks + b_idx, self.max_src_ids - 1)
                curr_loop_srcs.append((x_out, src_id))

            loop_history.append(curr_loop_srcs)

        # 3) Coda: blocks[9..11] sulla finestra finale W = 1 (max 5 sorgenti)
        start_coda_l = max(0, loops - 1 - self.residual_window)
        coda_active = [pre_src]
        for past_l in range(start_coda_l, loops):
            coda_active.extend(loop_history[past_l])
        if len(coda_active) > self.max_sources:
            coda_active = coda_active[-self.max_sources :]

        x = self.coda_res(
            [t for t, _ in coda_active],
            [sid for _, sid in coda_active],
            self.loop_keys,
        )
        x = self._run_block_slice(x, 9, 12)

        # 4) Output heads: Pooling + Residual Spatial Policy Head + Value Head
        x = self.norm_f(x)
        weights = F.softmax(self.pool_w(x).float(), dim=1).to(x.dtype)
        h_pol = (x * weights[:, :, 0:1]).sum(dim=1)
        h_val = (x * weights[:, :, 1:2]).sum(dim=1)

        policy_logits = self.policy_head(h_pol).float()
        if self.spatial_policy is not None:
            spatial_logits = self.spatial_policy(x[:, :64]).float()
            policy_logits = policy_logits + spatial_logits
        value_logits = self.value_head(h_val).float()
        return policy_logits, value_logits


# =============================================================================
# 3. STREAM SHUFFLED A BLOCCHI DA 4096 RECORD (ANTI-MEMORIZZAZIONE ORDINE FILE)
# =============================================================================
class ShuffledBlockStream:
    """
    Legge train.bin estraendo a ogni epoca una nuova permutazione casuale di blocchi
    da 4096 record e rimescolando i record in finestre RAM multi-blocco.
    """

    def __init__(
        self,
        mm: np.memmap,
        block_size: int = 4096,
        window_blocks: int = 16,
        seed: int = 2026,
    ):
        self.mm = mm
        self.n = len(mm)
        self.block_size = max(1, int(block_size))
        self.window_blocks = max(1, int(window_blocks))
        self.rng = np.random.default_rng(seed)
        self.n_blocks = (self.n + self.block_size - 1) // self.block_size
        self.epoch = 0
        self._block_perm = np.empty(0, dtype=np.int64)
        self._block_cursor = 0
        self._buf = np.empty(0, dtype=mm.dtype)
        self._buf_pos = 0
        self._start_new_epoch()

    def _start_new_epoch(self) -> None:
        self.epoch += 1
        self._block_perm = self.rng.permutation(self.n_blocks)
        self._block_cursor = 0

    def _refill_buffer(self) -> None:
        if self._block_cursor >= self.n_blocks:
            self._start_new_epoch()
        end_blk = min(self._block_cursor + self.window_blocks, self.n_blocks)
        blk_ids = self._block_perm[self._block_cursor : end_blk]
        self._block_cursor = end_blk

        chunks = []
        for bid in blk_ids:
            s = int(bid) * self.block_size
            e = min(s + self.block_size, self.n)
            chunks.append(np.array(self.mm[s:e], copy=True))
        self._buf = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        self.rng.shuffle(self._buf)
        self._buf_pos = 0

    def next_batch(self, batch_size: int) -> np.ndarray:
        if self._buf_pos + batch_size <= len(self._buf):
            out = self._buf[self._buf_pos : self._buf_pos + batch_size]
            self._buf_pos += batch_size
            return out

        parts = []
        rem = batch_size
        while rem > 0:
            avail = len(self._buf) - self._buf_pos
            if avail == 0:
                self._refill_buffer()
                avail = len(self._buf)
            take = min(rem, avail)
            parts.append(self._buf[self._buf_pos : self._buf_pos + take])
            self._buf_pos += take
            rem -= take
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


# =============================================================================
# 4. VALUTAZIONE, CHECK VRAM E TRAINING MUON + ADAMW FUSED
# =============================================================================
def build_optimizers(model: MiniChessLoopRes, muon_lr: float, adam_lr: float):
    """
    Muon sui pesi 2D del backbone (blocks.*) + AdamW fused su teste,
    embedding e nuovi moduli LoopRes / SpatialPolicyHead.
    """
    muon_params, adam_decay, adam_nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and name.startswith("blocks."):
            muon_params.append(p)
        elif p.ndim >= 2 and not (name.startswith("core_res.") or name.startswith("coda_res.") or name == "loop_keys"):
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    optimizers = []
    use_fused = torch.cuda.is_available()
    if hasattr(torch.optim, "Muon") and muon_params:
        try:
            optimizers.append(
                torch.optim.Muon(
                    muon_params,
                    lr=muon_lr,
                    momentum=0.95,
                    weight_decay=0.01,
                    adjust_lr_fn="match_rms_adamw",
                )
            )
        except Exception:
            optimizers.append(
                torch.optim.Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=0.01)
            )
        print(f"[OPT] torch.optim.Muon ({len(muon_params)} matrici backbone, lr={muon_lr}) + AdamW fused (lr={adam_lr})")
    else:
        adam_decay.extend(muon_params)
        print(f"[OPT] Fallback AdamW (lr={adam_lr})")

    optimizers.append(
        torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": 0.01},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=adam_lr,
            betas=(0.9, 0.95),
            fused=use_fused,
        )
    )
    return optimizers


@torch.no_grad()
def evaluate_chess_loopres(
    model: MiniChessLoopRes,
    val_mm: np.memmap,
    hl_table: torch.Tensor,
    batch_size: int = 512,
    n_loops: int | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    n = len(val_mm)
    pol_loss_sum, val_loss_sum = 0.0, 0.0
    top1_ok, top3_ok, mae_sum, seen = 0, 0, 0.0, 0
    dev = next(model.parameters()).device
    bin_vals = (torch.arange(VALUE_BINS, device=dev, dtype=torch.float32) + 0.5) / VALUE_BINS

    for start in range(0, n, batch_size):
        chunk = val_mm[start : start + batch_size]
        x = torch.from_numpy(chunk["tokens"].copy()).to(dev, dtype=torch.long)
        y_pol = torch.from_numpy(chunk["move_id"].copy()).to(dev, dtype=torch.long)
        y_val = torch.from_numpy(chunk["val_bin"].copy()).to(dev, dtype=torch.long)

        if dev.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_logits, v_logits = model(x, n_loops=n_loops)
        else:
            p_logits, v_logits = model(x, n_loops=n_loops)

        bs = x.size(0)
        pol_loss_sum += F.cross_entropy(p_logits, y_pol, reduction="sum").item()
        v_target = hl_table[y_val]
        val_loss_sum += (-(v_target * F.log_softmax(v_logits, dim=-1)).sum(dim=-1)).sum().item()

        top3 = torch.topk(p_logits, k=3, dim=-1).indices
        top1_ok += (top3[:, 0] == y_pol).sum().item()
        top3_ok += (top3 == y_pol[:, None]).any(dim=-1).sum().item()

        pred_wp = (F.softmax(v_logits, dim=-1) * bin_vals[None, :]).sum(dim=-1)
        true_wp = (y_val.float() + 0.5) / VALUE_BINS
        mae_sum += (pred_wp - true_wp).abs().sum().item()
        seen += bs

    if was_training:
        model.train()
    return {
        "pol_loss": pol_loss_sum / seen,
        "val_loss": val_loss_sum / seen,
        "total_loss": (pol_loss_sum + val_loss_sum) / seen,
        "top1_acc": 100.0 * top1_ok / seen,
        "top3_acc": 100.0 * top3_ok / seen,
        "val_mae_pct": 100.0 * mae_sum / seen,
    }


def run_check_vram(args) -> None:
    """Testa 1 singolo batch B=256 (o args.batch_size) forward+backward+step su GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile: esegui --check_vram solo su GPU libera.")

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    bs = int(args.batch_size)
    model = MiniChessLoopRes(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_loops=args.n_loops,
        residual_window=args.residual_window,
        spatial_policy=not args.no_spatial_policy,
        d_head_spatial=args.d_head_spatial,
        grad_ckpt=args.grad_ckpt,
    ).to("cuda")
    model.train()

    optimizers = build_optimizers(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr)
    hl_table = build_hl_gauss_table(VALUE_BINS, sigma_bins=0.75, device="cuda")

    x = torch.randint(0, 13, (bs, SEQ_LEN), device="cuda", dtype=torch.long)
    yp = torch.randint(0, NUM_MOVES, (bs,), device="cuda", dtype=torch.long)
    yv = torch.randint(0, VALUE_BINS, (bs,), device="cuda", dtype=torch.long)

    t0 = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pl, vl = model(x)
        lp = F.cross_entropy(pl, yp)
        lv = (-(hl_table[yv] * F.log_softmax(vl, dim=-1)).sum(dim=-1)).mean()
        loss = lp + lv
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for opt in optimizers:
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    alloc_gb = torch.cuda.max_memory_allocated() / 1e9
    resv_gb = torch.cuda.max_memory_reserved() / 1e9
    n_params = sum(p.numel() for p in model.parameters())
    eff_layers = 3 + 6 * args.n_loops + 3
    print("=" * 76)
    print(
        f"[CHECK VRAM OK] MiniChessLoopRes ({n_params/1e6:.2f}M | {args.n_layers}L fisici -> {eff_layers}L effettivi, "
        f"n_loops={args.n_loops}, grad_ckpt={args.grad_ckpt})"
    )
    print(f"  Batch testato  : B={bs} x T={SEQ_LEN} (loss={loss.item():.4f} in {dt_ms:.1f} ms)")
    print(f"  VRAM Allocata  : {alloc_gb:.2f} GB  (Reserved: {resv_gb:.2f} GB | Target < 6.50 GB)")
    print("=" * 76)


def run_train(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta per il training di MiniChessLoopRes.")

    seed = 2026 if args.resume else 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_float32_matmul_precision("high")

    train_path = DATA_DIR / "train.bin"
    val_path = DATA_DIR / "val.bin"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Manca data_chess/train.bin o val.bin.")

    train_mm = np.memmap(train_path, dtype=RECORD_DTYPE, mode="r")
    val_mm = np.memmap(val_path, dtype=RECORD_DTYPE, mode="r")
    n_train = len(train_mm)

    mistakes_path = DATA_DIR / "mistakes.bin"
    mistakes_mm = None
    if mistakes_path.exists() and mistakes_path.stat().st_size >= RECORD_DTYPE.itemsize and args.mistakes_prob > 0.0:
        mistakes_mm = np.memmap(mistakes_path, dtype=RECORD_DTYPE, mode="r")
        print(
            f"[DATA] Replay errori attivo: {len(mistakes_mm):,} posizioni da {mistakes_path.name} "
            f"(mix={args.mistakes_prob*100:.1f}%)"
        )

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_d_model = args.d_model
    base_n_layers = args.n_layers
    base_n_heads = args.n_heads
    base_d_ff = args.d_ff

    if args.resume:
        resume_dir = RUNS_DIR / args.resume
        cfg_file = resume_dir / "config.json"
        if cfg_file.exists():
            prev_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            base_d_model = int(prev_cfg.get("d_model", base_d_model))
            base_n_layers = int(prev_cfg.get("n_layers", base_n_layers))
            base_n_heads = int(prev_cfg.get("n_heads", base_n_heads))
            base_d_ff = int(prev_cfg.get("d_ff", base_d_ff))

    use_spatial = not args.no_spatial_policy
    cfg = {
        "arch": "loopres",
        "d_model": base_d_model,
        "n_layers": base_n_layers,
        "n_heads": base_n_heads,
        "d_ff": base_d_ff,
        "n_loops": int(args.n_loops),
        "residual_window": int(args.residual_window),
        "spatial_policy": bool(use_spatial),
        "d_head_spatial": int(args.d_head_spatial),
        "d_loop": int(args.d_loop),
    }

    model = MiniChessLoopRes(**cfg, grad_ckpt=args.grad_ckpt).to("cuda")

    upgraded_from_base = False
    if args.resume:
        resume_dir = RUNS_DIR / args.resume
        ckpt = resume_dir / "best_model.safetensors"
        if not ckpt.exists():
            ckpt = resume_dir / "model.safetensors"
        if not ckpt.exists():
            raise FileNotFoundError(f"Nessun checkpoint trovato in {resume_dir}")
        sd = load_file(str(ckpt))
        load_res = model.load_state_dict(sd, strict=False)
        if load_res.unexpected_keys:
            raise RuntimeError(f"Chiavi inattese nel caricamento da {ckpt}: {load_res.unexpected_keys}")
        upgraded_from_base = len(load_res.missing_keys) > 0
        print(
            f"[RESUME] Caricato 100% dei pesi compatibili da {ckpt} "
            f"(nuovi tensori LoopRes/Spatial init-safe: {len(load_res.missing_keys)}) -> runs/{args.run_name}"
        )

    eff_layers = 3 + 6 * cfg["n_loops"] + 3
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[MODEL] MiniChessLoopRes | Parametri={n_params/1e6:.2f}M | "
        f"{cfg['n_layers']}L fisici -> {eff_layers}L effettivi (n_loops={cfg['n_loops']}, W={cfg['residual_window']}) | "
        f"SpatialPolicy={cfg['spatial_policy']} | grad_ckpt={args.grad_ckpt}"
    )

    optimizers = build_optimizers(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr)
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    if args.resume and not args.reset_opt and not upgraded_from_base:
        opt_ckpt = RUNS_DIR / args.resume / "optimizer_state.pt"
        if opt_ckpt.exists():
            try:
                opt_payload = torch.load(str(opt_ckpt), map_location="cuda", weights_only=False)
                saved_states = (
                    opt_payload["optimizers"]
                    if isinstance(opt_payload, dict) and "optimizers" in opt_payload
                    else opt_payload
                )
                if len(saved_states) == len(optimizers):
                    for opt, sd_opt, blrs in zip(optimizers, saved_states, base_lrs):
                        opt.load_state_dict(sd_opt)
                        for g, blr in zip(opt.param_groups, blrs):
                            g["lr"] = blr
                            if "initial_lr" in g:
                                g["initial_lr"] = blr
                    print(f"[RESUME] Caricato optimizer_state.pt da {opt_ckpt}")
            except Exception as exc:
                print(f"[RESUME WARN] Stato ottimizzatore ignorato ({exc}), partenza pulita.")
    elif args.resume and upgraded_from_base:
        print("[RESUME] Retrofit da MiniChessTransformer -> stato Muon/AdamW inizializzato pulito sui nuovi moduli.")

    hl_table = build_hl_gauss_table(VALUE_BINS, sigma_bins=0.75, device="cuda")

    # Valutazione allo step 0 per verificare assenza di shock rispetto a r4
    ev0_l1 = evaluate_chess_loopres(model, val_mm, hl_table, batch_size=args.batch_size, n_loops=1)
    ev0_l2 = evaluate_chess_loopres(model, val_mm, hl_table, batch_size=args.batch_size, n_loops=cfg["n_loops"])
    print(
        f"[STEP 0 CHECK] n_loops=1: val_loss={ev0_l1['total_loss']:.4f} top1={ev0_l1['top1_acc']:.2f}% | "
        f"n_loops={cfg['n_loops']}: val_loss={ev0_l2['total_loss']:.4f} top1={ev0_l2['top1_acc']:.2f}%"
    )

    # Warmup / torch.compile (disattivato se grad_ckpt è attivo per evitare ricompilazioni inutili)
    w_chunk = train_mm[: args.batch_size]
    xw = torch.from_numpy(w_chunk["tokens"].copy()).to("cuda", dtype=torch.long)
    ypw = torch.from_numpy(w_chunk["move_id"].copy()).to("cuda", dtype=torch.long)
    yvw = torch.from_numpy(w_chunk["val_bin"].copy()).to("cuda", dtype=torch.long)

    model.train()
    if not args.grad_ckpt and not args.no_compile:
        try:
            print("[COMPILE] Compilazione torch.compile MiniChessLoopRes...")
            c_model = torch.compile(model)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                plw, vlw = c_model(xw)
                lw = F.cross_entropy(plw, ypw) + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
            lw.backward()
        except Exception as exc:
            print(f"[COMPILE WARN] Fallback eager BF16 ({exc})")
            c_model = model
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                plw, vlw = c_model(xw)
                lw = F.cross_entropy(plw, ypw) + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
            lw.backward()
    else:
        c_model = model
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            plw, vlw = c_model(xw)
            lw = F.cross_entropy(plw, ypw) + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
        lw.backward()

    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    stream = ShuffledBlockStream(train_mm, block_size=4096, window_blocks=16, seed=seed)
    mix_rng = np.random.default_rng(seed + 99)

    eff_bs = args.batch_size * args.grad_accum
    print(
        f"[TRAIN] Run='{args.run_name}' | Durata={args.duration}s ({args.duration/60:.1f} min) | "
        f"BS={args.batch_size} x accum={args.grad_accum} (eff={eff_bs}) | Shuffle blocchi 4096 attivo"
    )

    t0 = time.perf_counter()
    last_log = t0
    last_eval = t0
    step = 0
    pos_seen = 0
    best_loss = float("inf")
    history = []

    def save_opt_state(curr_step: int, curr_loss: float) -> None:
        torch.save(
            {
                "optimizers": [opt.state_dict() for opt in optimizers],
                "step": curr_step,
                "best_loss": float(curr_loss),
            },
            str(run_dir / "optimizer_state.pt"),
        )

    # Salva config.json fin da subito così la cartella run è autodescrittiva
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    loss_acc = 0.0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= args.duration:
            break

        # Schedule WSD: 5% warmup -> 70% costante -> 25% decay lineare a 0
        prog = min(elapsed / max(args.duration, 1), 1.0)
        if prog < 0.05:
            mult = prog / 0.05
        elif prog < 0.75:
            mult = 1.0
        else:
            mult = max(0.0, (1.0 - prog) / 0.25)

        for opt, blrs in zip(optimizers, base_lrs):
            for g, blr in zip(opt.param_groups, blrs):
                g["lr"] = blr * mult

        loss_acc = 0.0
        pol_acc = 0.0
        val_acc = 0.0
        for _ in range(args.grad_accum):
            chunk = stream.next_batch(args.batch_size)
            tok_np = chunk["tokens"].copy()
            pol_np = chunk["move_id"].copy()
            val_np = chunk["val_bin"].copy()

            if mistakes_mm is not None:
                n_mix = int(args.batch_size * args.mistakes_prob)
                if n_mix > 0:
                    m_idx = mix_rng.integers(0, len(mistakes_mm), size=n_mix)
                    b_idx = mix_rng.choice(args.batch_size, size=n_mix, replace=False)
                    m_rows = mistakes_mm[m_idx]
                    tok_np[b_idx] = m_rows["tokens"]
                    pol_np[b_idx] = m_rows["move_id"]
                    val_np[b_idx] = m_rows["val_bin"]

            x = torch.from_numpy(tok_np).pin_memory().to("cuda", dtype=torch.long, non_blocking=True)
            yp = torch.from_numpy(pol_np).pin_memory().to("cuda", dtype=torch.long, non_blocking=True)
            yv = torch.from_numpy(val_np).pin_memory().to("cuda", dtype=torch.long, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pl, vl = c_model(x)
                lp = F.cross_entropy(pl, yp)
                lv = (-(hl_table[yv] * F.log_softmax(vl, dim=-1)).sum(dim=-1)).mean()
                loss = (lp + lv) / args.grad_accum
            loss.backward()
            loss_acc += loss.item()
            pol_acc += lp.item() / args.grad_accum
            val_acc += lv.item() / args.grad_accum
            pos_seen += args.batch_size

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        step += 1

        now = time.perf_counter()
        if now - last_log >= 30.0 or step == 1:
            dt = max(now - t0, 1e-6)
            tps = pos_seen / dt
            vram = torch.cuda.max_memory_allocated() / 1e9
            rec = {
                "t": round(dt, 1),
                "step": step,
                "epoch": stream.epoch,
                "train_loss": round(loss_acc, 4),
                "pos_s": round(tps, 1),
            }

            if (now - last_eval >= args.eval_every) or step == 1:
                ev = evaluate_chess_loopres(
                    model, val_mm, hl_table, batch_size=args.batch_size, n_loops=cfg["n_loops"]
                )
                rec["val_total"] = round(ev["total_loss"], 4)
                rec["val_top1"] = round(ev["top1_acc"], 2)
                rec["val_mae"] = round(ev["val_mae_pct"], 2)
                last_eval = now
                if ev["total_loss"] < best_loss:
                    best_loss = ev["total_loss"]
                    save_file(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        str(run_dir / "best_model.safetensors"),
                    )
                    save_opt_state(step, best_loss)
                    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                print(
                    f"  t={dt:6.1f}s | step {step:5d} (ep {stream.epoch}) | tr {loss_acc:.3f} "
                    f"(p={pol_acc:.2f} v={val_acc:.2f}) | VAL loss={ev['total_loss']:.3f} "
                    f"top1={ev['top1_acc']:5.2f}% top3={ev['top3_acc']:5.2f}% mae={ev['val_mae_pct']:4.2f}% | "
                    f"grad {gn:.2f} | {tps/1000:4.1f}k pos/s | VRAM {vram:.2f} GB"
                )
            else:
                print(
                    f"  t={dt:6.1f}s | step {step:5d} (ep {stream.epoch}) | tr {loss_acc:.3f} "
                    f"(p={pol_acc:.2f} v={val_acc:.2f}) | grad {gn:.2f} | "
                    f"{tps/1000:4.1f}k pos/s | VRAM {vram:.2f} GB"
                )
            history.append(rec)
            last_log = now

    torch.cuda.synchronize()
    ev_final = evaluate_chess_loopres(model, val_mm, hl_table, batch_size=args.batch_size, n_loops=cfg["n_loops"])
    save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(run_dir / "model.safetensors"))
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    best_path = run_dir / "best_model.safetensors"
    if ev_final["total_loss"] <= best_loss or not best_path.exists():
        best_loss = ev_final["total_loss"]
        save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(best_path))
        save_opt_state(step, best_loss)
    elif not (run_dir / "optimizer_state.pt").exists():
        save_opt_state(step, ev_final["total_loss"])

    history.append(
        {
            "t": round(time.perf_counter() - t0, 1),
            "step": step,
            "epoch": stream.epoch,
            "train_loss": round(loss_acc, 4),
            "pos_s": round(pos_seen / max(time.perf_counter() - t0, 1e-6), 1),
            "val_total": round(ev_final["total_loss"], 4),
            "val_top1": round(ev_final["top1_acc"], 2),
        }
    )
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_chart(
        history,
        run_dir / "curva_chess.png",
        f"MiniChessLoopRes [{args.run_name}] ({n_params/1e6:.1f}M | 12L->{eff_layers}L + SpatialPolicy)",
    )

    # Confronto finale su val.bin (sul best_model.safetensors) tra n_loops=1 e n_loops=2
    model.load_state_dict(load_file(str(best_path)))
    ev_cmp_1 = evaluate_chess_loopres(model, val_mm, hl_table, batch_size=args.batch_size, n_loops=1)
    ev_cmp_2 = evaluate_chess_loopres(model, val_mm, hl_table, batch_size=args.batch_size, n_loops=2)

    print("\n" + "=" * 78)
    print(f"TRAINING LOOPRES COMPLETATO [{args.run_name}] in {(time.perf_counter() - t0)/60:.1f} min")
    print(f"  Best Val Total Loss      : {best_loss:.4f} (salvato in {best_path})")
    print(f"  Posizioni viste totali   : {pos_seen/1e6:.2f}M ({pos_seen/n_train:.2f} epoche shuffled)")
    print(f"  Picco VRAM               : {torch.cuda.max_memory_allocated()/1e9:.2f} GB / 8.00 GB")
    print(f"  Grafico                  : {run_dir / 'curva_chess.png'}")
    print("-" * 78)
    print("  CONFRONTO FINALE SU val.bin (best_model.safetensors): n_loops=1 (12L) vs n_loops=2 (18L)")
    print(
        f"    n_loops=1 (12L) -> Total={ev_cmp_1['total_loss']:.4f} "
        f"(Pol={ev_cmp_1['pol_loss']:.4f}, Val={ev_cmp_1['val_loss']:.4f}) | "
        f"Top-1={ev_cmp_1['top1_acc']:5.2f}% | Top-3={ev_cmp_1['top3_acc']:5.2f}% | MAE={ev_cmp_1['val_mae_pct']:4.2f}%"
    )
    print(
        f"    n_loops=2 (18L) -> Total={ev_cmp_2['total_loss']:.4f} "
        f"(Pol={ev_cmp_2['pol_loss']:.4f}, Val={ev_cmp_2['val_loss']:.4f}) | "
        f"Top-1={ev_cmp_2['top1_acc']:5.2f}% | Top-3={ev_cmp_2['top3_acc']:5.2f}% | MAE={ev_cmp_2['val_mae_pct']:4.2f}%"
    )
    d_loss = ev_cmp_2["total_loss"] - ev_cmp_1["total_loss"]
    d_top1 = ev_cmp_2["top1_acc"] - ev_cmp_1["top1_acc"]
    print(f"    Delta (2 vs 1)  -> Total Loss {d_loss:+.4f} | Top-1 {d_top1:+.2f}%")
    print("=" * 78)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MiniChessLoopRes (12L->18L LoopRes arXiv:2611.31094 + SpatialPolicyHead 64x64)"
    )
    p.add_argument("--mode", choices=["train", "check_vram"], default="train")
    p.add_argument("--check_vram", action="store_true", help="Testa 1 solo batch B=256 forward+backward e termina")
    p.add_argument("--run_name", type=str, default="minichess_22m_r5")
    p.add_argument("--resume", type=str, default="minichess_22m_r4", help="Run da cui caricare i pesi base (vuoto per scratch)")
    p.add_argument("--reset_opt", action="store_true", help="Ignora optimizer_state.pt anche su resume loopres->loopres")
    p.add_argument("--mistakes_prob", type=float, default=0.05)
    p.add_argument("--duration", type=int, default=2700)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--grad_ckpt", action="store_true", help="Attiva activation checkpointing sui blocchi Transformer")
    p.add_argument("--no_compile", action="store_true", help="Disattiva torch.compile in training")
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--n_heads", type=int, default=6)
    p.add_argument("--d_ff", type=int, default=1536)
    p.add_argument("--n_loops", type=int, default=2)
    p.add_argument("--residual_window", type=int, default=1)
    p.add_argument("--d_head_spatial", type=int, default=128)
    p.add_argument("--d_loop", type=int, default=64)
    p.add_argument("--no_spatial_policy", action="store_true")
    p.add_argument("--muon_lr", type=float, default=0.0003)
    p.add_argument("--adam_lr", type=float, default=6e-4)
    p.add_argument("--eval_every", type=int, default=300)
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    if args.check_vram or args.mode == "check_vram":
        run_check_vram(args)
    else:
        run_train(args)
