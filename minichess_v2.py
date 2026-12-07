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
    VOCAB_BOARD,
    NUM_MOVES,
    VALUE_BINS,
    ID_TO_UCI,
    RECORD_DTYPE,
    build_hl_gauss_table,
    save_chart,
)

PROMO_CHAR_TO_ID = {"q": 1, "r": 2, "b": 3, "n": 4}
NUM_BOARD_SQUARES = 64
NUM_STATE_TOKENS = SEQ_LEN - NUM_BOARD_SQUARES  # 5 token extra: 4 arrocchi + 1 en-passant

# 2D Relative Positional Bias:
#   - 0..224   (225 bucket): spostamenti 2D (dr, dc) in [-7, +7]^2 tra le 64 caselle
#   - 225..229 (  5 bucket): casella scacchiera -> token di stato k (k in 0..4)
#   - 230..234 (  5 bucket): token di stato k -> casella scacchiera (k in 0..4)
#   - 235..259 ( 25 bucket): token di stato k1 -> token di stato k2 (5x5)
REL_2D_BUCKETS = 225
REL_EXTRA_BUCKETS = NUM_STATE_TOKENS + NUM_STATE_TOKENS + (NUM_STATE_TOKENS * NUM_STATE_TOKENS)
REL_TOTAL_BUCKETS = REL_2D_BUCKETS + REL_EXTRA_BUCKETS  # 260


# =============================================================================
# 1. BUFFER PRECALCOLATI: 2D RELATIVE POSITIONAL BIAS (69x69) + SPATIAL MOVES
# =============================================================================
def build_rel_pos_2d_index() -> torch.Tensor:
    """
    Precalcola la mappa fissa piatta [69 * 69 = 4761] di indici interi in [0, 259]:
      - (i < 64, j < 64)  -> (dr + 7) * 15 + (dc + 7) in [0..224], con dr = r_j - r_i, dc = c_j - c_i
      - (i < 64, j >= 64) -> 225 + (j - 64) in [225..229]
      - (i >= 64, j < 64) -> 230 + (i - 64) in [230..234]
      - (i >= 64, j >= 64)-> 235 + (i - 64) * 5 + (j - 64) in [235..259]
    Compatibile al 100% con CUDA Graphs e ONNX (Shape=0).
    """
    idx_mat = torch.empty((SEQ_LEN, SEQ_LEN), dtype=torch.long)
    board_to_state_base = REL_2D_BUCKETS
    state_to_board_base = board_to_state_base + NUM_STATE_TOKENS
    state_to_state_base = state_to_board_base + NUM_STATE_TOKENS

    for i in range(SEQ_LEN):
        for j in range(SEQ_LEN):
            if i < NUM_BOARD_SQUARES and j < NUM_BOARD_SQUARES:
                ri, ci = divmod(i, 8)
                rj, cj = divmod(j, 8)
                dr = (rj - ri) + 7
                dc = (cj - ci) + 7
                idx_mat[i, j] = dr * 15 + dc
            elif i < NUM_BOARD_SQUARES and j >= NUM_BOARD_SQUARES:
                idx_mat[i, j] = board_to_state_base + (j - NUM_BOARD_SQUARES)
            elif i >= NUM_BOARD_SQUARES and j < NUM_BOARD_SQUARES:
                idx_mat[i, j] = state_to_board_base + (i - NUM_BOARD_SQUARES)
            else:
                si = i - NUM_BOARD_SQUARES
                sj = j - NUM_BOARD_SQUARES
                idx_mat[i, j] = state_to_state_base + si * NUM_STATE_TOKENS + sj

    return idx_mat.reshape(-1)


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
        self.promo_proj = nn.Linear(self.d_model, 4, bias=False)

        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.zeros_(self.k_proj.weight)
        nn.init.zeros_(self.promo_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = x[:, :NUM_BOARD_SQUARES]
        q = self.q_proj(x_sq).float()
        k = self.k_proj(x_sq).float()

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        move_logits = scores[:, self.move_from_sq, self.move_to_sq]

        promo_sq = self.promo_proj(x_sq).float()
        promo_chan = (self.move_promo_id - 1).clamp_min(0)
        promo_mask = (self.move_promo_id > 0).to(dtype=promo_sq.dtype)
        promo_logits = promo_sq[:, self.move_to_sq, promo_chan] * promo_mask[None, :]

        return move_logits + promo_logits


# =============================================================================
# 2. ARCHITETTURA MINICHESSFORMER-2D (2D RelBias + Lc0 Smolgen + QK-Norm)
# =============================================================================
class ReLU2MLP(nn.Module):
    """
    FFN ReLU^2 (2 GEMM, 33% meno FLOPs e banda VRAM rispetto a SwiGLU a parità di d_ff=1152,
    4 nodi elementari fusi in CUDA/ONNX: MatMul -> Relu -> Mul -> MatMul).
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())


class SwiGLUMLP(nn.Module):
    """Variante opzionale SwiGLU selezionabile da config (default='relu2')."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.d_ff = int(d_ff)
        self.fc12 = nn.Linear(d_model, 2 * self.d_ff, bias=False)
        self.fc2 = nn.Linear(self.d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = torch.split(self.fc12(x), self.d_ff, dim=-1)
        return self.fc2(F.silu(gate) * up)


class ChessFormer2DAttention(nn.Module):
    """
    Self-Attention bidirezionale 69x69 stile Lc0 BT4 / ChessFormer:
      - QK-Norm (RMSNorm per testa, d_head=32)
      - 2D Relative Positional Bias apprendibile [n_heads, 260] (225 spostamenti 2D + 35 stato)
      - Smolgen leggero per layer sui 64 token scacchiera -> [B, n_heads, 64, 64]
        (zero-padded sui 5 token di stato extra) con proiettore finale condiviso [smolgen_hidden -> 4096]
    """

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 12,
        rel_pos_idx: torch.Tensor | None = None,
        use_smolgen: bool = True,
        smolgen_per_sq: int = 16,
        smolgen_bottleneck: int = 128,
        smolgen_hidden: int = 64,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) non divisibile per n_heads ({n_heads})")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.use_smolgen = bool(use_smolgen)
        self.smol_per_sq = int(smolgen_per_sq)
        self.smol_bottleneck = int(smolgen_bottleneck)
        self.smolgen_hidden = int(smolgen_hidden)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

        if rel_pos_idx is None:
            rel_pos_idx = build_rel_pos_2d_index()
        self.register_buffer("rel_pos_idx", rel_pos_idx, persistent=False)
        self.rel_pos_bias = nn.Parameter(torch.zeros(self.n_heads, REL_TOTAL_BUCKETS))

        if self.use_smolgen:
            self.smol_compress = nn.Linear(self.d_model, self.smol_per_sq, bias=False)
            self.smol_fc1 = nn.Linear(
                NUM_BOARD_SQUARES * self.smol_per_sq,
                self.smol_bottleneck,
                bias=False,
            )
            self.smol_norm1 = nn.RMSNorm(self.smol_bottleneck)
            self.smol_fc2 = nn.Linear(
                self.smol_bottleneck,
                self.n_heads * self.smolgen_hidden,
                bias=False,
            )
            self.smol_norm2 = nn.RMSNorm(self.smolgen_hidden)
        else:
            self.smol_compress = None
            self.smol_fc1 = None
            self.smol_norm1 = None
            self.smol_fc2 = None
            self.smol_norm2 = None

    def forward(
        self,
        x: torch.Tensor,
        smolgen_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = torch.split(self.qkv(x), self.d_model, dim=-1)
        q = q.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(-1, SEQ_LEN, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)

        rel_bias = (
            self.rel_pos_bias[:, self.rel_pos_idx]
            .reshape(1, self.n_heads, SEQ_LEN, SEQ_LEN)
            .to(v.dtype)
        )

        if self.use_smolgen and smolgen_weight is not None:
            s = self.smol_compress(x[:, :NUM_BOARD_SQUARES]).reshape(
                -1, NUM_BOARD_SQUARES * self.smol_per_sq
            )
            s = self.smol_norm1(F.silu(self.smol_fc1(s)))
            s = self.smol_norm2(
                self.smol_fc2(s).reshape(-1, self.n_heads, self.smolgen_hidden)
            ).to(v.dtype)
            smol_64 = F.linear(s, smolgen_weight.to(v.dtype)).reshape(
                -1, self.n_heads, NUM_BOARD_SQUARES, NUM_BOARD_SQUARES
            )
            smol_69 = F.pad(smol_64, (0, NUM_STATE_TOKENS, 0, NUM_STATE_TOKENS))
            attn_bias = smol_69 + rel_bias
        else:
            attn_bias = rel_bias

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            is_causal=False,
        )
        return self.proj(out.transpose(1, 2).reshape(-1, SEQ_LEN, self.d_model))


class ChessFormer2DBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rel_pos_idx: torch.Tensor,
        use_smolgen: bool = True,
        smolgen_per_sq: int = 16,
        smolgen_bottleneck: int = 128,
        smolgen_hidden: int = 64,
        ffn_type: str = "relu2",
    ):
        super().__init__()
        self.n1 = nn.RMSNorm(d_model)
        self.attn = ChessFormer2DAttention(
            d_model=d_model,
            n_heads=n_heads,
            rel_pos_idx=rel_pos_idx,
            use_smolgen=use_smolgen,
            smolgen_per_sq=smolgen_per_sq,
            smolgen_bottleneck=smolgen_bottleneck,
            smolgen_hidden=smolgen_hidden,
        )
        self.n2 = nn.RMSNorm(d_model)
        if ffn_type.lower() == "swiglu":
            self.mlp: nn.Module = SwiGLUMLP(d_model, d_ff)
        else:
            self.mlp = ReLU2MLP(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        smolgen_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.n1(x), smolgen_weight)
        x = x + self.mlp(self.n2(x))
        return x


class MiniChessFormer2D(nn.Module):
    """
    MiniChessFormer-2D (~21.8M parametri nella configurazione default RTX 5050 Laptop 8 GB):
      - d_model=384, n_layers=12, n_heads=12 (d_head=32), d_ff=1152 (ReLU^2), RMSNorm + QK-Norm
      - 2D Relative Positional Bias 15x15 (225 displacement scacchiera + 35 interazioni stato = 260)
      - Smolgen leggero per layer + proiettore finale condiviso [smolgen_hidden -> 64*64]
      - Dual Attention Pooling + Policy Head + SpatialPolicyHead 64x64 + Value Head HL-Gauss 128 bin
    """

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 12,
        n_heads: int = 12,
        d_ff: int = 1152,
        ffn_type: str = "relu2",
        smolgen: bool = True,
        smolgen_per_sq: int = 16,
        smolgen_bottleneck: int = 128,
        smolgen_hidden: int = 64,
        spatial_policy: bool = True,
        d_head_spatial: int = 128,
        grad_ckpt: bool = False,
        arch: str = "chessformer2d",
        **_extra,
    ):
        super().__init__()
        self.arch = str(arch)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.ffn_type = str(ffn_type).lower()
        self.use_smolgen = bool(smolgen)
        self.smolgen_per_sq = int(smolgen_per_sq)
        self.smolgen_bottleneck = int(smolgen_bottleneck)
        self.smolgen_hidden = int(smolgen_hidden)
        self.use_spatial_policy = bool(spatial_policy)
        self.d_head_spatial = int(d_head_spatial)
        self.grad_ckpt = bool(grad_ckpt)

        self.tok_emb = nn.Embedding(VOCAB_BOARD, self.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, self.d_model) * 0.02)

        rel_pos_idx = build_rel_pos_2d_index()
        self.blocks = nn.ModuleList(
            [
                ChessFormer2DBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    rel_pos_idx=rel_pos_idx,
                    use_smolgen=self.use_smolgen,
                    smolgen_per_sq=self.smolgen_per_sq,
                    smolgen_bottleneck=self.smolgen_bottleneck,
                    smolgen_hidden=self.smolgen_hidden,
                    ffn_type=self.ffn_type,
                )
                for _ in range(self.n_layers)
            ]
        )

        # Proiettore finale Smolgen condiviso tra tutti i layer (unica chiave in state_dict -> safetensors-safe)
        if self.use_smolgen:
            self.smolgen_proj = nn.Linear(
                self.smolgen_hidden,
                NUM_BOARD_SQUARES * NUM_BOARD_SQUARES,
                bias=False,
            )
        else:
            self.smolgen_proj = None

        self.norm_f = nn.RMSNorm(self.d_model)
        self.pool_w = nn.Linear(self.d_model, 2, bias=False)
        self.policy_head = nn.Linear(self.d_model, NUM_MOVES, bias=False)
        self.value_head = nn.Linear(self.d_model, VALUE_BINS, bias=False)

        if self.use_spatial_policy:
            self.spatial_policy = SpatialPolicyHead(
                d_model=self.d_model,
                d_head=self.d_head_spatial,
            )
        else:
            self.spatial_policy = None

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

        # Zero-init residuale sui rami Attention/MLP e bias posizionali relativi
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.proj.weight)
            nn.init.zeros_(blk.attn.rel_pos_bias)
            nn.init.zeros_(blk.mlp.fc2.weight)

        # Scala piccola sul generatore condiviso Smolgen: bias iniziale ~0.02 logit + gradiente immediato allo step 0
        if self.smolgen_proj is not None:
            nn.init.normal_(
                self.smolgen_proj.weight,
                std=0.02 / math.sqrt(float(self.smolgen_hidden)),
            )

        # Zero-init identity-safe sulla testa spaziale residuale 64x64
        if self.spatial_policy is not None:
            nn.init.normal_(self.spatial_policy.q_proj.weight, std=0.02)
            nn.init.zeros_(self.spatial_policy.k_proj.weight)
            nn.init.zeros_(self.spatial_policy.promo_proj.weight)

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tok_emb(idx) + self.pos_emb
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        smol_w = self.smolgen_proj.weight if self.smolgen_proj is not None else None

        if self.grad_ckpt and self.training:
            for blk in self.blocks:
                x = checkpoint(blk, x, smol_w, use_reentrant=False)
        else:
            for blk in self.blocks:
                x = blk(x, smol_w)

        x = self.norm_f(x)
        weights = F.softmax(self.pool_w(x).float(), dim=1).to(x.dtype)
        h_pol = (x * weights[:, :, 0:1]).sum(dim=1)
        h_val = (x * weights[:, :, 1:2]).sum(dim=1)

        policy_logits = self.policy_head(h_pol).float()
        if self.spatial_policy is not None:
            spatial_logits = self.spatial_policy(x[:, :NUM_BOARD_SQUARES]).float()
            policy_logits = policy_logits + spatial_logits
        value_logits = self.value_head(h_val).float()
        return policy_logits, value_logits


# =============================================================================
# 3. STREAM SHUFFLED A BLOCCHI DA 4096 RECORD (100% COMPATIBILE CON TRAIN.BIN)
# =============================================================================
class ShuffledBlockStream:
    """
    Legge train.bin (RECORD_DTYPE 72 byte/record, 69 token uint8) estraendo a ogni epoca
    una permutazione casuale di blocchi da 4096 record e mescolando finestre RAM multi-blocco.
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
# 4. MUON + ADAMW FUSED, COSINE COOLDOWN, CHECK VRAM E TRAINING LOOP
# =============================================================================
def build_optimizers(model: MiniChessFormer2D, muon_lr: float, adam_lr: float):
    """
    Muon sulle matrici lineari 2D del backbone (blocks.*, esclusa la tabella rel_pos_bias)
    + AdamW fused su embedding, teste, proiettore Smolgen condiviso, RMSNorm e bias posizionali.
    """
    muon_params, adam_decay, adam_nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and name.startswith("blocks.") and "rel_pos_bias" not in name:
            muon_params.append(p)
        elif p.ndim >= 2 and "rel_pos_bias" not in name and name != "pos_emb":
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
                torch.optim.Muon(
                    muon_params,
                    lr=muon_lr,
                    momentum=0.95,
                    weight_decay=0.01,
                )
            )
        print(
            f"[OPT] torch.optim.Muon ({len(muon_params)} matrici 2D backbone, lr={muon_lr}) "
            f"+ AdamW fused (lr={adam_lr})"
        )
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


def compute_wsd_cosine_lr_mult(prog: float, min_lr_ratio: float = 0.0) -> float:
    """
    Schedule WSD con Cosine Cooldown:
      - 0% ..  5%: warmup lineare da 0 -> 1.0
      - 5% .. 75%: fase stabile a 1.0
      - 75%..100%: cosine cooldown morbido da 1.0 -> min_lr_ratio
    """
    p = min(max(float(prog), 0.0), 1.0)
    if p < 0.05:
        return p / 0.05
    if p < 0.75:
        return 1.0
    cd = (p - 0.75) / 0.25
    cosine = 0.5 * (1.0 + math.cos(math.pi * cd))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate_chess_v2(
    model: MiniChessFormer2D,
    val_mm: np.memmap,
    hl_table: torch.Tensor,
    batch_size: int = 512,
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
                p_logits, v_logits = model(x)
        else:
            p_logits, v_logits = model(x)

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


def _make_config_from_args(args) -> dict:
    return {
        "arch": "chessformer2d",
        "d_model": int(args.d_model),
        "n_layers": int(args.n_layers),
        "n_heads": int(args.n_heads),
        "d_ff": int(args.d_ff),
        "ffn_type": str(args.ffn_type).lower(),
        "smolgen": not bool(args.no_smolgen),
        "smolgen_per_sq": int(args.smolgen_per_sq),
        "smolgen_bottleneck": int(args.smolgen_bottleneck),
        "smolgen_hidden": int(args.smolgen_hidden),
        "spatial_policy": not bool(args.no_spatial_policy),
        "d_head_spatial": int(args.d_head_spatial),
    }


def run_check_vram(args) -> None:
    """Testa 1 singolo batch B=256 (o args.batch_size) forward+backward+step su GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile: esegui --check_vram solo su GPU.")

    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    bs = int(args.batch_size)
    cfg = _make_config_from_args(args)
    model = MiniChessFormer2D(**cfg, grad_ckpt=args.grad_ckpt).to("cuda")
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
    print("=" * 78)
    print(
        f"[CHECK VRAM OK] MiniChessFormer2D ({n_params/1e6:.2f}M | "
        f"{cfg['n_layers']}L x d={cfg['d_model']}, h={cfg['n_heads']}, ff={cfg['d_ff']} [{cfg['ffn_type']}], "
        f"Smolgen={cfg['smolgen']}, grad_ckpt={args.grad_ckpt})"
    )
    print(f"  Batch testato  : B={bs} x T={SEQ_LEN} (loss={loss.item():.4f} in {dt_ms:.1f} ms)")
    print(f"  VRAM Allocata  : {alloc_gb:.2f} GB  (Reserved: {resv_gb:.2f} GB | Target < 6.00 GB)")
    print("=" * 78)


def run_train(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta per il training di MiniChessFormer2D.")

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
    if (
        mistakes_path.exists()
        and mistakes_path.stat().st_size >= RECORD_DTYPE.itemsize
        and args.mistakes_prob > 0.0
    ):
        mistakes_mm = np.memmap(mistakes_path, dtype=RECORD_DTYPE, mode="r")
        print(
            f"[DATA] Replay errori attivo: {len(mistakes_mm):,} posizioni da {mistakes_path.name} "
            f"(mix={args.mistakes_prob*100:.1f}%)"
        )

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = _make_config_from_args(args)
    if args.resume:
        resume_dir = RUNS_DIR / args.resume
        cfg_file = resume_dir / "config.json"
        if cfg_file.exists():
            prev_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if str(prev_cfg.get("arch", "")).lower() == "chessformer2d":
                for k in cfg:
                    if k in prev_cfg:
                        cfg[k] = prev_cfg[k]

    model = MiniChessFormer2D(**cfg, grad_ckpt=args.grad_ckpt).to("cuda")

    if args.resume:
        resume_dir = RUNS_DIR / args.resume
        ckpt = resume_dir / "best_model.safetensors"
        if not ckpt.exists():
            ckpt = resume_dir / "model.safetensors"
        if not ckpt.exists():
            raise FileNotFoundError(f"Nessun checkpoint trovato in {resume_dir}")
        sd = load_file(str(ckpt))
        model.load_state_dict(sd, strict=True)
        print(f"[RESUME] Caricati pesi MiniChessFormer2D da {ckpt} -> runs/{args.run_name}")

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[MODEL] MiniChessFormer2D | Parametri={n_params/1e6:.2f}M | "
        f"{cfg['n_layers']}L x d={cfg['d_model']} (h={cfg['n_heads']}, ff={cfg['d_ff']} {cfg['ffn_type']}) | "
        f"2D-RelBias=225+35 | Smolgen={cfg['smolgen']} (h={cfg['smolgen_hidden']}) | "
        f"SpatialPolicy={cfg['spatial_policy']} | Train={n_train:,} pos"
    )

    optimizers = build_optimizers(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr)
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    if args.resume and not args.reset_opt:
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
    elif args.resume and args.reset_opt:
        print("[RESUME] Flag --reset_opt attivo: stato ottimizzatore reinizializzato.")

    hl_table = build_hl_gauss_table(VALUE_BINS, sigma_bins=0.75, device="cuda")

    # Warmup / torch.compile
    w_chunk = train_mm[: args.batch_size]
    xw = torch.from_numpy(w_chunk["tokens"].copy()).to("cuda", dtype=torch.long)
    ypw = torch.from_numpy(w_chunk["move_id"].copy()).to("cuda", dtype=torch.long)
    yvw = torch.from_numpy(w_chunk["val_bin"].copy()).to("cuda", dtype=torch.long)

    model.train()
    if not args.grad_ckpt and not args.no_compile:
        try:
            print("[COMPILE] Compilazione torch.compile MiniChessFormer2D...")
            c_model = torch.compile(model)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                plw, vlw = c_model(xw)
                lw = (
                    F.cross_entropy(plw, ypw)
                    + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
                )
            lw.backward()
        except Exception as exc:
            print(f"[COMPILE WARN] Fallback eager BF16 ({exc})")
            c_model = model
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                plw, vlw = c_model(xw)
                lw = (
                    F.cross_entropy(plw, ypw)
                    + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
                )
            lw.backward()
    else:
        c_model = model
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            plw, vlw = c_model(xw)
            lw = (
                F.cross_entropy(plw, ypw)
                + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
            )
        lw.backward()

    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    stream = ShuffledBlockStream(train_mm, block_size=4096, window_blocks=16, seed=seed)
    mix_rng = np.random.default_rng(seed + 99)

    eff_bs = args.batch_size * args.grad_accum
    max_steps = max(0, int(args.max_steps))
    stop_desc = f"MaxSteps={max_steps}" if max_steps > 0 else f"Durata={args.duration}s ({args.duration/60:.1f} min)"
    print(
        f"[TRAIN] Run='{args.run_name}' | {stop_desc} | "
        f"BS={args.batch_size} x accum={args.grad_accum} (eff={eff_bs}) | "
        f"WSD + Cosine Cooldown | Shuffle blocchi 4096 attivo"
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

    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    loss_acc = 0.0
    while True:
        elapsed = time.perf_counter() - t0
        if max_steps > 0 and step >= max_steps:
            break
        if elapsed >= args.duration:
            break

        if max_steps > 0:
            prog = min(step / max(max_steps, 1), min(elapsed / max(args.duration, 1), 1.0) if args.duration < 86400 else 1.0)
            prog = step / max(max_steps, 1)
        else:
            prog = min(elapsed / max(args.duration, 1), 1.0)

        mult = compute_wsd_cosine_lr_mult(prog, min_lr_ratio=0.0)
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
        if (now - last_log >= 30.0) or step == 1 or (max_steps > 0 and step % 5 == 0):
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

            if (now - last_eval >= args.eval_every) or (step == 1 and max_steps == 0):
                ev = evaluate_chess_v2(model, val_mm, hl_table, batch_size=args.batch_size)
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
    ev_final = evaluate_chess_v2(model, val_mm, hl_table, batch_size=args.batch_size)
    save_file(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        str(run_dir / "model.safetensors"),
    )
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    best_path = run_dir / "best_model.safetensors"
    if ev_final["total_loss"] <= best_loss or not best_path.exists():
        best_loss = ev_final["total_loss"]
        save_file(
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
            str(best_path),
        )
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
            "val_mae": round(ev_final["val_mae_pct"], 2),
        }
    )
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_chart(
        history,
        run_dir / "curva_chess.png",
        f"MiniChessFormer-2D [{args.run_name}] ({n_params/1e6:.1f}M | {cfg['n_layers']}L 2D-RelBias + Smolgen)",
    )

    print("\n" + "=" * 78)
    print(f"TRAINING MINICHESSFORMER-2D COMPLETATO [{args.run_name}] in {(time.perf_counter() - t0)/60:.2f} min")
    print(f"  Step eseguiti            : {step:,} ({pos_seen/1e6:.2f}M posizioni | {pos_seen/n_train:.3f} epoche)")
    print(
        f"  Val Finale (val.bin)     : Total={ev_final['total_loss']:.4f} "
        f"(Pol={ev_final['pol_loss']:.4f}, Val={ev_final['val_loss']:.4f}) | "
        f"Top-1={ev_final['top1_acc']:.2f}% | Top-3={ev_final['top3_acc']:.2f}% | MAE={ev_final['val_mae_pct']:.2f}%"
    )
    print(f"  Best Val Total Loss      : {best_loss:.4f} (salvato in {best_path})")
    print(f"  Picco VRAM               : {torch.cuda.max_memory_allocated()/1e9:.2f} GB / 8.00 GB")
    print(f"  Grafico                  : {run_dir / 'curva_chess.png'}")
    print("=" * 78)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MiniChessFormer-2D (2D Relative Positional Bias + Lc0 Smolgen + SpatialPolicyHead 64x64)"
    )
    p.add_argument("--mode", choices=["train", "check_vram"], default="train")
    p.add_argument("--check_vram", action="store_true", help="Testa 1 solo batch B=256 forward+backward e termina")
    p.add_argument("--run_name", type=str, default="minichess_v2_r1")
    p.add_argument("--resume", type=str, default="", help="Run v2 da cui riprendere pesi/ottimizzatore (vuoto per scratch)")
    p.add_argument("--reset_opt", action="store_true", help="Ignora optimizer_state.pt quando si usa --resume")
    p.add_argument("--mistakes_prob", type=float, default=0.05)
    p.add_argument("--duration", type=int, default=2700, help="Durata training in secondi (default: 2700s = 45 min)")
    p.add_argument("--max_steps", type=int, default=0, help="Limite opzionale di optimizer step (0 = usa --duration)")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--grad_ckpt", action="store_true", help="Attiva activation checkpointing sui blocchi Transformer")
    p.add_argument("--no_compile", action="store_true", help="Disattiva torch.compile in training")
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--n_heads", type=int, default=12)
    p.add_argument("--d_ff", type=int, default=1152)
    p.add_argument("--ffn_type", choices=["relu2", "swiglu"], default="relu2")
    p.add_argument("--no_smolgen", action="store_true", help="Disattiva Smolgen dinamico")
    p.add_argument("--smolgen_per_sq", type=int, default=16)
    p.add_argument("--smolgen_bottleneck", type=int, default=128)
    p.add_argument("--smolgen_hidden", type=int, default=64)
    p.add_argument("--d_head_spatial", type=int, default=128)
    p.add_argument("--no_spatial_policy", action="store_true")
    p.add_argument("--muon_lr", type=float, default=0.01)
    p.add_argument("--adam_lr", type=float, default=1e-3)
    p.add_argument("--eval_every", type=int, default=300)
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    if args.check_vram or args.mode == "check_vram":
        run_check_vram(args)
    else:
        run_train(args)
