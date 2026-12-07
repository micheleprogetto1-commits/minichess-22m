import os
import gc
import math
import json
import time
import argparse
import webbrowser
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_chess"
RUNS_DIR = BASE_DIR / "runs"

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(BASE_DIR / ".inductor_cache"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
import chess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# 1. VOCABOLARIO ESATTO DELLE MOSSE UCI + CODIFICA SCACCHIERA CANONICA
# =============================================================================
FILES = "abcdefgh"
SEQ_LEN = 69       # 64 caselle + 4 arrocchi + 1 colonna en-passant
VOCAB_BOARD = 32   # 0..12 pezzi, 13..20 arrocchi, 21..29 en-passant
VALUE_BINS = 128

PIECE_WHITE = {"P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6,
               "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12}
PIECE_BLACK = {"p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6,
               "P": 7, "N": 8, "B": 9, "R": 10, "Q": 11, "K": 12}


def build_uci_vocab():
    moves = []
    for sq1 in range(64):
        r1, f1 = divmod(sq1, 8)
        for sq2 in range(64):
            if sq1 == sq2:
                continue
            r2, f2 = divmod(sq2, 8)
            dr, df = abs(r2 - r1), abs(f2 - f1)
            if dr == 0 or df == 0 or dr == df or (dr, df) in ((1, 2), (2, 1)):
                base = f"{FILES[f1]}{r1+1}{FILES[f2]}{r2+1}"
                moves.append(base)
                if ((r1 == 6 and r2 == 7) or (r1 == 1 and r2 == 0)) and df <= 1:
                    for promo in ("q", "r", "b", "n"):
                        moves.append(base + promo)
    uci_to_id = {m: i for i, m in enumerate(moves)}
    return moves, uci_to_id


ID_TO_UCI, UCI_TO_ID = build_uci_vocab()
NUM_MOVES = len(ID_TO_UCI)


def flip_uci(uci: str) -> str:
    return f"{uci[0]}{9 - int(uci[1])}{uci[2]}{9 - int(uci[3])}{uci[4:]}"


def cp_mate_to_winprob(cp, mate, is_white_turn: bool) -> float | None:
    if mate is not None:
        m = int(mate) if is_white_turn else -int(mate)
        return 1.0 if m > 0 else 0.0
    if cp is not None:
        c = float(cp) if is_white_turn else -float(cp)
        c = max(-4000.0, min(4000.0, c))
        return 1.0 / (1.0 + math.exp(-0.00368208 * c))
    return None


def encode_fen_fast(fen: str):
    """Codifica FEN in 69 token uint8 (prospettiva canonica: sempre tratto al Bianco)."""
    parts = fen.split()
    if len(parts) < 4:
        return None, True
    placement, side, castling, ep = parts[0], parts[1], parts[2], parts[3]
    is_white = (side == "w")
    pmap = PIECE_WHITE if is_white else PIECE_BLACK

    arr = np.zeros(SEQ_LEN, dtype=np.uint8)
    ranks = placement.split("/")
    if len(ranks) != 8:
        return None, is_white

    for fen_r, rank_str in enumerate(ranks):
        r = (7 - fen_r) if is_white else fen_r
        f = 0
        for ch in rank_str:
            if "1" <= ch <= "8":
                f += ord(ch) - 48
            else:
                v = pmap.get(ch)
                if v is None or f >= 8:
                    return None, is_white
                arr[r * 8 + f] = v
                f += 1
        if f != 8:
            return None, is_white

    if is_white:
        arr[64] = 14 if "K" in castling else 13
        arr[65] = 16 if "Q" in castling else 15
        arr[66] = 18 if "k" in castling else 17
        arr[67] = 20 if "q" in castling else 19
    else:
        arr[64] = 14 if "k" in castling else 13
        arr[65] = 16 if "q" in castling else 15
        arr[66] = 18 if "K" in castling else 17
        arr[67] = 20 if "Q" in castling else 19

    if ep != "-" and len(ep) >= 1 and "a" <= ep[0] <= "h":
        arr[68] = 21 + (ord(ep[0]) - 97)
    else:
        arr[68] = 29
    return arr, is_white


# =============================================================================
# 2. PREPARAZIONE DATASET STOCKFISH (Lichess/chess-position-evaluations)
# =============================================================================
RECORD_DTYPE = np.dtype([
    ("tokens", np.uint8, (SEQ_LEN,)),
    ("move_id", np.uint16),
    ("val_bin", np.uint8),
])


def prepare_chess_dataset(n_positions: int = 2_000_000, min_depth: int = 16, seed: int = 42):
    from datasets import load_dataset

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[PREP] Streaming Lichess/chess-position-evaluations (target={n_positions:,} posizioni uniche, depth>={min_depth})...")
    ds = load_dataset("Lichess/chess-position-evaluations", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=1)

    buf = np.empty(n_positions, dtype=RECORD_DTYPE)
    count = 0
    seen_rows = 0
    t0 = time.perf_counter()

    prev_fen = None
    best_depth = -1
    best_score = -1e18
    best_row = None

    def flush_best():
        nonlocal count
        if best_row is None or best_depth < min_depth:
            return
        fen_s, move_uci, cp, mate = best_row
        tokens, is_white = encode_fen_fast(fen_s)
        if tokens is None:
            return
        canon_uci = move_uci if is_white else flip_uci(move_uci)
        mid = UCI_TO_ID.get(canon_uci)
        if mid is None:
            return
        wp = cp_mate_to_winprob(cp, mate, is_white)
        if wp is None:
            return
        vbin = min(VALUE_BINS - 1, max(0, int(wp * VALUE_BINS)))
        buf["tokens"][count] = tokens
        buf["move_id"][count] = mid
        buf["val_bin"][count] = vbin
        count += 1
        if count % 250_000 == 0:
            dt = time.perf_counter() - t0
            print(f"  Posizioni uniche raccolte: {count:,}/{n_positions:,} ({count/dt:,.0f} pos/s | righe lette: {seen_rows:,})")

    for row in ds:
        seen_rows += 1
        fen = row.get("fen")
        line = row.get("line")
        depth = row.get("depth")
        if not fen or not line or depth is None:
            continue

        if fen != prev_fen:
            flush_best()
            if count >= n_positions:
                break
            prev_fen = fen
            best_depth = -1
            best_score = -1e18
            best_row = None

        depth_i = int(depth)
        if depth_i < best_depth:
            continue

        cp = row.get("cp")
        mate = row.get("mate")
        is_w = (" w " in fen)
        if mate is not None:
            m = int(mate) if is_w else -int(mate)
            score = (1_000_000 - abs(m)) if m > 0 else (-1_000_000 + abs(m))
        elif cp is not None:
            score = float(cp) if is_w else -float(cp)
        else:
            continue

        if depth_i > best_depth or score > best_score:
            first_move = line.split(" ", 1)[0].strip()
            if len(first_move) in (4, 5):
                best_depth = depth_i
                best_score = score
                best_row = (fen, first_move, cp, mate)

    if count < n_positions:
        flush_best()

    del ds
    gc.collect()

    buf = buf[:count]
    print(f"[PREP] Mescolamento casuale in-place di {count:,} posizioni uniche...")
    rng = np.random.default_rng(seed)
    rng.shuffle(buf)

    n_val = min(25_000, max(5_000, int(count * 0.01)))
    val_buf = buf[:n_val]
    train_buf = buf[n_val:]

    train_buf.tofile(DATA_DIR / "train.bin")
    val_buf.tofile(DATA_DIR / "val.bin")
    meta = {
        "train_positions": int(len(train_buf)),
        "val_positions": int(len(val_buf)),
        "min_depth": min_depth,
        "num_moves": NUM_MOVES,
        "value_bins": VALUE_BINS,
        "seq_len": SEQ_LEN,
    }
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("=" * 72)
    print(f"[PREP OK] Train: {len(train_buf):,} pos | Val: {len(val_buf):,} pos ({(DATA_DIR / 'train.bin').stat().st_size / 1e6:.1f} MB)")
    print(f"          Tempo: {(time.perf_counter() - t0)/60:.1f} min | Salvato in {DATA_DIR}")
    print("=" * 72)


# =============================================================================
# 3. ARCHITETTURA MINICHESS-22M (Transformer Bidirezionale Policy + Value)
# =============================================================================
class BidirectionalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class ReLU2MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)).square())


class ChessBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n1 = nn.RMSNorm(d_model)
        self.attn = BidirectionalSelfAttention(d_model, n_heads)
        self.n2 = nn.RMSNorm(d_model)
        self.mlp = ReLU2MLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class MiniChessTransformer(nn.Module):
    def __init__(self, d_model: int = 384, n_layers: int = 12, n_heads: int = 6, d_ff: int = 1536):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(VOCAB_BOARD, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        self.blocks = nn.ModuleList([ChessBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)

        self.pool_w = nn.Linear(d_model, 2, bias=False)
        self.policy_head = nn.Linear(d_model, NUM_MOVES, bias=False)
        self.value_head = nn.Linear(d_model, VALUE_BINS, bias=False)

        self.apply(self._init_weights)
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.proj.weight)
            nn.init.zeros_(blk.mlp.fc2.weight)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor):
        x = self.tok_emb(idx) + self.pos_emb
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        weights = F.softmax(self.pool_w(x).float(), dim=1).to(x.dtype)
        h_pol = (x * weights[:, :, 0:1]).sum(dim=1)
        h_val = (x * weights[:, :, 1:2]).sum(dim=1)
        return self.policy_head(h_pol).float(), self.value_head(h_val).float()


# =============================================================================
# 4. HL-GAUSS VALUE LOSS + VALUTAZIONE + TRAINING MUON WSD CON --RESUME
# =============================================================================
def build_hl_gauss_table(num_bins: int = VALUE_BINS, sigma_bins: float = 0.75, device: str = "cuda"):
    centers = torch.arange(num_bins, device=device, dtype=torch.float32)
    edges = torch.arange(num_bins + 1, device=device, dtype=torch.float32) - 0.5
    diff = (edges[None, :] - centers[:, None]) / (sigma_bins * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf(diff))
    probs = cdf[:, 1:] - cdf[:, :-1]
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return probs


@torch.no_grad()
def evaluate_chess(model, val_mm, hl_table, batch_size: int = 512):
    model.eval()
    n = len(val_mm)
    pol_loss_sum, val_loss_sum = 0.0, 0.0
    top1_ok, top3_ok, mae_sum, seen = 0, 0, 0.0, 0
    bin_vals = (torch.arange(VALUE_BINS, device="cuda", dtype=torch.float32) + 0.5) / VALUE_BINS

    for start in range(0, n, batch_size):
        chunk = val_mm[start : start + batch_size]
        x = torch.from_numpy(chunk["tokens"].copy()).to("cuda", dtype=torch.long)
        y_pol = torch.from_numpy(chunk["move_id"].copy()).to("cuda", dtype=torch.long)
        y_val = torch.from_numpy(chunk["val_bin"].copy()).to("cuda", dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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

    model.train()
    return {
        "pol_loss": pol_loss_sum / seen,
        "val_loss": val_loss_sum / seen,
        "total_loss": (pol_loss_sum + val_loss_sum) / seen,
        "top1_acc": 100.0 * top1_ok / seen,
        "top3_acc": 100.0 * top3_ok / seen,
        "val_mae_pct": 100.0 * mae_sum / seen,
    }


def save_chart(history, png_path: Path, title: str):
    if not history:
        return
    steps = [h["step"] for h in history]
    tr_l = [h["train_loss"] for h in history]
    pos_s = [h["pos_s"] / 1000.0 for h in history]
    ev = [h for h in history if "val_top1" in h]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(steps, tr_l, color="#2563eb", linewidth=1.6, label="Train Loss (Policy + Value)")
    if ev:
        ax1.plot([e["step"] for e in ev], [e["val_total"] for e in ev], color="#dc2626", marker="o", label=f"Val Loss (min={min(e['val_total'] for e in ev):.3f})")
    ax1.set_ylabel("Loss")
    ax1.set_title(title, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.25)

    ax2.plot(steps, pos_s, color="#059669", linewidth=1.5, label="Velocità (k pos/s)")
    if ev:
        ax2b = ax2.twinx()
        ax2b.plot([e["step"] for e in ev], [e["val_top1"] for e in ev], color="#d97706", marker="s", label=f"Val Top-1 Stockfish ({ev[-1]['val_top1']:.1f}%)")
        ax2b.set_ylabel("Top-1 Move Accuracy (%)", color="#d97706")
        ax2b.legend(loc="lower right")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("k posizioni/s", color="#059669")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(png_path, dpi=140)
    plt.close()


def run_check():
    print("[CHECK 1/2] Verifica codifica canonica FEN + simmetria Bianco/Nero...")
    rng = np.random.default_rng(7)
    for _ in range(50):
        b = chess.Board()
        for _ in range(int(rng.integers(5, 35))):
            if b.is_game_over():
                break
            ms = list(b.legal_moves)
            b.push(ms[int(rng.integers(0, len(ms)))])
        t1, w1 = encode_fen_fast(b.fen())
        assert t1 is not None and len(t1) == SEQ_LEN
        for m in b.legal_moves:
            u = m.uci() if w1 else flip_uci(m.uci())
            assert u in UCI_TO_ID, f"Mossa mancante nel vocabolario: {u}"
    print(f"  PASSATO (100% mosse legali mappate nei {NUM_MOVES} token UCI).")

    print("[CHECK 2/2] Overfit check su 1 batch (MiniChess-22M)...")
    model = MiniChessTransformer().to("cuda")
    hl = build_hl_gauss_table()
    x = torch.randint(0, 13, (64, SEQ_LEN), device="cuda")
    y_p = torch.randint(0, NUM_MOVES, (64,), device="cuda")
    y_v = torch.randint(0, VALUE_BINS, (64,), device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    for _ in range(60):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pl, vl = model(x)
            loss = F.cross_entropy(pl, y_p) + (-(hl[y_v] * F.log_softmax(vl, dim=-1)).sum(dim=-1)).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    print(f"  PASSATO (loss dopo 60 step = {loss.item():.4f} | VRAM = {torch.cuda.max_memory_allocated()/1e9:.2f} GB).")


def run_train(args):
    torch.manual_seed(42 if not args.resume else 1337)
    torch.cuda.manual_seed(42 if not args.resume else 1337)
    torch.set_float32_matmul_precision("high")

    train_path = DATA_DIR / "train.bin"
    val_path = DATA_DIR / "val.bin"
    if not train_path.exists():
        raise FileNotFoundError("Manca data_chess/train.bin. Lancia prima: python minichess.py --mode prep")

    train_mm = np.memmap(train_path, dtype=RECORD_DTYPE, mode="r")
    val_mm = np.memmap(val_path, dtype=RECORD_DTYPE, mode="r")
    n_train = len(train_mm)

    mistakes_path = DATA_DIR / "mistakes.bin"
    mistakes_mm = None
    if mistakes_path.exists() and mistakes_path.stat().st_size >= RECORD_DTYPE.itemsize and args.mistakes_prob > 0.0:
        mistakes_mm = np.memmap(mistakes_path, dtype=RECORD_DTYPE, mode="r")
        print(f"[DATA] Replay errori attivo: {len(mistakes_mm):,} blunder caricati da {mistakes_path.name} (mix={args.mistakes_prob*100:.1f}%)")

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = dict(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, d_ff=args.d_ff)
    if args.resume:
        resume_dir = RUNS_DIR / args.resume
        cfg_file = resume_dir / "config.json"
        if cfg_file.exists():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    model = MiniChessTransformer(**cfg).to("cuda")

    if args.resume:
        resume_dir = RUNS_DIR / args.resume
        ckpt = resume_dir / "best_model.safetensors"
        if not ckpt.exists():
            ckpt = resume_dir / "model.safetensors"
        if not ckpt.exists():
            raise FileNotFoundError(f"Nessun checkpoint trovato in {resume_dir}")
        model.load_state_dict(load_file(str(ckpt)))
        print(f"[RESUME] Caricati pesi da {ckpt} -> salvo la prosecuzione in runs/{args.run_name}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] MiniChess | Parametri={n_params/1e6:.2f}M | {cfg['n_layers']}L x {cfg['d_model']} | Train={n_train:,} pos | Val={len(val_mm):,} pos")

    muon_params, adam_decay, adam_nodecay = [], [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and name.startswith("blocks."):
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    optimizers = []
    if hasattr(torch.optim, "Muon") and muon_params:
        try:
            optimizers.append(
                torch.optim.Muon(
                    muon_params, lr=args.muon_lr, momentum=0.95,
                    weight_decay=0.01, adjust_lr_fn="match_rms_adamw",
                )
            )
        except Exception:
            optimizers.append(
                torch.optim.Muon(muon_params, lr=args.muon_lr, momentum=0.95, weight_decay=0.01)
            )
        print(f"[OPT] torch.optim.Muon ({len(muon_params)} matrici, lr={args.muon_lr}) + AdamW fused (lr={args.adam_lr})")
    else:
        adam_decay.extend(muon_params)
        print(f"[OPT] Fallback AdamW fused (lr={args.adam_lr})")

    optimizers.append(
        torch.optim.AdamW(
            [{"params": adam_decay, "weight_decay": 0.01}, {"params": adam_nodecay, "weight_decay": 0.0}],
            lr=args.adam_lr, betas=(0.9, 0.95), fused=True,
        )
    )
    base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    if args.resume:
        resume_dir = RUNS_DIR / args.resume
        opt_ckpt = resume_dir / "optimizer_state.pt"
        if args.reset_opt:
            print("[RESUME] Flag --reset_opt attivo: optimizer_state.pt ignorato, stato ottimizzatore reinizializzato.")
        elif opt_ckpt.exists():
            try:
                opt_payload = torch.load(str(opt_ckpt), map_location="cuda", weights_only=False)
                saved_states = opt_payload["optimizers"] if isinstance(opt_payload, dict) and "optimizers" in opt_payload else opt_payload
                if len(saved_states) == len(optimizers):
                    for opt, sd, blrs in zip(optimizers, saved_states, base_lrs):
                        opt.load_state_dict(sd)
                        for g, blr in zip(opt.param_groups, blrs):
                            g["lr"] = blr
                            if "initial_lr" in g:
                                g["initial_lr"] = blr
                    print(f"[RESUME] Caricato stato ottimizzatore da {opt_ckpt}")
                else:
                    print(f"[RESUME WARN] Numero ottimizzatori diverso ({len(saved_states)} vs {len(optimizers)}), stato ignorato.")
            except Exception as e:
                print(f"[RESUME WARN] Impossibile caricare {opt_ckpt} ({e}), stato ottimizzatore reinizializzato.")
        else:
            print(f"[RESUME] Nessun optimizer_state.pt in {resume_dir}, ottimizzatore inizializzato da zero.")

    hl_table = build_hl_gauss_table(VALUE_BINS, sigma_bins=0.75, device="cuda")

    w_chunk = train_mm[: args.batch_size]
    xw = torch.from_numpy(w_chunk["tokens"].copy()).to("cuda", dtype=torch.long)
    ypw = torch.from_numpy(w_chunk["move_id"].copy()).to("cuda", dtype=torch.long)
    yvw = torch.from_numpy(w_chunk["val_bin"].copy()).to("cuda", dtype=torch.long)
    try:
        print("[COMPILE] Compilazione torch.compile su RTX 5050...")
        c_model = torch.compile(model)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            plw, vlw = c_model(xw)
            lw = F.cross_entropy(plw, ypw) + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
        lw.backward()
    except Exception as e:
        print(f"[COMPILE WARN] Fallback eager BF16 ({e})")
        c_model = model
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            plw, vlw = c_model(xw)
            lw = F.cross_entropy(plw, ypw) + (-(hl_table[yvw] * F.log_softmax(vlw, dim=-1)).sum(dim=-1)).mean()
        lw.backward()

    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print(f"[TRAIN] Run='{args.run_name}' | Durata={args.duration}s ({args.duration/60:.1f} min) | BS={args.batch_size} x accum={args.grad_accum}")
    t0 = time.perf_counter()
    last_log = t0
    last_eval = t0
    step = 0
    pos_seen = 0
    if args.resume:
        cursor_file = RUNS_DIR / args.resume / "cursor.txt"
        if cursor_file.exists():
            cursor = int(cursor_file.read_text(encoding="utf-8").strip()) % n_train
        else:
            cursor = int(np.random.default_rng().integers(0, n_train))
    else:
        cursor = 0
    print(f"[DATA] Cursore avvio: {cursor:,} / {n_train:,}")
    best_loss = float("inf")
    history = []
    mix_rng = np.random.default_rng(1337)

    def save_opt_state(curr_step: int, curr_loss: float):
        torch.save(
            {
                "optimizers": [opt.state_dict() for opt in optimizers],
                "step": curr_step,
                "best_loss": float(curr_loss),
            },
            str(run_dir / "optimizer_state.pt"),
        )

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= args.duration:
            break

        prog = min(elapsed / args.duration, 1.0)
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
            if cursor + args.batch_size > n_train:
                cursor = 0
            chunk = train_mm[cursor : cursor + args.batch_size]
            cursor += args.batch_size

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
            rec = {"t": round(dt, 1), "step": step, "train_loss": round(loss_acc, 4), "pos_s": round(tps, 1)}

            if (now - last_eval >= args.eval_every) or step == 1:
                ev = evaluate_chess(model, val_mm, hl_table, batch_size=args.batch_size)
                rec["val_total"] = round(ev["total_loss"], 4)
                rec["val_top1"] = round(ev["top1_acc"], 2)
                rec["val_mae"] = round(ev["val_mae_pct"], 2)
                last_eval = now
                if ev["total_loss"] < best_loss:
                    best_loss = ev["total_loss"]
                    save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(run_dir / "best_model.safetensors"))
                    save_opt_state(step, best_loss)
                    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                    (run_dir / "cursor.txt").write_text(f"{cursor % n_train}\n", encoding="utf-8")
                print(
                    f"  t={dt:6.1f}s | step {step:5d} | tr {loss_acc:.3f} (p={pol_acc:.2f} v={val_acc:.2f}) | "
                    f"VAL loss={ev['total_loss']:.3f} top1={ev['top1_acc']:5.2f}% top3={ev['top3_acc']:5.2f}% mae={ev['val_mae_pct']:4.2f}% | "
                    f"grad {gn:.2f} | {tps/1000:4.1f}k pos/s | VRAM {vram:.2f} GB"
                )
            else:
                print(
                    f"  t={dt:6.1f}s | step {step:5d} | tr {loss_acc:.3f} (p={pol_acc:.2f} v={val_acc:.2f}) | "
                    f"grad {gn:.2f} | {tps/1000:4.1f}k pos/s | VRAM {vram:.2f} GB"
                )
            history.append(rec)
            last_log = now

    torch.cuda.synchronize()
    ev = evaluate_chess(model, val_mm, hl_table, batch_size=args.batch_size)
    save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(run_dir / "model.safetensors"))
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if ev["total_loss"] <= best_loss:
        best_loss = ev["total_loss"]
        save_file({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(run_dir / "best_model.safetensors"))
        save_opt_state(step, best_loss)
    elif not (run_dir / "optimizer_state.pt").exists():
        save_opt_state(step, ev["total_loss"])

    (run_dir / "cursor.txt").write_text(f"{cursor % n_train}\n", encoding="utf-8")
    history.append({"t": round(time.perf_counter() - t0, 1), "step": step, "train_loss": round(loss_acc, 4),
                    "pos_s": round(pos_seen / max(time.perf_counter() - t0, 1e-6), 1),
                    "val_total": round(ev["total_loss"], 4), "val_top1": round(ev["top1_acc"], 2)})
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_chart(history, run_dir / "curva_chess.png", f"MiniChess-22M [{args.run_name}] ({n_params/1e6:.1f}M | Muon WSD)")

    print("\n" + "=" * 76)
    print(f"TRAINING COMPLETATO [{args.run_name}] in {(time.perf_counter()-t0)/60:.1f} min")
    print(f"  Val Total Loss (min)     : {ev['total_loss']:.4f}  (best={best_loss:.4f})")
    print(f"  Val Top-1 Stockfish Move : {ev['top1_acc']:.2f}%  (Top-3: {ev['top3_acc']:.2f}%)")
    print(f"  Val Value MAE (WinProb)  : {ev['val_mae_pct']:.2f}%")
    print(f"  Posizioni viste totali   : {pos_seen/1e6:.2f}M ({pos_seen/n_train:.2f} epoche)")
    print(f"  Picco VRAM               : {torch.cuda.max_memory_allocated()/1e9:.2f} GB / 8.00 GB")
    print(f"  Grafico                  : {run_dir / 'curva_chess.png'}")
    print("=" * 76)


# =============================================================================
# 5. MOTORE DI GIOCO (Policy Masking + Alpha-Beta GPU Batched a 3-ply)
# =============================================================================
class MiniChessEngine:
    def __init__(self, run_name: str):
        run_dir = RUNS_DIR / run_name
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        self.model = MiniChessTransformer(**cfg).to("cuda")
        weights_file = run_dir / "best_model.safetensors"
        if not weights_file.exists():
            weights_file = run_dir / "model.safetensors"
        self.model.load_state_dict(load_file(str(weights_file)))
        self.model.eval()
        self.bin_vals = (torch.arange(VALUE_BINS, device="cuda", dtype=torch.float32) + 0.5) / VALUE_BINS

    @torch.no_grad()
    def eval_batch(self, fens: list[str]):
        arrs = np.stack([encode_fen_fast(f)[0] for f in fens])
        x = torch.from_numpy(arrs).to("cuda", dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_logits, v_logits = self.model(x)
        wp = (F.softmax(v_logits, dim=-1) * self.bin_vals[None, :]).sum(dim=-1).cpu().numpy()
        return p_logits.cpu().numpy(), wp

    def _ordered_moves(self, board: chess.Board, p_row: np.ndarray, top_k: int):
        is_w = (board.turn == chess.WHITE)
        scored = []
        for mv in board.legal_moves:
            u = mv.uci() if is_w else flip_uci(mv.uci())
            mid = UCI_TO_ID.get(u, -1)
            score = float(p_row[mid]) if mid >= 0 else -1e9
            is_tactical = board.is_capture(mv) or board.gives_check(mv)
            scored.append((score, is_tactical, mv))
        scored.sort(key=lambda t: t[0], reverse=True)
        chosen = [t[2] for t in scored[:top_k]]
        chosen_set = set(chosen)
        for _, is_tac, mv in scored[top_k : top_k + 8]:
            if is_tac and mv not in chosen_set:
                chosen.append(mv)
                chosen_set.add(mv)
        return chosen, scored

    def choose_move(self, board: chess.Board, depth: int = 3):
        t0 = time.perf_counter()
        legal = list(board.legal_moves)
        if not legal:
            return None, 0.5, 0.0

        for mv in legal:
            board.push(mv)
            if board.is_checkmate():
                board.pop()
                return mv, 1.0, (time.perf_counter() - t0) * 1000.0
            board.pop()

        p_root, wp_root = self.eval_batch([board.fen()])
        if depth <= 1:
            _, scored = self._ordered_moves(board, p_root[0], 1)
            return scored[0][2], float(wp_root[0]), (time.perf_counter() - t0) * 1000.0

        k1 = 10 if depth >= 3 else 16
        cand1, _ = self._ordered_moves(board, p_root[0], k1)
        fens1, idx1_valid = [], []
        scores1 = {}

        for mv1 in cand1:
            board.push(mv1)
            if board.is_game_over():
                res = board.outcome()
                scores1[mv1] = 0.5 if (res and res.winner is None) else 1.0
            else:
                fens1.append(board.fen())
                idx1_valid.append(mv1)
            board.pop()

        if not fens1:
            best_mv = max(scores1, key=scores1.get)
            return best_mv, scores1[best_mv], (time.perf_counter() - t0) * 1000.0

        p1_all, wp1_all = self.eval_batch(fens1)
        if depth == 2:
            for i, mv1 in enumerate(idx1_valid):
                scores1[mv1] = 1.0 - float(wp1_all[i])
            best_mv = max(scores1, key=scores1.get)
            return best_mv, scores1[best_mv], (time.perf_counter() - t0) * 1000.0

        k2 = 6
        fens2, meta2 = [], []
        for i, mv1 in enumerate(idx1_valid):
            board.push(mv1)
            cand2, _ = self._ordered_moves(board, p1_all[i], k2)
            for mv2 in cand2:
                board.push(mv2)
                if board.is_checkmate():
                    meta2.append((mv1, 0.0, None))
                elif board.is_game_over():
                    meta2.append((mv1, 0.5, None))
                else:
                    meta2.append((mv1, None, len(fens2)))
                    fens2.append(board.fen())
                board.pop()
            board.pop()

        wp2_all = self.eval_batch(fens2)[1] if fens2 else np.array([])
        per_mv1 = {mv1: [] for mv1 in idx1_valid}
        for mv1, term_val, fidx in meta2:
            val = term_val if term_val is not None else float(wp2_all[fidx])
            per_mv1[mv1].append(val)

        for mv1, vals in per_mv1.items():
            if vals:
                scores1[mv1] = min(vals)

        best_mv = max(scores1, key=scores1.get)
        return best_mv, scores1[best_mv], (time.perf_counter() - t0) * 1000.0


# =============================================================================
# 6. SCACCHIERA WEB INTERATTIVA LOCALE (100% offline, pronta per tuo fratello)
# =============================================================================
HTML_BOARD = """<!doctype html>
<html lang="it"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font-family:system-ui,sans-serif;background:#14161a;color:#eef;display:flex;gap:28px;justify-content:center;align-items:flex-start;padding:24px;margin:0}
#board{display:grid;grid-template-columns:repeat(8,70px);grid-template-rows:repeat(8,70px);border:4px solid #333;user-select:none;box-shadow:0 12px 35px rgba(0,0,0,.6)}
.sq{width:70px;height:70px;display:flex;align-items:center;justify-content:center;font-size:46px;cursor:pointer;position:relative}
.light{background:#f0d9b5;color:#111}.dark{background:#b58863;color:#111}
.sel{outline:4px solid #2563eb;outline-offset:-4px}.last{box-shadow:inset 0 0 0 4px rgba(250,204,21,.8)}
.hint::after{content:"";width:18px;height:18px;border-radius:50%;background:rgba(37,99,235,.55);position:absolute}
.panel{width:300px;background:#1e222a;padding:18px;border-radius:12px}
.bar-wrap{height:18px;background:#333;border-radius:9px;overflow:hidden;margin:10px 0}
#bar{height:100%;width:50%;background:#f8fafc;transition:width .25s}
button,select{width:100%;padding:10px;margin:6px 0;border-radius:8px;border:0;font-size:15px;cursor:pointer}
button{background:#2563eb;color:#fff;font-weight:600} select{background:#2a303c;color:#fff}
#status{margin:10px 0;font-size:15px;min-height:42px;color:#93c5fd}
#log{font-family:monospace;font-size:13px;max-height:240px;overflow:auto;background:#111419;padding:10px;border-radius:8px}
</style></head><body>
<div id="board"></div>
<div class="panel">
  <h2 style="margin:0 0 8px">__TITLE__</h2>
  <div>Valutazione Bianco: <b id="wp">50.0%</b></div>
  <div class="bar-wrap"><div id="bar"></div></div>
  <label>Forza motore:</label>
  <select id="depth"><option value="1">1-ply (Rete pura)</option><option value="2">2-ply GPU</option><option value="3" selected>3-ply Batched GPU (Massima forza)</option></select>
  <button onclick="newGame('w')">Nuova partita (Tu Bianco)</button>
  <button onclick="newGame('b')" style="background:#374151">Nuova partita (Tu Nero)</button>
  <div id="status">Tocca a te!</div>
  <div id="log"></div>
</div>
<script>
const P={P:'♙',N:'♘',B:'♗',R:'♖',Q:'♕',K:'♔',p:'♟',n:'♞',b:'♝',r:'♜',q:'♛',k:'♚'};
let state=null, sel=null, human='w';
async function api(path, body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});return r.json();}
function render(){
  const bd=document.getElementById('board'); bd.innerHTML='';
  const rows=state.fen.split(' ')[0].split('/');
  const grid=[];
  for(const row of rows){const arr=[];for(const c of row){if(c>='1'&&c<='8')for(let i=0;i<+c;i++)arr.push('');else arr.push(c);}grid.push(arr);}
  const rOrder=human==='w'?[0,1,2,3,4,5,6,7]:[7,6,5,4,3,2,1,0];
  const fOrder=human==='w'?[0,1,2,3,4,5,6,7]:[7,6,5,4,3,2,1,0];
  const hints=new Set(sel ? state.legal.filter(m=>m.startsWith(sel)).map(m=>m.slice(2,4)) : []);
  for(const r of rOrder){for(const f of fOrder){
    const sq='abcdefgh'[f]+(8-r), d=document.createElement('div');
    d.className='sq '+((r+f)%2?'dark':'light')+(sel===sq?' sel':'')+(hints.has(sq)?' hint':'')+(state.last&&(state.last.startsWith(sq)||state.last.slice(2,4)===sq)?' last':'');
    d.textContent=P[grid[r][f]]||'';
    d.onclick=()=>onClick(sq); bd.appendChild(d);
  }}
  document.getElementById('wp').textContent=(state.white_wp*100).toFixed(1)+'%';
  document.getElementById('bar').style.width=(state.white_wp*100).toFixed(1)+'%';
  document.getElementById('status').textContent=state.msg;
  document.getElementById('log').textContent=state.pgn;
}
async function onClick(sq){
  if(!state||state.over)return;
  if(sel){
    let mv=sel+sq;
    if(state.legal.includes(mv+'q')) mv+='q';
    if(state.legal.includes(mv)){
      sel=null; document.getElementById('status').textContent='MiniChess sta pensando...';
      state=await api('/move',{uci:mv,depth:+document.getElementById('depth').value});
      render(); return;
    }
  }
  sel = state.legal.some(m=>m.startsWith(sq)) ? sq : null;
  render();
}
async function newGame(col){human=col;sel=null;state=await api('/new',{color:col,depth:+document.getElementById('depth').value});render();}
newGame('w');
</script></body></html>"""


def run_web_play(run_name: str, port: int = 5050):
    engine = MiniChessEngine(run_name)
    html_page = HTML_BOARD.replace("__TITLE__", f"MiniChess-22M ({run_name})")
    game = {"board": chess.Board(), "last": "", "white_wp": 0.5, "moves": []}

    def make_state(msg: str):
        b = game["board"]
        over = b.is_game_over()
        if over:
            msg = f"Partita finita: {b.result()} ({b.outcome().termination.name})"
        return {
            "fen": b.fen(),
            "legal": [m.uci() for m in b.legal_moves],
            "last": game["last"],
            "white_wp": game["white_wp"],
            "over": over,
            "msg": msg,
            "pgn": " ".join(game["moves"]),
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html_page.encode("utf-8"))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            if self.path == "/new":
                game["board"] = chess.Board()
                game["last"] = ""
                game["moves"] = []
                game["white_wp"] = 0.5
                msg = "Tocca a te!"
                if body.get("color") == "b":
                    mv, wp, ms = engine.choose_move(game["board"], depth=int(body.get("depth", 3)))
                    game["moves"].append(game["board"].san(mv))
                    game["board"].push(mv)
                    game["last"] = mv.uci()
                    game["white_wp"] = wp
                    msg = f"AI ha giocato {mv.uci()} ({ms:.0f} ms)"
                resp = make_state(msg)
            elif self.path == "/move":
                b = game["board"]
                mv = chess.Move.from_uci(body["uci"])
                if mv in b.legal_moves:
                    game["moves"].append(b.san(mv))
                    b.push(mv)
                    game["last"] = mv.uci()
                msg = "Tocca a te!"
                if not b.is_game_over():
                    ai_turn_white = (b.turn == chess.WHITE)
                    ai_mv, wp, ms = engine.choose_move(b, depth=int(body.get("depth", 3)))
                    game["moves"].append(b.san(ai_mv))
                    b.push(ai_mv)
                    game["last"] = ai_mv.uci()
                    game["white_wp"] = wp if ai_turn_white else (1.0 - wp)
                    msg = f"AI: {ai_mv.uci()} in {ms:.0f} ms"
                resp = make_state(msg)
            else:
                resp = {}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    url = f"http://127.0.0.1:{port}"
    print(f"[PLAY] Scacchiera [{run_name}] attiva su {url} (premi Ctrl+C qui per chiudere)")
    webbrowser.open(url)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["check", "prep", "train", "play"], required=True)
    p.add_argument("--run_name", type=str, default="minichess_22m_r1")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--reset_opt", action="store_true", help="Ignora optimizer_state.pt quando si usa --resume")
    p.add_argument("--mistakes_prob", type=float, default=0.05, help="Quota di posizioni da mistakes.bin per batch (se presente)")
    p.add_argument("--n_positions", type=int, default=2_000_000)
    p.add_argument("--min_depth", type=int, default=16)
    p.add_argument("--duration", type=int, default=2700)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--n_heads", type=int, default=6)
    p.add_argument("--d_ff", type=int, default=1536)
    p.add_argument("--muon_lr", type=float, default=0.015)
    p.add_argument("--adam_lr", type=float, default=1e-3)
    p.add_argument("--eval_every", type=int, default=300)
    p.add_argument("--port", type=int, default=5050)
    args = p.parse_args()

    if args.mode == "check":
        run_check()
    elif args.mode == "prep":
        prepare_chess_dataset(n_positions=args.n_positions, min_depth=args.min_depth)
    elif args.mode == "train":
        run_train(args)
    else:
        run_web_play(args.run_name, port=args.port)