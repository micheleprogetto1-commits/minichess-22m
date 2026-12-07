import json
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from minichess import (
    DATA_DIR,
    ID_TO_UCI,
    NUM_MOVES,
    RECORD_DTYPE,
    RUNS_DIR,
    SEQ_LEN,
    UCI_TO_ID,
    VALUE_BINS,
    encode_fen_fast,
)
from minichess_loopres import MiniChessLoopRes

RUN_NAME = "minichess_22m_r5_loopres"

ID_TO_PIECE = {
    1: chess.Piece(chess.PAWN, chess.WHITE),
    2: chess.Piece(chess.KNIGHT, chess.WHITE),
    3: chess.Piece(chess.BISHOP, chess.WHITE),
    4: chess.Piece(chess.ROOK, chess.WHITE),
    5: chess.Piece(chess.QUEEN, chess.WHITE),
    6: chess.Piece(chess.KING, chess.WHITE),
    7: chess.Piece(chess.PAWN, chess.BLACK),
    8: chess.Piece(chess.KNIGHT, chess.BLACK),
    9: chess.Piece(chess.BISHOP, chess.BLACK),
    10: chess.Piece(chess.ROOK, chess.BLACK),
    11: chess.Piece(chess.QUEEN, chess.BLACK),
    12: chess.Piece(chess.KING, chess.BLACK),
}

SRC_LABELS = {
    0: "pre(0)",
    1: "L0B0(1)",
    2: "L0B1(2)",
    3: "L1B0(3)",
    4: "L1B1(4)",
}


def decode_tokens_to_board(tokens: np.ndarray) -> chess.Board:
    board = chess.Board(None)
    board.turn = chess.WHITE
    for sq in range(64):
        v = int(tokens[sq])
        if v != 0:
            board.set_piece_at(sq, ID_TO_PIECE[v])

    castling_bb = 0
    if int(tokens[64]) == 14:
        castling_bb |= chess.BB_H1
    if int(tokens[65]) == 16:
        castling_bb |= chess.BB_A1
    if int(tokens[66]) == 18:
        castling_bb |= chess.BB_H8
    if int(tokens[67]) == 20:
        castling_bb |= chess.BB_A8
    board.castling_rights = castling_bb

    ep_tok = int(tokens[68])
    if 21 <= ep_tok <= 28:
        board.ep_square = chess.square(ep_tok - 21, 5)
    else:
        board.ep_square = None
    return board


def load_model(run_dir: Path, device: torch.device):
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = MiniChessLoopRes(**cfg, grad_ckpt=False).to(device)
    ckpt = run_dir / "best_model.safetensors"
    if not ckpt.exists():
        ckpt = run_dir / "model.safetensors"
    sd = load_file(str(ckpt))
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, cfg, ckpt


@torch.no_grad()
def section_1_loopres(model: MiniChessLoopRes, val_mm: np.memmap, device: torch.device):
    print("=" * 84)
    print("1. STATO REALE DI LoopResAggregator (256 posizioni reali da val.bin)")
    print("=" * 84)

    # Parameter norms & biases
    lk = model.loop_keys.detach().float()
    lk_row_norms = lk.norm(dim=-1).cpu().numpy()
    print(f"model.loop_keys shape={tuple(lk.shape)} | Frobenius norm={lk.norm().item():.4f}")
    print(
        "  row L2 norms [0..4 active]: "
        + ", ".join(f"{SRC_LABELS.get(i, str(i))}={lk_row_norms[i]:.4f}" for i in range(5))
    )
    if len(lk_row_norms) > 5:
        print(
            f"  row L2 norms [5..{len(lk_row_norms)-1} unused]: "
            f"mean={lk_row_norms[5:].mean():.4f}, std={lk_row_norms[5:].std():.4f}"
        )

    agg_modules = [
        ("core_res[0]", model.core_res[0]),
        ("core_res[1]", model.core_res[1]),
        ("coda_res", model.coda_res),
    ]
    print("\nParametri per aggregatore:")
    for name, agg in agg_modules:
        cq_norm = agg.content_q.detach().float().norm().item()
        lq_norm = agg.loop_q.detach().float().norm().item()
        rb = agg.rel_bias.detach().float().cpu().numpy()
        rb_str = "[" + ", ".join(f"{v:+.4f}" for v in rb) + "]"
        print(
            f"  {name:11s} | ||content_q||={cq_norm:.4f} | ||loop_q||={lq_norm:.4f} | "
            f"rel_bias={rb_str} | final_bias={rb[-1]:+.4f}"
        )

    # Capture live softmax weights across 256 real positions
    call_records = []
    call_counts = {"core_res[0]": 0, "core_res[1]": 0, "coda_res": 0}
    hooks = []

    def make_hook(agg_name: str):
        def hook_fn(mod, inputs, output):
            sources, src_ids, loop_keys = inputs
            call_idx = call_counts[agg_name]
            call_counts[agg_name] += 1
            s_len = len(sources)
            if s_len == 1:
                call_records.append(
                    {
                        "name": f"{agg_name} (call {call_idx})",
                        "src_ids": list(src_ids),
                        "alpha_mean": np.array([1.0], dtype=np.float64),
                        "alpha_std": np.array([0.0], dtype=np.float64),
                        "content_mean": np.array([0.0], dtype=np.float64),
                        "loop_mean": np.array([0.0], dtype=np.float64),
                        "bias": np.array([0.0], dtype=np.float64),
                    }
                )
                return

            V = torch.stack(sources, dim=1)  # [B, S, T, D]
            k_content = mod.key_norm(V).float()
            content_logits = (
                torch.einsum("d,bstd->bst", mod.content_q.float(), k_content)
                * (mod.d_model ** -0.5)
            )
            lk_sel = torch.stack([loop_keys[i] for i in src_ids], dim=0).float()
            loop_logits = torch.matmul(lk_sel, mod.loop_q.float()) * (mod.d_loop ** -0.5)
            bias = mod.rel_bias[mod.max_sources - s_len :].float()
            logits = content_logits + loop_logits[None, :, None] + bias[None, :, None]
            alpha = F.softmax(logits, dim=1)  # [B, S, T]

            call_records.append(
                {
                    "name": f"{agg_name} (call {call_idx})",
                    "src_ids": list(src_ids),
                    "alpha_mean": alpha.float().mean(dim=(0, 2)).cpu().numpy(),
                    "alpha_std": alpha.float().std(dim=(0, 2)).cpu().numpy(),
                    "content_mean": content_logits.float().mean(dim=(0, 2)).cpu().numpy(),
                    "loop_mean": loop_logits.float().cpu().numpy(),
                    "bias": bias.float().cpu().numpy(),
                }
            )

        return hook_fn

    for name, agg in agg_modules:
        hooks.append(agg.register_forward_hook(make_hook(name)))

    x256 = torch.from_numpy(val_mm[:256]["tokens"].copy()).to(device, dtype=torch.long)
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x256)
    else:
        _ = model(x256)

    for h in hooks:
        h.remove()

    print("\nPesi softmax medi sulle sorgenti (media su B=256 posizioni x T=69 token):")
    for rec in call_records:
        labels = [SRC_LABELS.get(sid, f"s{sid}") for sid in rec["src_ids"]]
        weights_str = ", ".join(
            f"{lbl}={w*100:6.2f}% (±{s*100:4.2f}%)"
            for lbl, w, s in zip(labels, rec["alpha_mean"], rec["alpha_std"])
        )
        print(f"  {rec['name']:22s} -> {weights_str}")
        if len(rec["src_ids"]) > 1:
            c_str = ", ".join(f"{v:+.3f}" for v in rec["content_mean"])
            l_str = ", ".join(f"{v:+.3f}" for v in rec["loop_mean"])
            b_str = ", ".join(f"{v:+.3f}" for v in rec["bias"])
            print(f"     [logits breakdown] content=[{c_str}] | loop=[{l_str}] | bias=[{b_str}]")


@torch.no_grad()
def section_2_policy_heads(model: MiniChessLoopRes, val_mm: np.memmap, device: torch.device, n_samples: int = 5000):
    print("\n" + "=" * 84)
    print(f"2. CONTRIBUTO REALE SpatialPolicyHead vs old policy_head (primi {n_samples:,} record di val.bin)")
    print("=" * 84)

    n = min(n_samples, len(val_mm))
    bs = 512

    old_chunks = []
    spa_chunks = []
    tot_chunks = []
    targets = []

    captured = {}
    h_old = model.policy_head.register_forward_hook(
        lambda m, inp, out: captured.__setitem__("old", out.detach().float())
    )
    h_spa = None
    if model.spatial_policy is not None:
        h_spa = model.spatial_policy.register_forward_hook(
            lambda m, inp, out: captured.__setitem__("spa", out.detach().float())
        )

    for start in range(0, n, bs):
        chunk = val_mm[start : min(start + bs, n)]
        x = torch.from_numpy(chunk["tokens"].copy()).to(device, dtype=torch.long)
        y = torch.from_numpy(chunk["move_id"].copy()).to(device, dtype=torch.long)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_tot, _ = model(x)
        else:
            p_tot, _ = model(x)

        old_chunks.append(captured["old"].cpu())
        if h_spa is not None:
            spa_chunks.append(captured["spa"].cpu())
        tot_chunks.append(p_tot.detach().float().cpu())
        targets.append(y.cpu())

    h_old.remove()
    if h_spa is not None:
        h_spa.remove()

    old_all = torch.cat(old_chunks, dim=0)
    tot_all = torch.cat(tot_chunks, dim=0)
    y_all = torch.cat(targets, dim=0)
    spa_all = torch.cat(spa_chunks, dim=0) if spa_chunks else torch.zeros_like(old_all)

    def metrics(logits: torch.Tensor, y: torch.Tensor):
        std_global = logits.std().item()
        std_row_mean = logits.std(dim=-1).mean().item()
        max_abs = logits.abs().max().item()
        top3 = torch.topk(logits, k=3, dim=-1).indices
        top1 = 100.0 * (top3[:, 0] == y).float().mean().item()
        top3_acc = 100.0 * (top3 == y[:, None]).any(dim=-1).float().mean().item()
        ce = F.cross_entropy(logits, y).item()
        return std_global, std_row_mean, max_abs, top1, top3_acc, ce

    print(f"{'Testa':24s} | {'std(all)':>9s} | {'std(row)':>9s} | {'max_abs':>9s} | {'Top-1':>8s} | {'Top-3':>8s} | {'CE Loss':>8s}")
    print("-" * 84)
    for label, tensor in [
        ("ONLY old_policy_head", old_all),
        ("ONLY spatial_policy_head", spa_all),
        ("SUM old + spatial", tot_all),
    ]:
        sg, sr, ma, t1, t3, ce = metrics(tensor, y_all)
        print(f"{label:24s} | {sg:9.4f} | {sr:9.4f} | {ma:9.4f} | {t1:7.2f}% | {t3:7.2f}% | {ce:8.4f}")

    diff_check = (old_all + spa_all - tot_all).abs().max().item()
    print(f"  [verifica numerica max|old + spatial - model_out| = {diff_check:.2e}]")


@torch.no_grad()
def section_3_val_analysis(model: MiniChessLoopRes, val_mm: np.memmap, device: torch.device):
    print("\n" + "=" * 84)
    print(f"3. ANALISI DEL TAPPO Top-1 SU val.bin (tutti i {len(val_mm):,} record)")
    print("=" * 84)

    n = len(val_mm)

    # Sanity check decoder on first 100 positions
    roundtrip_ok = 0
    for i in range(min(100, n)):
        b = decode_tokens_to_board(val_mm[i]["tokens"])
        re_tok, _ = encode_fen_fast(b.fen())
        if re_tok is not None and np.array_equal(re_tok, val_mm[i]["tokens"]):
            roundtrip_ok += 1
    print(f"[DECODER CHECK] Roundtrip tokens->FEN->tokens su primi 100 record: {roundtrip_ok}/100")
    print(
        "[NOTA BIANCO vs NERO] val.bin usa codifica canonica (encode_fen_fast): tutte le posizioni\n"
        "  sono ruotate con tratto al Bianco e RECORD_DTYPE (69 uint8 + uint16 + uint8) NON salva\n"
        "  il flag is_white originale. Non è quindi possibile separare Bianco/Nero originali da val.bin.\n"
        "  Verifichiamo però se il target move_id è 100% legale sulla scacchiera canonica (un bug di\n"
        "  flip sul Nero produrrebbe ~50% di target illegali)."
    )

    # Run model inference on full val.bin
    bs = 512
    all_logits = np.empty((n, NUM_MOVES), dtype=np.float32)
    for start in range(0, n, bs):
        end = min(start + bs, n)
        x = torch.from_numpy(val_mm[start:end]["tokens"].copy()).to(device, dtype=torch.long)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_logits, _ = model(x)
        else:
            p_logits, _ = model(x)
        all_logits[start:end] = p_logits.detach().float().cpu().numpy()

    move_ids = val_mm["move_id"].astype(np.int64)
    tokens_all = val_mm["tokens"]

    unmasked_top1 = 0
    unmasked_top3 = 0
    masked_top1 = 0
    masked_top3 = 0
    unmasked_top1_illegal = 0
    target_legal_cnt = 0
    target_illegal_cnt = 0
    illegal_prob_mass_sum = 0.0
    legal_count_sum = 0

    samples = []

    for i in range(n):
        row = all_logits[i]
        target = int(move_ids[i])

        # Unmasked top-3
        u_top3 = np.argpartition(row, -3)[-3:]
        u_top3 = u_top3[np.argsort(row[u_top3])[::-1]]
        if u_top3[0] == target:
            unmasked_top1 += 1
        if target in u_top3:
            unmasked_top3 += 1

        # Reconstruct board & legal moves
        board = decode_tokens_to_board(tokens_all[i])
        legal_ids = [UCI_TO_ID[m.uci()] for m in board.legal_moves]
        legal_set = set(legal_ids)
        legal_count_sum += len(legal_ids)

        if target in legal_set:
            target_legal_cnt += 1
        else:
            target_illegal_cnt += 1

        if int(u_top3[0]) not in legal_set:
            unmasked_top1_illegal += 1

        # Softmax probabilities for illegal mass & sample printing
        row_shift = row - row.max()
        exp_row = np.exp(row_shift)
        probs = exp_row / exp_row.sum()
        legal_prob_mass = float(probs[legal_ids].sum()) if legal_ids else 0.0
        illegal_prob_mass_sum += (1.0 - legal_prob_mass)

        # Masked top-3
        if legal_ids:
            leg_arr = np.array(legal_ids, dtype=np.int64)
            leg_scores = row[leg_arr]
            k = min(3, len(leg_arr))
            m_idx = np.argpartition(leg_scores, -k)[-k:]
            m_idx = m_idx[np.argsort(leg_scores[m_idx])[::-1]]
            m_top3 = leg_arr[m_idx]
            if m_top3[0] == target:
                masked_top1 += 1
            if target in m_top3:
                masked_top3 += 1
        else:
            m_top3 = np.array([], dtype=np.int64)

        if i < 10:
            # Masked probs for top-3
            if legal_ids:
                leg_logits = row[leg_arr]
                leg_shift = leg_logits - leg_logits.max()
                leg_exp = np.exp(leg_shift)
                leg_probs = leg_exp / leg_exp.sum()
                m_top3_info = [
                    (ID_TO_UCI[int(leg_arr[j])], float(leg_probs[j]))
                    for j in m_idx
                ]
            else:
                m_top3_info = []
            u_top3_info = [
                (ID_TO_UCI[int(mid)], float(probs[int(mid)]), int(mid) in legal_set)
                for mid in u_top3
            ]
            samples.append(
                {
                    "idx": i,
                    "fen": board.fen(),
                    "target_uci": ID_TO_UCI[target],
                    "target_legal": target in legal_set,
                    "target_prob": float(probs[target]),
                    "n_legal": len(legal_ids),
                    "u_top3": u_top3_info,
                    "m_top3": m_top3_info,
                }
            )

    print(f"\nRisultati su val.bin (N={n:,}, media mosse legali/pos={legal_count_sum/n:.2f}):")
    print(f"  Target legale / illegale      : {target_legal_cnt:,} legali ({100*target_legal_cnt/n:.3f}%) | {target_illegal_cnt:,} illegali ({100*target_illegal_cnt/n:.3f}%)")
    print(f"  SENZA maschera -> Top-1       : {100*unmasked_top1/n:.2f}% | Top-3: {100*unmasked_top3/n:.2f}%")
    print(f"  CON maschera   -> Top-1       : {100*masked_top1/n:.2f}% | Top-3: {100*masked_top3/n:.2f}%")
    print(f"  Top-1 unmasked ILLEGALE       : {unmasked_top1_illegal:,}/{n:,} ({100*unmasked_top1_illegal/n:.2f}%)")
    print(f"  Massa probabilità su illegali : {100*illegal_prob_mass_sum/n:.2f}%")

    print("\n10 POSIZIONI CAMPIONE (val.bin[0..9], prospettiva canonica Bianco al tratto):")
    for s in samples:
        u_str = ", ".join(
            f"{uci} ({p*100:5.1f}% {'OK' if leg else 'ILL'})"
            for uci, p, leg in s["u_top3"]
        )
        m_str = ", ".join(f"{uci} ({p*100:5.1f}%)" for uci, p in s["m_top3"])
        hit = "HIT" if (s["m_top3"] and s["m_top3"][0][0] == s["target_uci"]) else "MISS"
        print(f"  [{s['idx']}] FEN: {s['fen']}")
        print(
            f"      Target: {s['target_uci']} ({'LEGAL' if s['target_legal'] else 'ILLEGAL'}, "
            f"p_raw={s['target_prob']*100:.1f}%, n_legal={s['n_legal']}) -> {hit}"
        )
        print(f"      Pred Top-3 (unmasked): {u_str}")
        print(f"      Pred Top-3 (masked)  : {m_str}")


def section_4_prep_info():
    print("\n" + "=" * 84)
    print("4. VERIFICA minichess.py --mode prep (30.000.000 posizioni, min_depth 16)")
    print("=" * 84)
    rec_bytes = RECORD_DTYPE.itemsize
    n_total = 30_000_000
    n_val = min(25_000, max(5_000, int(n_total * 0.01)))
    n_train = n_total - n_val
    total_bytes = n_total * rec_bytes
    train_bytes = n_train * rec_bytes
    val_bytes = n_val * rec_bytes

    print(f"  Dimensione record RECORD_DTYPE : {rec_bytes} byte (tokens={SEQ_LEN}B + move_id=2B + val_bin=1B)")
    print(f"  Totale 30M posizioni su disco  : {total_bytes / 1e9:.3f} GB ({total_bytes / (1024**3):.3f} GiB)")
    print(f"    - train.bin ({n_train:,} pos) : {train_bytes / 1e9:.3f} GB ({train_bytes / (1024**3):.3f} GiB)")
    print(f"    - val.bin   ({n_val:,} pos)    : {val_bytes / 1e6:.2f} MB")
    print("  Comando CLI esatto             : python minichess.py --mode prep --n_positions 30000000 --min_depth 16")
    print("  ATTENZIONE SOVRASCRITTURA      : minichess.py scrive direttamente in data_chess/train.bin,")
    print("                                   data_chess/val.bin e data_chess/meta.json (nessun flag --out_dir).")
    print("                                   Per NON corrompere/sovrascrivere i file esistenti, spostare o")
    print("                                   copiare prima data_chess/train.bin, val.bin, meta.json in una")
    print("                                   cartella di backup (es. data_chess_backup_12m) a training fermo.")


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = RUNS_DIR / RUN_NAME
    val_path = DATA_DIR / "val.bin"

    model, cfg, ckpt = load_model(run_dir, device)
    val_mm = np.memmap(val_path, dtype=RECORD_DTYPE, mode="r")

    print(f"[DIAGNOSE] Run={RUN_NAME} | Ckpt={ckpt.name} | Device={device} | val.bin={len(val_mm):,} record")
    print(f"[CONFIG]   {json.dumps(cfg)}")

    section_1_loopres(model, val_mm, device)
    section_2_policy_heads(model, val_mm, device, n_samples=5000)
    section_3_val_analysis(model, val_mm, device)
    section_4_prep_info()

    print(f"\n[DONE] Diagnostica completata in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
