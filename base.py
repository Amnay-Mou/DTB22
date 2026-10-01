#!/usr/bin/env python
"""
GNNNewPc.py

Main training script for the heterogeneous GNN bot-detection model.

Loads the processed TwiBot-22 graph (see the preprocessing/ scripts),
grid-searches over GNN hop length, trains the final model with
oversampling + focal/BCE loss, applies post-hoc probability calibration
(Platt / isotonic / temperature scaling), selects an operating threshold
on the validation set, and reports final test metrics.

Requires (under --base_dir):
    processed/processed_user/user_embs.npy
    processed/processed_tweet/tweet_embs.npy
    processed/user_labels.npy
    processed/user_tweet_edges.npy

Model architecture lives in Models106.py (HeteroRGCN).
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_curve, auc, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

# Verified working versions: torch 2.2.2+cu118, torch-geometric 2.6.1, scikit-learn 1.1.3
from Models106 import HeteroRGCN


# ------------------
# Optional losses
# ------------------
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.7, eps=1e-8):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)[:, 1]
        targets_f = targets.float()
        tp = (probs * targets_f).sum()
        fp = (probs * (1 - targets_f)).sum()
        fn = ((1 - probs) * targets_f).sum()
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1.0 - tversky


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 1.0, weight: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        logpt = logp.gather(1, targets.unsqueeze(1))
        pt = p.gather(1, targets.unsqueeze(1))
        focal = (1 - pt) ** self.gamma
        if self.weight is not None:
            w = self.weight[targets].unsqueeze(1)
            logpt = logpt * w
        loss = -focal * logpt
        return loss.mean()


# ------------------
# Data loader
# ------------------
def load_data(base_dir: str) -> HeteroData:
    u_np = np.load(os.path.join(base_dir, 'processed/processed_user/user_embs.npy'))
    t_np = np.load(os.path.join(base_dir, 'processed/processed_tweet/tweet_embs.npy'))
    labels = np.load(os.path.join(base_dir, 'processed/user_labels.npy')).astype(int)
    edges = np.load(os.path.join(base_dir, 'processed/user_tweet_edges.npy')).astype(int)
    src_all, dst_all = edges

    L = labels.shape[0]
    mask = src_all < L
    src = src_all[mask].astype(np.int64)
    dst = dst_all[mask].astype(np.int64)

    uniq = np.unique(dst)
    tmap = {old: new for new, old in enumerate(uniq)}
    dst = np.array([tmap[x] for x in dst], dtype=np.int64)

    data = HeteroData()
    data['user'].x = torch.tensor(u_np[:L], dtype=torch.float)
    data['user'].y = torch.tensor(labels, dtype=torch.long)
    data['tweet'].x = torch.tensor(t_np[uniq], dtype=torch.float)

    edge_idx = torch.stack([
        torch.from_numpy(src),
        torch.from_numpy(dst),
    ], dim=0).long()

    data[('user', 'tweets', 'tweet')].edge_index = edge_idx
    data[('tweet', 'rev_tweets', 'user')].edge_index = edge_idx.flip(0)

    return data


# ------------------
# Metrics util
# ------------------
def pr_auc_for_class(probs, true):
    P, R, _ = precision_recall_curve(true, probs)
    return auc(R, P)


# ------------------
# Temperature-scaling helper (grid search)
# ------------------
def _softmax_2d(a, axis=1):
    a = a - np.max(a, axis=axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)


def temperature_scale_logits(val_logits, val_y, test_logits):
    """
    Grid-search temperature T in [0.5,3.0] to minimize NLL on validation set.
    Returns (probs_val_scaled, probs_test_scaled, best_T).
    """
    if torch.is_tensor(val_logits):
        val_logits = val_logits.cpu().numpy()
    if torch.is_tensor(test_logits):
        test_logits = test_logits.cpu().numpy()
    val_y = np.array(val_y)

    best_T = 1.0
    best_nll = float('inf')
    eps = 1e-9
    for T in np.linspace(0.5, 3.0, 26):
        if val_logits.ndim == 2:
            scaled_val = _softmax_2d(val_logits / T, axis=1)[:, 1]
        else:
            scaled_val = 1.0 / (1.0 + np.exp(-val_logits / T))
        nll = -np.mean(val_y * np.log(scaled_val + eps) + (1.0 - val_y) * np.log(1 - scaled_val + eps))
        if nll < best_nll:
            best_nll = nll
            best_T = float(T)

    if val_logits.ndim == 2:
        probs_val = _softmax_2d(val_logits / best_T, axis=1)[:, 1]
        probs_test = _softmax_2d(test_logits / best_T, axis=1)[:, 1]
    else:
        probs_val = 1.0 / (1.0 + np.exp(-val_logits / best_T))
        probs_test = 1.0 / (1.0 + np.exp(-test_logits / best_T))
    return probs_val, probs_test, float(best_T)


# ------------------
# Inner training for grid-search of hop length
# ------------------
def train_and_validate(data: HeteroData, args, train_idx: np.ndarray, val_idx: np.ndarray, hop_length: int):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = HeteroRGCN(
        in_dim=data['user'].x.size(1),
        tweet_in_dim=data['tweet'].x.size(1),
        hidden_dim=args.hidden_dim,
        out_dim=2,
        num_layers=hop_length,
        dropout=args.dropout,
        use_residual=True,
        use_layernorm=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    y_tr = data['user'].y[train_idx].cpu().numpy()
    bw = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_tr)
    alpha = args.alpha
    w = torch.tensor(1.0 + alpha * (bw - 1.0), dtype=torch.float, device=device)

    if args.use_tversky:
        criterion = TverskyLoss(alpha=args.tversky_alpha, beta=args.tversky_beta)
    else:
        criterion = FocalLoss(gamma=args.gamma, weight=w)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()

    for epoch in range(1, args.gs_epochs + 1):
        model.train()
        idx = torch.tensor(train_idx, dtype=torch.long, device=device)
        y_all = data['user'].y.to(device)

        pos = idx[y_all[idx] == 1]
        neg = idx[y_all[idx] == 0]
        if pos.numel() == 0 or neg.numel() == 0:
            continue

        target_pos = min(args.oversample_target, int(pos.numel() * args.oversample_mult))
        target_pos = max(target_pos, 128)
        pos_sample = pos[torch.randint(0, pos.numel(), (target_pos,), device=device)]
        neg_sample = neg[torch.randint(0, neg.numel(), (target_pos,), device=device)]
        seeds = torch.cat([pos_sample, neg_sample], dim=0)

        num_neighbors = [args.num_neighbors] * hop_length
        loader = NeighborLoader(
            data,
            input_nodes=('user', seeds),
            num_neighbors={
                ('user', 'tweets', 'tweet'): num_neighbors,
                ('tweet', 'rev_tweets', 'user'): num_neighbors,
            },
            batch_size=args.batch_size,
            shuffle=True,
        )

        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x_dict, batch.edge_index_dict)
            B = batch.batch_size_dict['user']
            loss = criterion(logits[:B], batch['user'].y[:B])
            optimizer.zero_grad()
            loss.backward()
            if args.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            optimizer.step()

    avg_time = (time.time() - start) / max(1, args.gs_epochs)
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    model.eval()
    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)
        probs = F.softmax(logits[val_idx], dim=1)[:, 1].cpu().numpy()
        true = data['user'].y[val_idx].cpu().numpy()
        val_f1 = f1_score(true, (probs >= 0.5).astype(int))

    return val_f1, avg_time, peak_mem


# ------------------
# Diagnostics helpers
# ------------------
def diag_probs(name, probs, labels):
    print(f"[diag] {name} mean={probs.mean():.4f} median={np.median(probs):.4f} pos_prev={labels.mean():.4f}")
    print(f"       frac>=0.5: {(probs >= 0.5).mean():.4f}, frac>=0.3: {(probs >= 0.3).mean():.4f}, frac>=0.2: {(probs >= 0.2).mean():.4f}")


def logistic_baseline(ux, labels, train_idx, test_idx):
    try:
        clf = LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs')
        clf.fit(ux[train_idx], labels[train_idx])
        probs_lr = clf.predict_proba(ux[test_idx])[:, 1]
        pr = pr_auc_for_class(probs_lr, labels[test_idx])
        print(f"[diag] LogisticRegression baseline test PR-AUC: {pr:.4f}")
    except Exception as e:
        print("[diag] Logistic baseline failed:", e)


def tweet_overlap_check(data, train_idx, val_idx, test_idx):
    e = data[('user', 'tweets', 'tweet')].edge_index.cpu().numpy()
    users = e[0]
    tweets = e[1]
    train_mask = np.isin(users, train_idx)
    val_mask = np.isin(users, val_idx)
    test_mask = np.isin(users, test_idx)
    train_tweets = set(tweets[train_mask])
    val_tweets = set(tweets[val_mask])
    test_tweets = set(tweets[test_mask])
    print(f"[diag] tweet overlap: train∩val={len(train_tweets & val_tweets)}, train∩test={len(train_tweets & test_tweets)}, val∩test={len(val_tweets & test_tweets)}")


# ------------------
# Main run
# ------------------
def run(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = load_data(args.base_dir).to(device)

    labels = data['user'].y.cpu().numpy()
    print("Total class counts:", np.bincount(labels))
    all_idx = np.arange(len(labels))
    idx_tv, test_idx = train_test_split(all_idx, test_size=args.test_size, stratify=labels, random_state=args.seed)
    train_idx, val_idx = train_test_split(
        idx_tv,
        test_size=args.val_size / (1 - args.test_size),
        stratify=labels[idx_tv],
        random_state=args.seed,
    )
    print(f"Split sizes -> train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")
    print("Per-split counts: train", np.bincount(labels[train_idx]), "val", np.bincount(labels[val_idx]), "test", np.bincount(labels[test_idx]))

    # Grid search over hop lengths
    results = {}
    for depth in args.hop_search:
        print(f"\nGS: evaluating hop_length={depth}")
        val_f1, avg_t, peak_m = train_and_validate(data, args, train_idx, val_idx, hop_length=depth)
        results[depth] = {'val_f1': val_f1, 'time_sec': avg_t, 'mem_gb': peak_m}
        print(f"  -> val_f1={val_f1:.4f} time={avg_t:.2f}s mem={peak_m:.3f}GB")

    best_hops = max(results, key=lambda d: results[d]['val_f1'])
    print("\nGrid search results:", results)
    print("-> Best hop length:", best_hops, results[best_hops])

    args.hop_length = best_hops
    trainval_idx = np.concatenate([train_idx, val_idx])

    # Build final model
    model = HeteroRGCN(
        in_dim=data['user'].x.size(1),
        tweet_in_dim=data['tweet'].x.size(1),
        hidden_dim=args.hidden_dim,
        out_dim=2,
        num_layers=args.hop_length,
        dropout=args.dropout,
        use_residual=True,
        use_layernorm=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda_factory(warmup_epochs):
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(max(1, warmup_epochs))
            return 1.0
        return lr_lambda

    scheduler_warm = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda_factory(args.warmup_epochs))
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.cosine_T_max, eta_min=args.min_lr)
    plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=args.plateau_patience, factor=args.plateau_factor
    )

    # Pos-weight for BCE
    y_tv = data['user'].y[trainval_idx].cpu().numpy()
    pos_count = max(1, int((y_tv == 1).sum()))
    neg_count = max(1, int((y_tv == 0).sum()))
    base_pos_weight = float(neg_count) / float(pos_count)
    pos_weight = torch.tensor(min(base_pos_weight * args.pos_weight_scale, 50.0), dtype=torch.float, device=device)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def criterion(logits, targets):
        return bce(logits[:, 1], targets.float())

    best_path = os.path.join(args.base_dir, 'best_model.pt')
    os.makedirs(os.path.dirname(best_path) or '.', exist_ok=True)

    # Training loop with oversampling
    best_val = -float('inf')
    patience_cnt = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        idx_tensor = torch.tensor(trainval_idx, dtype=torch.long, device=device)
        y_tensor = data['user'].y.to(device)
        pos_idx = idx_tensor[y_tensor[idx_tensor] == 1]
        neg_idx = idx_tensor[y_tensor[idx_tensor] == 0]

        if pos_idx.numel() == 0 or neg_idx.numel() == 0:
            print("No positives or negatives in train+val - aborting")
            break

        pos_pool_size = min(args.oversample_target, int(pos_idx.numel() * args.oversample_mult))
        pos_pool_size = max(pos_pool_size, 512)
        neg_pool_size = max(int(pos_pool_size * 1.5), max(256, int(neg_idx.numel() // 10)))
        pos_pool = pos_idx[torch.randint(0, pos_idx.numel(), (pos_pool_size,), device=device)]
        neg_pool = neg_idx[torch.randint(0, neg_idx.numel(), (neg_pool_size,), device=device)]

        per_batch_pos = max(1, int(args.batch_size * args.per_batch_pos_frac))
        per_batch_neg = max(1, args.batch_size - per_batch_pos)

        seeds_list = []
        i_pos, i_neg = 0, 0
        while i_pos < pos_pool.size(0) or i_neg < neg_pool.size(0):
            p_take = min(per_batch_pos, pos_pool.size(0) - i_pos) if i_pos < pos_pool.size(0) else 0
            n_take = min(per_batch_neg, neg_pool.size(0) - i_neg) if i_neg < neg_pool.size(0) else 0
            if p_take + n_take == 0:
                break
            chunk = []
            if p_take > 0:
                chunk.append(pos_pool[i_pos:i_pos + p_take])
            if n_take > 0:
                chunk.append(neg_pool[i_neg:i_neg + n_take])
            seeds_list.append(torch.cat(chunk, dim=0))
            i_pos += p_take
            i_neg += n_take

        all_seeds = torch.cat(seeds_list, dim=0) if seeds_list else torch.cat([pos_pool, neg_pool], dim=0)

        num_neighbors_list = [args.num_neighbors] * args.hop_length
        loader = NeighborLoader(
            data,
            input_nodes=('user', all_seeds),
            num_neighbors={
                ('user', 'tweets', 'tweet'): num_neighbors_list,
                ('tweet', 'rev_tweets', 'user'): num_neighbors_list,
            },
            batch_size=args.batch_size,
            shuffle=True,
        )

        total_loss = 0.0
        scheduler_warm.step()

        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x_dict, batch.edge_index_dict)
            B = batch.batch_size_dict['user']
            loss = criterion(logits[:B], batch['user'].y[:B])
            optimizer.zero_grad()
            loss.backward()
            if args.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler_cosine.step()

        # Validation
        model.eval()
        with torch.no_grad():
            logits_val = model(data.x_dict, data.edge_index_dict)
            probs_val = F.softmax(logits_val[val_idx], dim=1)[:, 1].cpu().numpy()
            true_val = data['user'].y[val_idx].cpu().numpy()
            val_pr_auc = pr_auc_for_class(probs_val, true_val)
            val_f1_05 = f1_score(true_val, (probs_val >= 0.5).astype(int))
            val_f1_03 = f1_score(true_val, (probs_val >= 0.3).astype(int))

        plateau_scheduler.step(val_pr_auc)

        eps = 1e-6
        if val_pr_auc > best_val + eps:
            best_val = val_pr_auc
            patience_cnt = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'best_val': best_val,
                'epoch': epoch
            }, best_path)
        else:
            patience_cnt += 1

        lr = optimizer.param_groups[0]['lr']
        avg_loss = total_loss / max(1, len(loader))
        print(f"Epoch {epoch:03d} | avg_loss {avg_loss:.6f} | val_pr_auc {val_pr_auc:.4f} | val_f1@0.5 {val_f1_05:.4f} | val_f1@0.3 {val_f1_03:.4f} | lr {lr:.2e} | best_pr {best_val:.4f} | pat {patience_cnt}")

        if patience_cnt >= args.patience:
            print("Early stopping triggered")
            break

    # Load best model
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded best model (epoch {ckpt.get('epoch','?')}, best_val={ckpt.get('best_val',0):.4f})")
        else:
            model.load_state_dict(ckpt)
            print("Loaded raw state_dict checkpoint.")
    else:
        print("No checkpoint found; using final model state.")

    # ---------------------------
    # Calibration & threshold selection
    # ---------------------------
    model.eval()
    with torch.no_grad():
        logits_all = model(data.x_dict, data.edge_index_dict)
        logits_val_full = logits_all[val_idx]
        logits_test_full = logits_all[test_idx]
        true_val_only = data['user'].y[val_idx].cpu().numpy()
        true_test = data['user'].y[test_idx].cpu().numpy()

    probs_val_raw = F.softmax(logits_val_full, dim=1)[:, 1].cpu().numpy()
    probs_test_raw = F.softmax(logits_test_full, dim=1)[:, 1].cpu().numpy()

    probs_val_cal = probs_val_raw.copy()
    probs_test_cal = probs_test_raw.copy()
    chosen_T = None

    # NOTE: this comparison previously used 'Platt' (capital P), which never
    # matched the lowercase 'platt' choice from argparse, so Platt calibration
    # silently never ran. Fixed to lowercase 'platt' to match the CLI choice.
    if args.calibrate_method == 'platt' and np.unique(true_val_only).size > 1:
        logits_val_np = logits_val_full[:, 1].cpu().numpy()   # class-1 logit only
        calibrator = LogisticRegression(penalty=None, max_iter=1000)
        calibrator.fit(logits_val_np.reshape(-1, 1), true_val_only)
        probs_val_cal = calibrator.predict_proba(logits_val_np.reshape(-1, 1))[:, 1]
        logits_test_np = logits_test_full[:, 1].cpu().numpy()   # class-1 logit only
        probs_test_cal = calibrator.predict_proba(logits_test_np.reshape(-1, 1))[:, 1]
        print("[calib] Platt calibration trained on raw logits (no regularisation).")

    elif args.calibrate_method == 'isotonic' and np.unique(true_val_only).size > 1:
        ir = IsotonicRegression(out_of_bounds='clip')
        ir.fit(probs_val_raw, true_val_only)
        probs_val_cal = ir.transform(probs_val_raw)
        probs_test_cal = ir.transform(probs_test_raw)
        print("[calib] Isotonic calibration trained.")

    elif args.calibrate_method == 'temp' and np.unique(true_val_only).size > 1:
        probs_val_cal, probs_test_cal, chosen_T = temperature_scale_logits(
            logits_val_full.cpu().numpy(), true_val_only, logits_test_full.cpu().numpy()
        )
        print(f"[calib] Temperature scaling applied (T={chosen_T:.4f}).")

    else:
        print("[calib] No calibration applied (method none or insufficient classes).")

    # Threshold selection on calibrated val probs
    P_v, R_v, T_v = precision_recall_curve(true_val_only, probs_val_cal)
    F1s_v = 2 * P_v * R_v / (P_v + R_v + 1e-12)
    if F1s_v.size:
        best_i_v = int(np.nanargmax(F1s_v))
        thr_v = float(T_v[best_i_v]) if best_i_v < len(T_v) else 0.5
        K = min(10, F1s_v.size)
        idxs = np.argsort(F1s_v)[-K:]
        cand = idxs[F1s_v[idxs] >= 0.90 * F1s_v[best_i_v]]
        if cand.size:
            best_cand = int(cand[np.argmax(R_v[cand])])
            best_thr_val = float(T_v[best_cand]) if best_cand < len(T_v) else thr_v
        else:
            best_thr_val = thr_v
    else:
        best_thr_val = 0.5

    best_thr_val = float(np.clip(best_thr_val, 0.1, args.max_allowed_thr))
    if best_thr_val > 0.95:
        print(f"High threshold detected ({best_thr_val:.3f}), lowering to 0.6 to recover recall.")
        best_thr_val = 0.6

    print(f"Selected validation threshold (on CALIBRATED val probs): {best_thr_val:.4f} (val best F1 {np.max(F1s_v) if F1s_v.size else 0.0:.4f})")

    # Diagnostics & baselines
    print("\n--- Diagnostics (prob distributions and baselines) ---")
    diag_probs("val_raw", probs_val_raw, true_val_only)
    diag_probs("val_cal", probs_val_cal, true_val_only)
    diag_probs("test_raw", probs_test_raw, true_test)
    diag_probs("test_cal", probs_test_cal, true_test)

    try:
        ux = data['user'].x.cpu().numpy()
        logistic_baseline(ux, labels, train_idx, test_idx)
    except Exception as e:
        print("[diag] logistic baseline error:", e)

    tweet_overlap_check(data, train_idx, val_idx, test_idx)
    print("--- end diagnostics ---\n")

    # ---------------------------
    # FINAL TEST EVALUATION
    # ---------------------------
    pr_auc_test = pr_auc_for_class(probs_test_cal, true_test)
    preds_best = (probs_test_cal >= best_thr_val).astype(int)

    precision_best = precision_score(true_test, preds_best, zero_division=0)
    recall_best = recall_score(true_test, preds_best, zero_division=0)
    f1_best = f1_score(true_test, preds_best, zero_division=0)
    acc_best = accuracy_score(true_test, preds_best)
    cm_best = confusion_matrix(true_test, preds_best)

    print("\n================ FINAL TEST RESULTS ================")
    print(f"PR-AUC:      {pr_auc_test:.6f}")
    print(f"Threshold:   {best_thr_val:.6f}")
    print(f"Precision:   {precision_best:.6f}")
    print(f"Recall:      {recall_best:.6f}")
    print(f"F1-score:    {f1_best:.6f}")
    print(f"Accuracy:    {acc_best:.6f}")
    print("Confusion matrix:")
    print(cm_best)
    print("====================================================\n")

    # Machine-readable output for the sweep script
    print(f"METRIC_PR_AUC={pr_auc_test:.6f}")
    print(f"METRIC_BEST_THR={best_thr_val:.6f}")
    print(f"METRIC_F1={f1_best:.6f}")
    print(f"METRIC_PRECISION={precision_best:.6f}")
    print(f"METRIC_RECALL={recall_best:.6f}")
    print(f"METRIC_ACCURACY={acc_best:.6f}")
    print(f"METRIC_TEMPERATURE={chosen_T:.6f}" if chosen_T is not None else "METRIC_TEMPERATURE=None")

    for thr in [best_thr_val, 0.5, 0.4, 0.3, 0.2]:
        preds = (probs_test_cal >= thr).astype(int)
        cm = confusion_matrix(true_test, preds)
        print(f"\nThreshold {thr:.3f}")
        print("Confusion matrix:\n", cm)
        print(classification_report(true_test, preds, digits=4, zero_division=0))
        print(f"P {precision_score(true_test, preds, zero_division=0):.4f} R {recall_score(true_test, preds, zero_division=0):.4f} F1 {f1_score(true_test, preds, zero_division=0):.4f}")


# ------------------
# CLI
# ------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_neighbors', type=int, default=30, help='Neighbors per hop (base)')
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--gs_epochs', type=int, default=6, help='Epochs per hop-length in grid search')
    parser.add_argument('--test_size', type=float, default=0.15)
    parser.add_argument('--val_size', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gamma', type=float, default=1.0, help='FocalLoss gamma')
    parser.add_argument('--alpha', type=float, default=1.5, help='class-weight scale (aggressiveness)')
    parser.add_argument('--hop_search', nargs='+', type=int, default=[2, 3], help='hop lengths to grid-search')
    parser.add_argument('--patience', type=int, default=80, help='early stopping patience on val_pr_auc')
    parser.add_argument('--cosine_T_max', type=int, default=50, help='T_max for CosineAnnealingLR')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum LR for cosine scheduler')
    parser.add_argument('--plateau_patience', type=int, default=30, help='ReduceLROnPlateau patience')
    parser.add_argument('--plateau_factor', type=float, default=0.5, help='ReduceLROnPlateau factor')
    parser.add_argument('--oversample_target', type=int, default=5000, help='max positive samples per epoch')
    parser.add_argument('--oversample_mult', type=float, default=3.0, help='multiplier for pos oversample')
    parser.add_argument('--clip_grad_norm', type=float, default=1.0)
    parser.add_argument('--use_tversky', action='store_true')
    parser.add_argument('--tversky_alpha', type=float, default=0.5)
    parser.add_argument('--tversky_beta', type=float, default=0.7)
    parser.add_argument('--max_allowed_thr', type=float, default=0.95)
    parser.add_argument('--warmup_epochs', type=int, default=8)
    parser.add_argument('--temp_value', type=float, default=3.0)
    parser.add_argument('--pos_weight_scale', type=float, default=2.0, help='Multiplier applied to base pos weight (BCE pos_weight)')
    parser.add_argument('--per_batch_pos_frac', type=float, default=0.28, help='Target fraction of positives inside each mini-batch')
    parser.add_argument('--calibrate_method', type=str, default='platt', choices=['none', 'platt', 'isotonic', 'temp'], help='Calibration method to apply')
    args = parser.parse_args()

    run(args)
