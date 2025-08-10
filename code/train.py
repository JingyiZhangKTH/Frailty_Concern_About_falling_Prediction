#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible training script for a hybrid multi-task model (FoF binary + Frailty 3-class).

Example:
    python train_multitask.py \
        --pa_xlsx path/to/fix_PA.xlsx \
        --nonseq_xlsx path/to/fix_nonseq.xlsx \
        --label_xlsx path/to/fix_label.xlsx \
        --test_size 0.30 \
        --batch_size 4 \
        --epochs 350 \
        --lr 3.5e-2 \
        --seed 42 \
        --outdir outputs/

Notes:
- Sequential features: first 50 columns are treated as sequence input.
- Static features: remaining columns, normalized to [0, 1].
- Task 1: FoF (binary classification).
- Task 2: Frailty (3-class classification).
- Cross-validation: 5 folds, best model is selected by (acc_task1 + acc_task2).
"""

from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class HybridModel(nn.Module):
    """
    Hybrid LSTM + attention with static (non-seq) features.
    - Task 1: binary classification (sigmoid).
    - Task 2: multi-class classification (softmax).
    """
    def __init__(self, input_size_seq: int = 48, hidden_size: int = 16,
                 num_layers: int = 1, output_size: int = 16, dropout_prob: float = 0.30):
        super().__init__()
        self.input_size = input_size_seq
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size

        self.lstm = nn.LSTM(self.input_size, self.hidden_size, self.num_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(self.hidden_size * 2, self.output_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.layer_norm = nn.LayerNorm(self.hidden_size * 2)

        parameter_size = 80
        self.softmax = nn.Softmax(dim=1)
        self.wsa = nn.Linear(parameter_size, parameter_size, bias=True)
        self.wsm = nn.Parameter(torch.empty(parameter_size, parameter_size), requires_grad=True)
        nn.init.xavier_normal_(self.wsm.data)
        self.wa = nn.Parameter(torch.empty(parameter_size, parameter_size), requires_grad=True)
        nn.init.xavier_normal_(self.wa.data)
        self.bwm = nn.Parameter(torch.empty(parameter_size,), requires_grad=True)
        nn.init.normal_(self.bwm, mean=0.0, std=0.01)

        self.task1_output_layer = nn.Linear(parameter_size, 1)
        self.task2_output_layer = nn.Linear(parameter_size, 3)

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor):
        """
        Forward pass.
        Args:
            x_seq: Sequential features, shape (B, 50) or (B, 1, 50).
            x_static: Static features, shape (B, S).
        Returns:
            task1_output: FoF probability.
            task2_output: Frailty probabilities.
            ala: Attention-like output for task 1.
            alm: Attention-like output for task 2.
        """
        if x_seq.dim() == 2:
            x_seq = x_seq.unsqueeze(1)
        output, _ = self.lstm(x_seq)
        output = self.layer_norm(output)
        output = output.squeeze(1)
        hl = torch.cat([output, x_static], dim=1)

        ala = torch.sigmoid(self.wsa(hl))
        va = ala * hl
        alm = torch.sigmoid(torch.matmul(hl, self.wsm) + torch.matmul(va, self.wa) + self.bwm)
        vm = alm * hl

        task1_output = torch.sigmoid(self.task1_output_layer(va))
        task2_output = torch.softmax(self.task2_output_layer(vm), dim=1)
        return task1_output, task2_output, ala, alm


class FocalLoss(nn.Module):
    """Focal loss for multi-class classification."""
    def __init__(self, alpha=None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            loss *= self.alpha[targets]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class BinaryFocalLoss(nn.Module):
    """Focal loss for binary classification."""
    def __init__(self, alpha: float = 0.5, gamma: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        inputs = inputs.clamp(min=eps, max=1.0 - eps)
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        loss = - self.alpha * (1 - pt) ** self.gamma * torch.log(pt)
        return loss.mean()


def load_data(pa_xlsx: str, nonseq_xlsx: str, label_xlsx: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess sequential, static, and label data."""
    pa_df = pd.read_excel(pa_xlsx)
    X_seq = pa_df.iloc[:, :48].T.values
    non_df = pd.read_excel(nonseq_xlsx)
    non_seq = non_df.iloc[:X_seq.shape[0], 1:49].values
    non_min, non_max = non_seq.min(0), non_seq.max(0)
    non_seq = (non_seq - non_min) / (non_max - non_min + 1e-12)
    lab = pd.read_excel(label_xlsx)
    y1 = lab.iloc[:X_seq.shape[0], 1].values.astype(int)
    y2 = lab.iloc[:X_seq.shape[0], 2].values.astype(int)
    X = np.column_stack([X_seq, non_seq])
    return X, y1, y2


def split_data(X: np.ndarray, y1: np.ndarray, y2: np.ndarray, test_size: float, seed: int):
    """Split into train and test sets."""
    return train_test_split(
        X, y1, y2, test_size=test_size, random_state=seed, stratify=y1
    )


def make_dataloader(X_seq: np.ndarray, X_static: np.ndarray,
                    y1: np.ndarray, y2: np.ndarray,
                    batch_size: int, device: torch.device) -> DataLoader:
    """Create a DataLoader for given data."""
    data = torch.tensor(X_seq, dtype=torch.float32, device=device)
    stat = torch.tensor(X_static, dtype=torch.float32, device=device)
    t1 = torch.tensor(y1, dtype=torch.float32, device=device).unsqueeze(1)
    t2 = torch.tensor(y2, dtype=torch.float32, device=device).unsqueeze(1)
    ds = TensorDataset(data, t1, t2, stat)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)


def evaluate_metrics(y_true, y_pred, average: str = "binary") -> Dict[str, float]:
    """Compute evaluation metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Info] Device: {device}")

    X, y1, y2 = load_data(args.pa_xlsx, args.nonseq_xlsx, args.label_xlsx)
    X_tr, X_te, y1_tr, y1_te, y2_tr, y2_te = split_data(X, y1, y2, args.test_size, args.seed)
    Xtr_seq, Xtr_static = X_tr[:, :50], X_tr[:, 50:]
    Xte_seq, Xte_static = X_te[:, :50], X_te[:, 50:]

    kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
    best_score, best_state = -1.0, None

    cls_w = compute_class_weight(class_weight="balanced", classes=np.unique(y2_tr), y=y2_tr)
    cls_w = torch.tensor(cls_w, dtype=torch.float32, device=device)

    for fold, (idx_tr, idx_va) in enumerate(kf.split(Xtr_seq), start=1):
        model = HybridModel().to(device)
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        criterion_t1 = BinaryFocalLoss(alpha=0.5, gamma=1.0)
        criterion_t2 = FocalLoss(alpha=cls_w, gamma=2.0)

        dl = make_dataloader(Xtr_seq[idx_tr], Xtr_static[idx_tr], y1_tr[idx_tr], y2_tr[idx_tr],
                             args.batch_size, device)
        model.train()
        for _ in range(args.epochs):
            for xb, yb1, yb2, xs in dl:
                p1, p2, _, _ = model(xb, xs)
                loss = criterion_t1(p1, yb1) + criterion_t2(p2, yb2.squeeze(1).long())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            xv = torch.tensor(Xtr_seq[idx_va], dtype=torch.float32, device=device)
            xs = torch.tensor(Xtr_static[idx_va], dtype=torch.float32, device=device)
            p1, p2, _, _ = model(xv, xs)
            y1_pred = (p1.cpu().numpy() > 0.5).astype(int).squeeze()
            y2_pred = torch.argmax(p2, dim=1).cpu().numpy()

        m1 = evaluate_metrics(y1_tr[idx_va], y1_pred, average="binary")
        m2 = evaluate_metrics(y2_tr[idx_va], y2_pred, average="weighted")
        score = m1["accuracy"] + m2["accuracy"]
        print(f"[Fold {fold}] Acc_t1={m1['accuracy']:.3f}  Acc_t2={m2['accuracy']:.3f}  Sum={score:.3f}")

        if score > best_score:
            best_score = score
            best_state = model.state_dict()

    model = HybridModel().to(device)
    model.load_state_dict(best_state)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion_t1 = BinaryFocalLoss(alpha=0.5, gamma=1.0)
    criterion_t2 = FocalLoss(alpha=cls_w, gamma=2.0)

    dl_full = make_dataloader(Xtr_seq, Xtr_static, y1_tr, y2_tr, args.batch_size, device)
    model.train()
    for _ in range(args.epochs):
        for xb, yb1, yb2, xs in dl_full:
            p1, p2, _, _ = model(xb, xs)
            loss = criterion_t1(p1, yb1) + criterion_t2(p2, yb2.squeeze(1).long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        xt = torch.tensor(Xte_seq, dtype=torch.float32, device=device)
        xs = torch.tensor(Xte_static, dtype=torch.float32, device=device)
        p1, p2, att1, att2 = model(xt, xs)
        y1_pred = (p1.cpu().numpy() > 0.5).astype(int).squeeze()
        y2_pred = torch.argmax(p2, dim=1).cpu().numpy()
        att1_np, att2_np = att1.cpu().numpy(), att2.cpu().numpy()

    metrics_t1 = evaluate_metrics(y1_te, y1_pred, average="binary")
    metrics_t2 = evaluate_metrics(y2_te, y2_pred, average="weighted")
    print("\n[TEST] Task1 FoF:", metrics_t1)
    print("[TEST] Task2 Frailty:", metrics_t2)
    print("\n[TEST] Task2 classification report:\n",
          classification_report(y2_te, y2_pred, digits=3))

    cm1 = confusion_matrix(y1_te, y1_pred)
    cm2 = confusion_matrix(y2_te, y2_pred)

    (outdir / "metrics_task1.json").write_text(json.dumps(metrics_t1, indent=2))
    (outdir / "metrics_task2.json").write_text(json.dumps(metrics_t2, indent=2))
    np.savetxt(outdir / "cm_task1.csv", cm1, fmt="%d", delimiter=",")
    np.savetxt(outdir / "cm_task2.csv", cm2, fmt="%d", delimiter=",")

    if args.save_attention:
        np.save(outdir / "attention_task1.npy", att1_np)
        np.save(outdir / "attention_task2.npy", att2_np)
        flat = pd.DataFrame({
            "attn_task1": att1_np.flatten(),
            "attn_task2": att2_np.flatten()
        })
        flat.to_csv(outdir / "attention_flat.csv", index=False)

    print(f"\nArtifacts saved to: {outdir.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hybrid multi-task learning for FoF & Frailty")
    p.add_argument("--pa_xlsx", required=True, help="Path to PA excel (fix_PA.xlsx)")
    p.add_argument("--nonseq_xlsx", required=True, help="Path to non-seq excel (fix_nonseq.xlsx)")
    p.add_argument("--label_xlsx", required=True, help="Path to label excel (fix_label.xlsx)")
    p.add_argument("--test_size", type=float, default=0.30)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=350)
    p.add_argument("--lr", type=float, default=3.5e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    p.add_argument("--outdir", type=str, default="outputs")
    p.add_argument("--save_attention", action="store_true", help="Save attention arrays")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    main(args)
