"""
OOP refactor of your time‑aware single‑label sequence classifier (FIXED).
- Uses the prepared train loader (keeps sampler/SMOTE/undersample)
- Removes per‑batch thresholding; picks ONE global threshold on validation each epoch
- Logs and reuses best validation threshold for train metrics and final test
- Optional FocalLoss (default) or BCE+pos_weight (toggle in _use_class_weighted_loss)

Run:
  python train_oop_seq_classifier.py --file C:/path/to/creditcard.csv \
      --seq_len 10 --batch 32 --epochs 200 --resample none --dropout 0.2 \
      --weights_dir C:/yuxuan/FraudDetection/VLMFineTuning/trained_models
"""
from __future__ import annotations
import os
import argparse
import warnings
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.metrics import precision_recall_curve, average_precision_score

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Utils
# ──────────────────────────────────────────────────────────────────────────────

class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True):
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                self._scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = get_grad_norm_(parameters)
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            norm = None
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)

def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_grad_norm_(parameters, norm_type: float = 2.0):
    params = [p for p in parameters if p.grad is not None]
    if len(params) == 0:
        return torch.tensor(0.0)
    device = params[0].grad.device
    if norm_type == float('inf'):
        total = max(p.grad.detach().abs().max().to(device) for p in params)
        return total
    total = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in params]), norm_type)
    return total
@dataclass
class Config:
    file_path: str
    sequence_length: int = 10
    batch_size: int = 128
    resample_method: str = "none"  # "weighted" | "smote" | "undersample" | "none"
    splits: Tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dropout_p: float = 0.2
    weight_decay: float = 1e-5
    lr: float = 1e-4
    epochs: int = 1
    use_scheduler: bool = True
    early_stopping_patience: int = 100
    weights_dir: str = "."
    weights_name: str = "model_singlelogit_best.pth"
    target_precision: Optional[float] = None
    use_amp: bool = True

    @property
    def weights_path(self) -> str:
        return os.path.join(self.weights_dir, self.weights_name)


# ──────────────────────────────────────────────────────────────────────────────
# DataModule: CSV -> normalized sliding windows -> DataLoaders
# ──────────────────────────────────────────────────────────────────────────────
class DataModule:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._train_loader: Optional[DataLoader] = None
        self._val_loader: Optional[DataLoader] = None
        self._test_loader: Optional[DataLoader] = None
        self._n_features: Optional[int] = None
        self._y_train_orig: Optional[np.ndarray] = None

    # public API
    @property
    def n_features(self) -> int:
        assert self._n_features is not None
        return self._n_features

    @property
    def y_train_orig(self) -> np.ndarray:
        assert self._y_train_orig is not None
        return self._y_train_orig

    @property
    def train_loader(self) -> DataLoader:
        assert self._train_loader is not None
        return self._train_loader

    @property
    def val_loader(self) -> DataLoader:
        assert self._val_loader is not None
        return self._val_loader

    @property
    def test_loader(self) -> DataLoader:
        assert self._test_loader is not None
        return self._test_loader

    # helpers
    def _build_windows(self, feats: np.ndarray, labs: np.ndarray, L: int) -> Tuple[np.ndarray, np.ndarray]:
        if len(feats) < L:
            return (
                np.empty((0, feats.shape[1], L), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        X_list, y_list = [], []
        for i in range(0, len(feats) - L + 1):
            X_list.append(feats[i : i + L].T)  # (L, C) -> (C, L)
            y_list.append(labs[i + L - 1])
        X = np.stack(X_list).astype(np.float32) if X_list else np.empty((0, feats.shape[1], L), dtype=np.float32)
        y = np.array(y_list, dtype=np.int64) if y_list else np.empty((0,), dtype=np.int64)
        return X, y

    def _normalize_with_train_stats(self, tr_feats: np.ndarray, x: np.ndarray) -> np.ndarray:
        tr_min = tr_feats.min(axis=0)
        tr_max = tr_feats.max(axis=0)
        denom = (tr_max - tr_min)
        denom[denom == 0] = 1.0
        return (x - tr_min) / (denom + 1e-6)

    def _maybe_smote(self, X_tr: torch.Tensor, y_tr: torch.Tensor, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        try:
            from imblearn.over_sampling import SMOTE
        except Exception:
            return X_tr, y_tr
        if len(y_tr) == 0 or len(torch.unique(y_tr)) < 2:
            return X_tr, y_tr
        X_flat = X_tr.view(X_tr.shape[0], -1).numpy()
        y_flat = y_tr.numpy()
        smote = SMOTE(random_state=seed)
        X_res, y_res = smote.fit_resample(X_flat, y_flat)
        X_res = torch.tensor(X_res, dtype=torch.float32).view(-1, X_tr.shape[1], X_tr.shape[2])
        y_res = torch.tensor(y_res, dtype=torch.long)
        return X_res, y_res

    def prepare(self) -> None:
        cfg = self.cfg
        set_seed(cfg.seed)
        # Load
        try:
            data = pd.read_csv(cfg.file_path)
        except FileNotFoundError:
            N_ROWS = 2000
            data = pd.DataFrame(
                np.random.rand(N_ROWS, 31),
                columns=["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"],
            )
            data["Class"] = np.concatenate([np.zeros(N_ROWS - 50, dtype=int), np.ones(50, dtype=int)])

        if "Time" in data.columns:
            data = data.drop(columns=["Time"])  # keep temporal order by index
        features_np = data.drop(columns=["Class"], errors="ignore").values.astype(np.float32)
        labels_np = data["Class"].values.astype(np.int64)

        n_rows = len(features_np)
        if n_rows < cfg.sequence_length + 2:
            raise ValueError(f"Not enough rows ({n_rows}) for sequence_length={cfg.sequence_length}")

        tr_r, va_r, te_r = cfg.splits
        assert abs(tr_r + va_r + te_r - 1.0) < 1e-6, "splits must sum to 1.0"
        tr_end = int(n_rows * tr_r)
        va_end = tr_end + int(n_rows * va_r)

        tr_feats = features_np[:tr_end]
        feats_tr = self._normalize_with_train_stats(tr_feats, features_np[:tr_end])
        feats_va = self._normalize_with_train_stats(tr_feats, features_np[tr_end:va_end])
        feats_te = self._normalize_with_train_stats(tr_feats, features_np[va_end:])

        labs_tr = labels_np[:tr_end]
        labs_va = labels_np[tr_end:va_end]
        labs_te = labels_np[va_end:]

        X_tr_np, y_tr_np = self._build_windows(feats_tr, labs_tr, cfg.sequence_length)
        X_va_np, y_va_np = self._build_windows(feats_va, labs_va, cfg.sequence_length)
        X_te_np, y_te_np = self._build_windows(feats_te, labs_te, cfg.sequence_length)

        self._y_train_orig = y_tr_np.copy()

        X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
        y_tr = torch.tensor(y_tr_np, dtype=torch.long)
        X_va = torch.tensor(X_va_np, dtype=torch.float32)
        y_va = torch.tensor(y_va_np, dtype=torch.long)
        X_te = torch.tensor(X_te_np, dtype=torch.float32)
        y_te = torch.tensor(y_te_np, dtype=torch.long)

        # Resampling
        if cfg.resample_method == "weighted":
            class_counts = np.bincount(y_tr.numpy()) if len(y_tr) else np.array([1, 1])
            if len(class_counts) == 1:
                class_counts = np.array([class_counts[0], 1])
            weights = 1.0 / class_counts
            sample_weights = weights[y_tr.numpy()]
            sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
            train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=cfg.batch_size, sampler=sampler)
        elif cfg.resample_method == "smote":
            X_res, y_res = self._maybe_smote(X_tr, y_tr, cfg.seed)
            train_loader = DataLoader(TensorDataset(X_res, y_res), batch_size=cfg.batch_size, shuffle=True)
        elif cfg.resample_method == "undersample":
            if len(y_tr) == 0:
                train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)
            else:
                y_np = y_tr.numpy()
                pos_idx = np.where(y_np == 1)[0]
                neg_idx = np.where(y_np == 0)[0]
                if len(pos_idx) == 0 or len(neg_idx) == 0:
                    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)
                else:
                    m = min(len(pos_idx), len(neg_idx))
                    rng = np.random.RandomState(cfg.seed)
                    keep_idx = np.concatenate([rng.choice(pos_idx, m, replace=False), rng.choice(neg_idx, m, replace=False)])
                    X_under = X_tr[keep_idx]
                    y_under = y_tr[keep_idx]
                    train_loader = DataLoader(TensorDataset(X_under, y_under), batch_size=cfg.batch_size, shuffle=True)
        else:
            train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=cfg.batch_size, shuffle=True)

        val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=cfg.batch_size, shuffle=False)
        test_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=cfg.batch_size, shuffle=False)

        self._train_loader, self._val_loader, self._test_loader = train_loader, val_loader, test_loader
        self._n_features = features_np.shape[1]

    # Diagnostics
    @staticmethod
    def print_class_counts(name: str, loader: DataLoader) -> None:
        labels = loader.dataset.tensors[1]
        pos = int((labels == 1).sum().item())
        neg = int((labels == 0).sum().item())
        total = int(labels.numel())
        ratio = (pos / total) if total > 0 else 0.0
        print(f"{name}: total={total}, good(0)={neg}, bad(1)={pos}, pos_ratio={ratio:.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────
class SimpleResidual1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, use_ln: bool = True, p_drop: float = 0.1):
        super().__init__()
        self.use_ln = use_ln
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=padding, bias=True)
        self.dropout = nn.Dropout(p=p_drop)
        if use_ln:
            self.ln1 = nn.LayerNorm(out_ch)
            self.ln2 = nn.LayerNorm(out_ch)
        else:
            self.ln1 = nn.Identity()
            self.ln2 = nn.Identity()

        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False) if (in_ch != out_ch or stride != 1) else nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.relu(out)
        if self.use_ln:
            out = out.transpose(1, 2)
            out = self.ln1(out)
            out = out.transpose(1, 2)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.relu(out)
        if self.use_ln:
            out = out.transpose(1, 2)
            out = self.ln2(out)
            out = out.transpose(1, 2)
        out = self.dropout(out)
        out = out + identity
        return out


class SequenceClassifier(nn.Module):
    """Single-logit binary classifier (outputs one logit per sequence)."""
    def __init__(self, input_channel: int, sequence_length: int = 10, dropout_p: float = 0.0, pretrained_path: Optional[str] = None):
        super().__init__()
        self.feature_extractor_layers = nn.ModuleDict({
            "layer1": nn.Sequential(
                nn.Conv1d(input_channel, 64, kernel_size=5, stride=2, padding=2),
                nn.ReLU(),
            ),
            "layer2": SimpleResidual1D(64, 128, kernel_size=5, stride=2, padding=2, use_ln=True, p_drop=0.10),
            "layer3": SimpleResidual1D(128, 256, kernel_size=3, stride=1, padding=1, use_ln=True, p_drop=0.10),
        })

        if pretrained_path is not None and os.path.exists(pretrained_path):
            try:
                state_dict = torch.load(pretrained_path, map_location="cpu")
                if any(k.startswith("feature_extractor_layers.") for k in state_dict.keys()):
                    feat_dict = {k.replace("feature_extractor_layers.", ""): v for k, v in state_dict.items() if k.startswith("feature_extractor_layers.")}
                    self.feature_extractor_layers.load_state_dict(feat_dict, strict=False)
                else:
                    self.feature_extractor_layers.load_state_dict(state_dict, strict=False)
                print(f"Loaded pretrained weights from: {pretrained_path}")
            except Exception as e:
                print(f"WARNING: Failed to load pretrained weights ({pretrained_path}) -> {e}")

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p and dropout_p > 0.0 else nn.Identity()
        self.fc = nn.Linear(256, 1)

        # sanity: compute flatten size (for debug)
        with torch.no_grad():
            dummy = torch.randn(1, input_channel, sequence_length)
            x = self.feature_extractor_layers["layer1"](dummy)
            x = self.feature_extractor_layers["layer2"](x)
            x = self.feature_extractor_layers["layer3"](x)
            _ = self.flatten(self.global_avg_pool(x))
            print(f"DEBUG: Feature channels before head: {x.shape[1]}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor_layers["layer1"](x)
        x = self.feature_extractor_layers["layer2"](x)
        x = self.feature_extractor_layers["layer3"](x)
        x = self.global_avg_pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)
        return x.squeeze(1)

    def get_feature_extractor_state(self):
        return self.feature_extractor_layers.state_dict()


# ──────────────────────────────────────────────────────────────────────────────
# Losses
# ──────────────────────────────────────────────────────────────────────────────
class BinaryFocalLoss(nn.Module):
    """Stable binary focal loss on logits.
    alpha: float in [0,1] -> weight for positive class. (Common: 0.75 - 0.99)
    gamma: focusing parameter.
    """
    def __init__(self, alpha: float = 0.99, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        assert reduction in {"none", "mean", "sum"}
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets: {0,1} float
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)  # p_t
        at = self.alpha * targets + (1 - self.alpha) * (1 - targets)  # class weight
        loss = at * (1 - pt).pow(self.gamma) * bce
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ──────────────────────────────────────────────────────────────────────────────
# Trainer
# ──────────────────────────────────────────────────────────────────────────────
class Trainer:
    def __init__(self, cfg: Config, model: nn.Module, data: DataModule) -> None:
        self.cfg = cfg
        self.model = model.to(cfg.device)
        self.data = data
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.best_val_thresh = 0.5   # updated from validation each epoch
        self.best_val_ap = 0.0
        self.target_precision = 0.9 # set to a float like 0.90 to target precision

        self.scaler: Optional[NativeScalerWithGradNormCount] = None
        if self.cfg.use_amp and "cuda" in self.cfg.device:
            self.scaler = NativeScalerWithGradNormCount()
        os.makedirs(cfg.weights_dir, exist_ok=True)

        # Default: Focal. Switch to BCE with pos_weight by toggling _use_class_weighted_loss()
        y_tr = data.y_train_orig
        pos = int((y_tr == 1).sum())
        neg = int((y_tr == 0).sum())
        total = max(pos + neg, 1)
        pos_ratio = pos / total

        with torch.no_grad():
            prior = float(np.clip(pos/(pos+neg), 1e-6, 1-1e-6))
            self.model.fc.bias.fill_(np.log(prior/(1-prior)))

        if self._use_class_weighted_loss():
            pos_weight = torch.tensor([neg / max(pos, 1)], device=cfg.device, dtype=torch.float32)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            print(f"Using BCEWithLogitsLoss(pos_weight={pos_weight.item():.4f})")
        else:
            # alpha = float(1.0 - pos_ratio)
            alpha = max(0.99, 1.0 - pos_ratio)
            # alpha = 0.95  # cap to a stable default
            self.criterion = BinaryFocalLoss(alpha=alpha, gamma=1.5, reduction="mean")
            print(f"Using BinaryFocalLoss(alpha={alpha:.4f}, gamma=1.5)")
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="max", factor=0.5, patience=3)
            if cfg.use_scheduler
            else None
        )

    @staticmethod
    def _epoch_metrics(logits: np.ndarray, labels: np.ndarray, thresh: float = 0.5) -> Tuple[float, float, float, float, float]:
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = (probs >= thresh).astype(int)
        acc = accuracy_score(labels, preds)
        prec = precision_score(labels, preds, zero_division=0)
        rec = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        auroc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else float("nan")
        return acc, prec, rec, f1, auroc

    def _collect_logits_labels(self, loader: DataLoader):
        logits_list, labels_list = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.cfg.device)
                y = y.to(self.cfg.device).float()
                logits_list.append(self.model(x).detach().cpu().numpy())
                labels_list.append(y.detach().cpu().numpy())
        if not logits_list:
            return np.array([]), np.array([])
        logits = np.concatenate(logits_list)
        labels = np.concatenate(labels_list)
        return logits, labels

    def _run_epoch(self, epoch: int) -> Tuple[float, float, float, float]:
        device = self.cfg.device
        use_amp = bool(self.cfg.use_amp and (self.scaler is not None))
        accum_steps = max(int(getattr(self.cfg, "accum_steps", 1)), 1)
        clip_grad = getattr(self.cfg, "clip_grad", 1.0)

        self.model.train()
        scaler = self.scaler  # NativeScalerWithGradNormCount or None
        running_loss, n_total = 0.0, 0

        # zero **once** before accumulation loop
        self.optimizer.zero_grad(set_to_none=True)

        for step, (x, y) in enumerate(self.data.train_loader, start=1):
            x = x.to(device, non_blocking=True)
            yf = y.to(device, non_blocking=True).float()

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self.model(x)
                    loss = self.criterion(logits, yf) / accum_steps
            else:
                logits = self.model(x)
                loss = self.criterion(logits, yf) / accum_steps       

            update_now = (step % accum_steps == 0)

            if use_amp:
                # scaler handles backward; step only on boundaries
                _ = scaler(
                    loss,
                    self.optimizer,
                    clip_grad=(clip_grad if update_now else None),
                    parameters=self.model.parameters(),
                    create_graph=False,
                    update_grad=update_now,
                )
                if update_now:
                    # IMPORTANT: zero AFTER the optimizer step when using accumulation
                    self.optimizer.zero_grad(set_to_none=True)
            else:
                loss.backward()
                if update_now:
                    if clip_grad is not None:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

            # unscaled loss for logging
            running_loss += (loss.item() * accum_steps) * x.size(0)
            n_total += x.size(0)

        # Tail micro-batch: if we didn’t hit a boundary, finalize + zero
        if (step % accum_steps) != 0:
            if use_amp:
                scaler._scaler.step(self.optimizer)
                scaler._scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            else:
                if clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(n_total, 1)

        # threshold picked on TRAIN (your choice)
        train_logits, train_labels = self._collect_logits_labels(self.data.train_loader)
        if train_logits.size:
            self.best_val_thresh = float(self._pick_threshold(train_logits, train_labels))
            acc, prec, rec, f1, _ = self._epoch_metrics(train_logits, train_labels, self.best_val_thresh)
        else:
            acc = prec = rec = f1 = 0.0

        return train_loss, acc, prec, rec

    def _validate(self) -> Tuple[float, float, float, float, float, float, float]:
        self.model.eval()
        val_logits, val_labels = self._collect_logits_labels(self.data.val_loader)
        if not val_logits.size:
            return 0, 0, 0, 0, 0, 0, self.best_val_thresh        

        probs = 1.0 / (1.0 + np.exp(-val_logits))
        prec_curve, rec_curve, _ = precision_recall_curve(val_labels, probs)
        ap = average_precision_score(val_labels, probs)
        self.best_val_ap = float(ap)

        acc, prec, rec, f1, auroc = self._epoch_metrics(val_logits, val_labels, self.best_val_thresh)
        return acc, prec, rec, f1, auroc, ap, self.best_val_thresh

    def fit(self) -> None:
        print("Starting training…")
        for epoch in range(1, self.cfg.epochs + 1):
            train_loss, tr_acc, tr_prec, tr_rec = self._run_epoch(epoch)
            val_acc, val_prec, val_rec, val_f1, val_auroc, val_ap, thr = self._validate()

            print(
                f"Epoch {epoch}: Train Loss: {train_loss:.6f} | Train Acc: {tr_acc:.4f} Prec: {tr_prec:.4f} Rec: {tr_rec:.4f} || "
                f"Val Acc: {val_acc:.4f} Prec: {val_prec:.4f} Rec: {val_rec:.4f} F1: {val_f1:.4f} AUROC: {val_auroc:.4f} AP: {val_ap:.4f} Thr*: {thr:.4f}"
            )

            if self.scheduler is not None:
                # step on F1 (you can switch to AP if desired)
                self.scheduler.step(val_f1)

            if val_f1 > self.best_val_f1 + 1e-8:
                self.best_val_f1 = val_f1
                self.best_epoch = epoch
                torch.save(self.model.state_dict(), self.cfg.weights_path)
                print(f"Saved best model (by val F1) at epoch {epoch} (F1={val_f1:.4f}, Thr={thr:.4f}).")

            if epoch - self.best_epoch >= self.cfg.early_stopping_patience:
                print(
                    f"No improvement for {self.cfg.early_stopping_patience} epochs (best_epoch={self.best_epoch}, best_val_f1={self.best_val_f1:.4f}). Early stopping."
                )
                break
        print("Training complete.")

    def evaluate(self, loader: DataLoader, name: str = "TEST", threshold: Optional[float] = None) -> Tuple[float, float, float, float, float]:
        self.model.eval()
        logits, labels = self._collect_logits_labels(loader)
        if not logits.size:
            print(f"No {name} data available.")
            return float("nan"), 0.0, 0.0, 0.0, 0.0
        thr = self.best_val_thresh if (threshold is None) else float(threshold)
        acc, prec, rec, f1, auroc = self._epoch_metrics(logits, labels, thr)
        print(f"\n--- {name} Results (thr={thr:.4f}) ---")
        print(f"AUROC: {auroc:.4f}\nF1: {f1:.4f}\nAccuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}")
        return auroc, f1, acc, prec, rec
    
    def _use_class_weighted_loss(self) -> bool:
        """
        Return True to use BCE+pos_weight, False to prefer Focal.
        """
        return True
    
    def _pick_threshold(self, logits, labels):
        if isinstance(logits, torch.Tensor): logits = logits.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor): labels = labels.detach().cpu().numpy()
        logits = np.asarray(logits).reshape(-1)
        labels = np.asarray(labels).astype(int).reshape(-1)

        probs = 1.0 / (1.0 + np.exp(-logits))
        prec, rec, thr = precision_recall_curve(labels, probs)
        thr = np.concatenate(([probs.min() - 1e-8], thr))  # align sizes

        with np.errstate(divide='ignore', invalid='ignore'):
            f1 = (2 * prec * rec) / (prec + rec + 1e-12)
            f1[np.isnan(f1)] = 0.0

        target = self.cfg.target_precision
        if target is not None:
            idx = np.where(prec >= target)[0]
            i = int(idx[0]) if idx.size else int(np.argmax(f1))  # fallback
        else:
            i = int(np.argmax(f1))
        return float(thr[i])



# ──────────────────────────────────────────────────────────────────────────────
# CLI entry
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> Config:
    p = argparse.ArgumentParser()
    # Use raw string for Windows path to avoid escape issues in defaults
    p.add_argument("--file", dest="file_path", default=r"C:\\yuxuan\\FraudDetection\\VLMFineTuning\\creditcard.csv", type=str)
    p.add_argument("--seq_len", dest="sequence_length", type=int, default=5)
    p.add_argument("--batch", dest="batch_size", type=int, default=32)
    p.add_argument("--resample", dest="resample_method", type=str, default="weighted", choices=["weighted","smote","undersample","none"])
    p.add_argument("--epochs", dest="epochs", type=int, default=20)
    p.add_argument("--dropout", dest="dropout_p", type=float, default=0.2)
    p.add_argument("--wd", dest="weight_decay", type=float, default=1e-5)
    p.add_argument("--lr", dest="lr", type=float, default=1e-4)
    p.add_argument("--seed", dest="seed", type=int, default=42)
    p.add_argument("--weights_dir", dest="weights_dir", type=str, default=".")
    p.add_argument("--weights_name", dest="weights_name", type=str, default="model_singlelogit_best_weighted5.pth")
    args = p.parse_args()
    return Config(**vars(args))


def main(cfg: Config) -> None:
    dm = DataModule(cfg)
    dm.prepare()
    DataModule.print_class_counts("TRAIN", dm.train_loader)
    DataModule.print_class_counts("VAL", dm.val_loader)
    DataModule.print_class_counts("TEST", dm.test_loader)

    model = SequenceClassifier(input_channel=dm.n_features, sequence_length=cfg.sequence_length, dropout_p=cfg.dropout_p, pretrained_path=r"C:\yuxuan\FraudDetection\VLMFineTuning\model_singlelogit_best_weighted4.pth")
    trainer = Trainer(cfg, model, dm)
    trainer.fit()

    # Load best and evaluate
    if os.path.exists(cfg.weights_path):
        model.load_state_dict(torch.load(cfg.weights_path, map_location=cfg.device))
        print("Loaded best model for evaluation.")
    else:
        print("No saved model found; evaluating current model (un-saved).")
    # Use the learned best validation threshold for test, unless user passes --thr later
    trainer.evaluate(dm.test_loader, name="TEST", threshold=None)


if __name__ == "__main__":
    cfg = parse_args()
    set_seed(cfg.seed)
    main(cfg)
