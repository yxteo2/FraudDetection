#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OOP PaDiM-1D for time-series anomaly detection (credit-card example)

Run:
  python padim_oop_1d.py --file creditcard.csv --seq_len 10 --batch 64 \
      --feat_keep 100 --weights_path C:/path/to/model_singlelogit_99.pth
"""
from __future__ import annotations
import os
import argparse
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    precision_score, recall_score,
)
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
from sklearn.metrics import precision_recall_curve


# ───────────────────────────────────────────────────────────────────────────────
# Utils & Config
# ───────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Config:
    file_path: str
    weights_path: Optional[str] = None       # optional pretrained classifier feature weights
    sequence_length: int = 10
    batch_size: int = 64
    feat_keep: int = 100                     # number of channels to keep for PaDiM
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42


# ───────────────────────────────────────────────────────────────────────────────
# Data Module
# ───────────────────────────────────────────────────────────────────────────────

class DataModule:
    """CSV -> normalized sliding windows -> train(normal-only)/val/test loaders (+ good/bad splits)."""
    EXPECTED_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]  # 29 channels

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._train_loader: Optional[DataLoader] = None
        self._val_loader: Optional[DataLoader] = None
        self._test_loader: Optional[DataLoader] = None
        self._val_good_loader: Optional[DataLoader] = None
        self._val_bad_loader: Optional[DataLoader] = None
        self._test_good_loader: Optional[DataLoader] = None
        self._test_bad_loader: Optional[DataLoader] = None
        self._n_features: Optional[int] = None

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

    @property
    def val_good_loader(self) -> DataLoader:
        assert self._val_good_loader is not None
        return self._val_good_loader

    @property
    def val_bad_loader(self) -> DataLoader:
        assert self._val_bad_loader is not None
        return self._val_bad_loader

    @property
    def test_good_loader(self) -> DataLoader:
        assert self._test_good_loader is not None
        return self._test_good_loader

    @property
    def test_bad_loader(self) -> DataLoader:
        assert self._test_bad_loader is not None
        return self._test_bad_loader

    @property
    def n_features(self) -> int:
        assert self._n_features is not None
        return self._n_features

    @staticmethod
    def _build_windows(x: np.ndarray, y: np.ndarray, L: int) -> Tuple[np.ndarray, np.ndarray]:
        if len(x) < L:
            return np.empty((0, x.shape[1], L), np.float32), np.empty((0,), np.int64)
        seqs, labs = [], []
        for i in range(len(x) - L + 1):
            seqs.append(x[i:i+L].T)              # (L,C) -> (C,L)
            labs.append(y[i+L-1])
        return np.stack(seqs).astype(np.float32), np.array(labs, dtype=np.int64)

    def prepare(self) -> None:
        set_seed(self.cfg.seed)
        # Load
        try:
            df = pd.read_csv(self.cfg.file_path)
        except FileNotFoundError:
            # fallback synthetic
            N = 2000
            df = pd.DataFrame(
                np.random.rand(N, 31),
                columns=["Time"]+[f"V{i}" for i in range(1,29)]+["Amount","Class"]
            )
            df["Class"] = np.concatenate([np.zeros(N-50, dtype=int), np.ones(50, dtype=int)])

        if "Class" not in df.columns:
            raise ValueError("CSV must contain 'Class' column (0=Normal, 1=Anomaly).")

        # Drop Time if present, enforce 29 expected features
        if "Time" in df.columns:
            df = df.drop(columns=["Time"])
        present = [c for c in self.EXPECTED_FEATURES if c in df.columns]
        missing = [c for c in self.EXPECTED_FEATURES if c not in df.columns]
        if missing:
            print(f"WARNING: Missing expected features (ignored): {missing}")
        if not present:
            raise ValueError("None of the expected feature columns (V1..V28, Amount) were found.")
        df = df[present + ["Class"]]
        print(f"Using {len(present)} feature columns: {present}")

        x_all = df.drop(columns=["Class"]).values.astype(np.float32)
        y_all = df["Class"].values.astype(np.int64)
        self._n_features = x_all.shape[1]

        L = self.cfg.sequence_length
        if len(x_all) < L + 2:
            raise ValueError(f"Not enough rows ({len(x_all)}) for sequence_length={L}")

        # Row-level stratified split
        idx = np.arange(len(x_all))
        idx_tr, idx_te, y_tr_row, y_te_row = train_test_split(
            idx, y_all, test_size=0.1, stratify=y_all, random_state=self.cfg.seed
        )
        idx_tr, idx_va, y_tr_row, y_va_row = train_test_split(
            idx_tr, y_tr_row, test_size=(0.1/0.9), stratify=y_tr_row, random_state=self.cfg.seed
        )

        # Normalize with train stats only
        tr_min = x_all[idx_tr].min(axis=0)
        tr_max = x_all[idx_tr].max(axis=0)
        denom = (tr_max - tr_min)
        denom[denom == 0] = 1.0
        norm = lambda z: (z - tr_min) / (denom + 1e-6)

        x_tr = norm(x_all[idx_tr]); y_tr = y_all[idx_tr]
        x_va = norm(x_all[idx_va]); y_va = y_all[idx_va]
        x_te = norm(x_all[idx_te]); y_te = y_all[idx_te]

        # Build windows per split
        Xtr, Ytr = self._build_windows(x_tr, y_tr, L)
        Xva, Yva = self._build_windows(x_va, y_va, L)
        Xte, Yte = self._build_windows(x_te, y_te, L)

        # PaDiM fits only on NORMAL sequences (train)
        idx_norm = np.where(Ytr == 0)[0]
        Xtr_norm = Xtr[idx_norm]
        Ytr_norm = Ytr[idx_norm]
        idx_norm_bad = np.where(Ytr == 1)[0]
        Xtr_bad = Xtr[idx_norm_bad]
        Ytr_bad = Ytr[idx_norm_bad]

        print(f"Total sequences for PaDiM TRAINING: {len(Xtr_norm)} (ALL NORMAL)")
        print(f"in_channels (to model) = {self._n_features}  (expected 29 if using the pretrained checkpoint)")

        if Xtr_bad.size > 0:
            Xva = np.concatenate([Xva, Xtr], axis=0)
            Yva = np.concatenate([Yva, Ytr], axis=0)
            # optional shuffle to mix them in
            rng = np.random.RandomState(self.cfg.seed)
            perm = rng.permutation(len(Yva))
            Xva, Yva = Xva[perm], Yva[perm]
            print(f"Appended {len(Ytr_bad)} TRAIN bad windows into VALIDATION (new val size={len(Yva)})")
        else:
            print("No bad windows found in TRAIN split to append to VALIDATION.")

        # Build VAL good/bad subsets
        idx_bad_val  = np.where(Yva == 1)[0]
        idx_good_val = np.where(Yva == 0)[0]
        Xva_bad,  Yva_bad  = Xva[idx_bad_val],  Yva[idx_bad_val]
        Xva_good, Yva_good = Xva[idx_good_val], Yva[idx_good_val]
        print(f"Validation composition: total={len(Yva)}, bad={len(Yva_bad)}, good={len(Yva_good)}")

        # Build TEST good/bad subsets
        idx_bad_test  = np.where(Yte == 1)[0]
        idx_good_test = np.where(Yte == 0)[0]
        Xte_bad,  Yte_bad  = Xte[idx_bad_test],  Yte[idx_bad_test]
        Xte_good, Yte_good = Xte[idx_good_test], Yte[idx_good_test]
        print(f"Test composition: total={len(Yte)}, bad={len(Yte_bad)}, good={len(Yte_good)}")

        pin = (self.cfg.device == "cuda")
        self._train_loader     = DataLoader(TensorDataset(torch.tensor(Xtr_norm)), batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)
        self._train_bad_loader  = DataLoader(TensorDataset(torch.tensor(Xtr_bad), torch.tensor(Ytr_bad)), batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)

        self._val_loader       = DataLoader(TensorDataset(torch.tensor(Xva),      torch.tensor(Yva)),      batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)
        self._val_good_loader  = DataLoader(TensorDataset(torch.tensor(Xva_good), torch.tensor(Yva_good)), batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)
        self._val_bad_loader   = DataLoader(TensorDataset(torch.tensor(Xva_bad),  torch.tensor(Yva_bad)),  batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)

        self._test_loader      = DataLoader(TensorDataset(torch.tensor(Xte),      torch.tensor(Yte)),      batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)
        self._test_good_loader = DataLoader(TensorDataset(torch.tensor(Xte_good), torch.tensor(Yte_good)), batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)
        self._test_bad_loader  = DataLoader(TensorDataset(torch.tensor(Xte_bad),  torch.tensor(Yte_bad)),  batch_size=self.cfg.batch_size, shuffle=False, pin_memory=pin)


# ───────────────────────────────────────────────────────────────────────────────
# PaDiM Model (Feature extractor + Gaussian statistics)
# ───────────────────────────────────────────────────────────────────────────────

class SimpleResidual1D(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, use_ln=True, drop_p=0.10):
        super().__init__()
        self.use_ln = use_ln
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, s, p, bias=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, 1, p, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(drop_p)
        self.ln1 = nn.LayerNorm(out_ch) if use_ln else nn.Identity()
        self.ln2 = nn.LayerNorm(out_ch) if use_ln else nn.Identity()
        self.skip = nn.Conv1d(in_ch, out_ch, 1, s, bias=False) if (in_ch != out_ch or s != 1) else nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        y = self.conv1(x)
        y = self.act(y)
        if self.use_ln:
            y = self.ln1(y.transpose(1,2)).transpose(1,2)
        y = self.drop(y)
        y = self.conv2(y)
        y = self.act(y)
        if self.use_ln:
            y = self.ln2(y.transpose(1,2)).transpose(1,2)
        y = self.drop(y)
        return y + identity


class Padim1DFeatureExtractor(nn.Module):
    """1D CNN backbone; can partially load classifier features (optional)."""
    def __init__(self, in_ch: int, layers: List[str], weights_path: Optional[str] = None):
        super().__init__()
        self.layers = layers
        self.layers_module = nn.ModuleDict({
            "layer1": nn.Sequential(nn.Conv1d(in_ch, 64, kernel_size=5, stride=2, padding=2), nn.ReLU()),
            "layer2": SimpleResidual1D(64, 128, k=5, s=2, p=2, use_ln=True),
            "layer3": SimpleResidual1D(128, 256, k=3, s=1, p=1, use_ln=True),
        })
        self._out_ch = {"layer1": 64, "layer2": 128, "layer3": 256}
        if weights_path and os.path.exists(weights_path):
            try:
                sd = torch.load(weights_path, map_location="cpu")
                clean = {}
                for k, v in sd.items():
                    if k.startswith("feature_extractor_layers."):
                        clean[k.replace("feature_extractor_layers.", "")] = v
                    elif k.startswith("layers_module."):
                        clean[k.replace("layers_module.", "")] = v
                self.layers_module.load_state_dict(clean, strict=False)
                for p in self.layers_module.parameters():
                    p.requires_grad = False
                print(f"Loaded & froze pretrained feature layers from: {weights_path}")
            except Exception as e:
                print(f"WARNING: Failed to load weights: {e}")

    @property
    def out_channels(self) -> List[int]:
        return [self._out_ch[l] for l in self.layers]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats: Dict[str, torch.Tensor] = {}
        x = self.layers_module["layer1"](x)
        if "layer1" in self.layers: feats["layer1"] = x
        x = self.layers_module["layer2"](x)
        if "layer2" in self.layers: feats["layer2"] = x
        x = self.layers_module["layer3"](x)
        if "layer3" in self.layers: feats["layer3"] = x
        return feats


class MultiVariateGaussian(nn.Module):
    """Holds per-position mean/covariance and inverse covariance."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.empty(0))           # (L, d)
        self.register_buffer("covariance", torch.empty(0))     # (L, d, d)
        self.register_buffer("inv_covariance", torch.empty(0)) # (L, d, d)

    @staticmethod
    def mean_of(features: torch.Tensor) -> torch.Tensor:
        return features.mean(dim=0)

    @staticmethod
    def cov_of(features: torch.Tensor) -> torch.Tensor:
        X = features - features.mean(dim=0, keepdim=True)
        N = max(X.shape[0] - 1, 1)
        return (X.t() @ X) / N

    @staticmethod
    def invert_all(covs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        L, d, _ = covs.shape
        eye = torch.eye(d, device=covs.device).unsqueeze(0).expand(L, d, d)
        return torch.linalg.pinv(covs + eps * eye)


def mahalanobis_per_position(emb: torch.Tensor, mean: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
    """
    emb:  (N, L, d)
    mean: (L, d)
    inv:  (L, d, d)
    returns: (N, L) distances
    """
    delta = emb - mean.unsqueeze(0)     # (N,L,d)
    delta = delta.unsqueeze(-2)         # (N,L,1,d)
    m = delta @ inv_cov.unsqueeze(0) @ delta.transpose(-2, -1)  # (N,L,1,1)
    m = m.clamp_min(0)
    return torch.sqrt(m.squeeze(-1).squeeze(-1))                # (N,L)


class PadimModel1D(nn.Module):
    """PaDiM 1D wrapper: feature extractor + channel selection + Mahalanobis."""
    def __init__(self, in_ch: int, layers: List[str], feat_keep: int, weights_path: Optional[str] = None, seed: int = 42):
        super().__init__()
        self.feat_extractor = Padim1DFeatureExtractor(in_ch, layers, weights_path=weights_path).eval()
        total_ch = sum(self.feat_extractor.out_channels)
        if feat_keep > total_ch:
            raise ValueError(f"feat_keep={feat_keep} > total available channels={total_ch}")
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(total_ch, generator=g)[:feat_keep]
        self.register_buffer("idx", idx)
        self.gauss = MultiVariateGaussian()
        self.layers = layers
        self.feat_keep = feat_keep
        self.is_fitted = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        If not fitted → returns embeddings (N,L,d_selected).
        If fitted → returns Mahalanobis scores (N,L).
        """
        feats = self.feat_extractor(x)                     # dict of (N,C_i,L_i)
        emb = self._make_embedding(feats)                  # (N, sum(C_i), L_out)
        emb = emb[:, self.idx, :]                          # channel select
        emb = emb.permute(0, 2, 1).contiguous()            # (N, L_out, d_selected)
        if not self.is_fitted:
            return emb
        return mahalanobis_per_position(emb, self.gauss.mean, self.gauss.inv_covariance)

    def _make_embedding(self, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        # concatenate along channels after resizing to same temporal length
        keys = self.layers
        base = feats[keys[0]]
        out_L = base.shape[-1]
        cat = [base]
        for k in keys[1:]:
            f = feats[k]
            f = F.interpolate(f, size=out_L, mode="linear", align_corners=False)
            cat.append(f)
        return torch.cat(cat, dim=1)  # (N, sum(C_i), L_out)

    @torch.no_grad()
    def fit_gaussian(self, train_loader: DataLoader, device: str) -> None:
        self.to(device).eval()
        embs = []
        for (x,) in tqdm(train_loader, desc="Collecting features"):
            emb = self.forward(x.to(device))  # (N, L, d)
            embs.append(emb.cpu())
        E = torch.cat(embs, dim=0).to(torch.float64)  # (N_total, L, d)

        N, L, d = E.shape
        mean = E.mean(dim=0)                          # (L, d)

        Ec = E - mean.unsqueeze(0)                    # (N, L, d)
        # batched covariance: (L, d, d)
        # move N to the end, then bmm
        Ec_t = Ec.transpose(0,1)                      # (L, N, d)
        cov = (Ec_t.transpose(1,2) @ Ec_t) / max(N-1,1)   # (L, d, d)

        # shrinkage
        tr = cov.diagonal(dim1=1, dim2=2).sum(-1, keepdim=True) / d      # (L,1)
        I = torch.eye(d, dtype=cov.dtype).unsqueeze(0).to(cov.device)     # (1,d,d)
        shrink = 0.05
        cov = (1 - shrink) * cov + shrink * tr.unsqueeze(-1) * I          # (L,d,d)

        inv = torch.linalg.pinv(cov + 1e-6 * I)

        self.gauss.mean = mean.to(device)
        self.gauss.covariance = cov.to(device)
        self.gauss.inv_covariance = inv.to(device)
        self.is_fitted = True


# ───────────────────────────────────────────────────────────────────────────────
# Trainer
# ───────────────────────────────────────────────────────────────────────────────

class PadimTrainer:
    def __init__(self, cfg: Config, data: DataModule, model: PadimModel1D):
        self.cfg = cfg
        self.data = data
        self.model = model.to(cfg.device)

    @torch.no_grad()
    def _collect_scores_labels(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        scores_list, labels_list = [], []
        for x, y in loader:
            x = x.to(self.cfg.device)
            s = self.model(x)                         # (N,L) mahalanobis
            seq_scores = s.max(dim=1).values          # (N,)
            scores_list.append(seq_scores.cpu().numpy())
            labels_list.append(y.numpy())
        scores = np.concatenate(scores_list) if scores_list else np.array([])
        labels = np.concatenate(labels_list).astype(int) if labels_list else np.array([], int)
        return scores, labels

    def fit(self) -> None:
        print("Fitting PaDiM statistics on NORMAL training data…")
        self.model.fit_gaussian(self.data.train_loader, self.cfg.device)
        print("✔ PaDiM fit complete.")

    @torch.no_grad()
    def evaluate_and_pick(self, loader: DataLoader, stage: str = "VAL") -> Tuple[float, float, float, float, float, float]:
        """
        Evaluate on a mixed set AND pick best threshold (by F1 on this set).
        Returns: (auroc, best_f1, acc@best, prec@best, rec@best, best_thr)
        """
        self.model.eval()
        scores, labels = self._collect_scores_labels(loader)

        # AUROC
        if labels.size and len(np.unique(labels)) > 1:
            auroc = float(roc_auc_score(labels, scores))
        else:
            auroc = float("nan")

        # Best F1 threshold
        best_f1, best_thr, acc, prec, rec = 0.0, 0.0, 0.0, 0.0, 0.0
        if scores.size:
            prec, rec, thr = precision_recall_curve(labels, scores)   # thr len = len(prec)-1
            f1 = 2*prec*rec/(prec+rec+1e-12)
            i = int(np.nanargmax(f1))
            # align threshold index back one step (sklearn convention)
            best_thr = float(thr[max(i-1, 0)]) if len(thr) else float(np.inf)
            best_f1  = float(f1[i])
            preds = (scores >= best_thr).astype(int)
            acc = accuracy_score(labels, preds) if labels.size else 0.0
            prec = precision_score(labels, preds, zero_division=0)
            rec  = recall_score(labels, preds, zero_division=0)

        print(f"\n--- {stage} (PICK THRESHOLD) ---")
        print(f"AUROC: {auroc:.4f}")
        print(f"F1 (best): {best_f1:.4f}")
        print(f"Accuracy @bestThr: {acc:.4f}")
        print(f"Precision @bestThr: {prec:.4f}")
        print(f"Recall @bestThr: {rec:.4f}")
        print(f"Best Threshold: {best_thr:.6f}")
        return auroc, best_f1, acc, prec, rec, best_thr

    @torch.no_grad()
    def evaluate_fixed(self, loader: DataLoader, stage: str, thr: float) -> Tuple[float, float, float, float, float]:
        """
        Evaluate using a fixed threshold (e.g., chosen on validation mixed).
        Returns: (auroc, f1, acc, prec, rec). AUROC may be NaN for single-class subsets.
        """
        self.model.eval()
        scores, labels = self._collect_scores_labels(loader)

        if labels.size and len(np.unique(labels)) > 1:
            auroc = float(roc_auc_score(labels, scores))
        else:
            auroc = float("nan")

        preds = (scores >= thr).astype(int) if scores.size else np.array([])
        f1  = f1_score(labels, preds, zero_division=0) if scores.size else 0.0
        acc = accuracy_score(labels, preds) if scores.size else 0.0
        pr  = precision_score(labels, preds, zero_division=0) if scores.size else 0.0
        rc  = recall_score(labels, preds, zero_division=0) if scores.size else 0.0

        print(f"\n--- {stage} (thr={thr:.6f}) ---")
        print(f"AUROC: {auroc:.4f}")
        print(f"F1: {f1:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {pr:.4f}")
        print(f"Recall: {rc:.4f}")
        return auroc, f1, acc, pr, rc


# ───────────────────────────────────────────────────────────────────────────────
# CLI
# ───────────────────────────────────────────────────────────────────────────────

def parse_args() -> Config:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", dest="file_path", type=str, default=r'C:\yuxuan\FraudDetection\VLMFineTuning\creditcard.csv')
    ap.add_argument("--weights_path", type=str, default=r'C:\yuxuan\FraudDetection\VLMFineTuning\model_singlelogit_best_weighted5.pth')
    ap.add_argument("--seq_len", dest="sequence_length", type=int, default=5)
    ap.add_argument("--batch", dest="batch_size", type=int, default=64)
    ap.add_argument("--feat_keep", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    return Config(**vars(args))


def main(cfg: Config) -> None:
    set_seed(cfg.seed)

    # Data
    dm = DataModule(cfg)
    dm.prepare()
    assert dm.n_features == 29, f"Model expects 29 channels, got {dm.n_features}. Check CSV columns."

    # Model
    model = PadimModel1D(
        in_ch=dm.n_features,
        layers=["layer1", "layer2", "layer3"],
        feat_keep=cfg.feat_keep,
        weights_path=cfg.weights_path,
        seed=cfg.seed
    )

    # Train (fit stats)
    trainer = PadimTrainer(cfg, dm, model)
    trainer.fit()

    # 1) Pick threshold on VALIDATION (mixed)
    print("\nValidation (mixed):")
    _, _, _, _, _, best_thr = trainer.evaluate_and_pick(dm.val_loader, "VALIDATION")

    trainer.evaluate_fixed(dm._train_bad_loader, "TRAINING (bad-only)", best_thr)

    # 3) Evaluate TEST (mixed) and subsets with the SAME validation threshold
    print("\nTest (mixed):")
    trainer.evaluate_fixed(dm.test_loader, "TEST", best_thr)


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)
