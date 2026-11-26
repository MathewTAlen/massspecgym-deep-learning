# -*- coding: utf-8 -*-

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning import Trainer

from massspecgym.data import RetrievalDataset, MassSpecDataModule
from massspecgym.data.transforms import SpecTokenizer, MolFingerprinter

# ======================================================
# Environment info
# ======================================================
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# ======================================================
# Config
# ======================================================
N_PEAKS = 120
FP_SIZE = 4096

BATCH_SIZE = 64
NUM_WORKERS = 32
EPOCHS = 20

# Transformer hyperparameters
D_MODEL = 256
N_HEAD = 8
NUM_LAYERS = 3
FF_DIM = 512
DROPOUT = 0.15

# Loss mixing
LAMBDA_F1 = 0.4
EPS = 1e-8

# Threshold sweep
THRESHOLDS = torch.linspace(0.1, 0.9, steps=17)

# Output files
TRAIN_HISTORY_PATH = "train_history.json"
VAL_HISTORY_PATH = "val_history.json"
TEST_RESULTS_PATH = "test_results.json"

# ======================================================
# Dataset
# ======================================================
dataset = RetrievalDataset(
    spec_transform=SpecTokenizer(n_peaks=N_PEAKS),
    mol_transform=MolFingerprinter(fp_size=FP_SIZE),
)

data_module = MassSpecDataModule(
    dataset=dataset,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

# ======================================================
# m/z positional encoding
# ======================================================
class MZPositionalEncoding(nn.Module):
    """Continuous sinusoidal positional encoding for m/z values."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        device = mz.device
        dtype = mz.dtype
        half_dim = self.d_model // 2

        div_term = torch.exp(
            torch.arange(half_dim, device=device, dtype=dtype)
            * -(math.log(10000.0) / half_dim)
        )

        pe = mz.unsqueeze(-1) * div_term
        pe = torch.cat([torch.sin(pe), torch.cos(pe)], dim=-1)

        if pe.size(-1) < self.d_model:
            pe = F.pad(pe, (0, self.d_model - pe.size(-1)))

        return pe

# ======================================================
# Transformer-based F1 model
# ======================================================
class F1FingerprintTransformer(pl.LightningModule):
    """
    Transformer-based instance-wise F1 model
    (BCE + soft-F1, threshold sweep at test time)
    """

    def __init__(self):
        super().__init__()

        # -------- Spectrum encoder --------
        self.intensity_proj = nn.Sequential(
            nn.Linear(1, D_MODEL),
            nn.LayerNorm(D_MODEL),
        )

        self.pos_enc = MZPositionalEncoding(D_MODEL)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEAD,
            dim_feedforward=FF_DIM,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_LAYERS,
        )

        self.fp_head = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.Linear(D_MODEL, FP_SIZE),
        )

        # ---- logging buffers ----
        self.train_epoch_losses = []
        self.val_epoch_losses = []
        self.test_probs = []
        self.test_targets = []

    # --------------------------------------------------
    def forward(self, spec):
        mz = spec[..., 0]
        intensity = spec[..., 1:2].clamp_min(0.0)

        key_padding_mask = mz <= 0

        h = self.intensity_proj(intensity)
        h = h + self.pos_enc(mz)

        h = self.transformer(h, src_key_padding_mask=key_padding_mask)

        mask = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        return self.fp_head(pooled)

    # --------------------------------------------------
    @staticmethod
    def soft_f1_loss(probs, targets, eps=EPS):
        tp = (probs * targets).sum(dim=1)
        fp = (probs * (1 - targets)).sum(dim=1)
        fn = ((1 - probs) * targets).sum(dim=1)

        soft_f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        return 1.0 - soft_f1.mean()

    # --------------------------------------------------
    def training_step(self, batch, batch_idx):
        spec = batch["spec"]
        targets = batch["mol"].float()

        logits = self.forward(spec)
        probs = torch.sigmoid(logits)

        bce = F.binary_cross_entropy_with_logits(logits, targets)
        f1_loss = self.soft_f1_loss(probs, targets)

        loss = (1 - LAMBDA_F1) * bce + LAMBDA_F1 * f1_loss
        self.log("train_loss", loss, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        loss = self.trainer.callback_metrics.get("train_loss")
        if loss is not None:
            self.train_epoch_losses.append(float(loss.cpu()))
            with open(TRAIN_HISTORY_PATH, "w") as f:
                json.dump(
                    {"train_loss_per_epoch": self.train_epoch_losses},
                    f,
                    indent=2,
                )

    # --------------------------------------------------
    def validation_step(self, batch, batch_idx):
        spec = batch["spec"]
        targets = batch["mol"].float()

        logits = self.forward(spec)
        probs = torch.sigmoid(logits)

        bce = F.binary_cross_entropy_with_logits(logits, targets)
        f1_loss = self.soft_f1_loss(probs, targets)
        loss = (1 - LAMBDA_F1) * bce + LAMBDA_F1 * f1_loss

        self.log("val_loss", loss, on_epoch=True)
        return loss

    def on_validation_epoch_end(self):
        loss = self.trainer.callback_metrics.get("val_loss")
        if loss is not None:
            self.val_epoch_losses.append(float(loss.cpu()))
            with open(VAL_HISTORY_PATH, "w") as f:
                json.dump(
                    {"val_loss_per_epoch": self.val_epoch_losses},
                    f,
                    indent=2,
                )

    # --------------------------------------------------
    def test_step(self, batch, batch_idx):
        spec = batch["spec"]
        targets = batch["mol"].float()

        probs = torch.sigmoid(self.forward(spec))
        self.test_probs.append(probs.cpu())
        self.test_targets.append(targets.cpu())

    def on_test_epoch_end(self):
        probs = torch.cat(self.test_probs)
        targets = torch.cat(self.test_targets)

        best = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "threshold": 0.5}

        for t in THRESHOLDS:
            preds = (probs >= t).float()

            tp = (preds * targets).sum()
            fp = (preds * (1 - targets)).sum()
            fn = ((1 - preds) * targets).sum()

            precision = tp / (tp + fp + EPS)
            recall = tp / (tp + fn + EPS)
            f1 = (2 * precision * recall) / (precision + recall + EPS)

            if f1 > best["f1"]:
                best = {
                    "f1": float(f1),
                    "precision": float(precision),
                    "recall": float(recall),
                    "threshold": float(t),
                }

        with open(TEST_RESULTS_PATH, "w") as f:
            json.dump(best, f, indent=2)

        print("\nTEST RESULTS")
        print(json.dumps(best, indent=2))

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-4)

# ======================================================
# Train / Test
# ======================================================
model = F1FingerprintTransformer()

trainer = Trainer(
    accelerator="cpu",
    devices=1,
    max_epochs=EPOCHS,
    logger=False,
    enable_checkpointing=False,
    num_sanity_val_steps=0,
    limit_val_batches=0.25,
)

trainer.fit(model, datamodule=data_module)
trainer.test(model, datamodule=data_module)
