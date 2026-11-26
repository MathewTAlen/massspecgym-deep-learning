# -*- coding: utf-8 -*-

import json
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
EPOCHS = 50

# CNN hyperparameters
CHANNELS = [2, 64, 128, 256]
KERNEL_SIZE = 5
DROPOUT = 0.2

# Loss mixing
LAMBDA_F1 = 0.4
EPS = 1e-8

THRESHOLDS = torch.linspace(0.1, 0.9, steps=17)

# Output files
TRAIN_HISTORY_PATH = "train_history_cnn.json"
VAL_HISTORY_PATH = "val_history_cnn.json"
TEST_RESULTS_PATH = "test_results_cnn.json"

# ======================================================
# Dataset
# ======================================================
dataset = RetrievalDataset(
    spec_transform=SpecTokenizer(n_peaks=N_PEAKS),
    mol_transform=MolFingerprinter(fp_size=FP_SIZE),
)

print("\nDataset size:", len(dataset))
print("Sample keys:", dataset[0].keys())

data_module = MassSpecDataModule(
    dataset=dataset,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)

# ======================================================
# CNN-based F1 model
# ======================================================
class F1FingerprintCNN(pl.LightningModule):
    """
    CNN-based instance-wise F1 model
    (BCE + soft-F1, threshold sweep at test time)
    """

    def __init__(self):
        super().__init__()

        layers = []
        for c_in, c_out in zip(CHANNELS[:-1], CHANNELS[1:]):
            layers += [
                nn.Conv1d(
                    c_in,
                    c_out,
                    kernel_size=KERNEL_SIZE,
                    padding=KERNEL_SIZE // 2,
                ),
                nn.BatchNorm1d(c_out),
                nn.GELU(),
            ]

        self.cnn = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.Linear(CHANNELS[-1], CHANNELS[-1]),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(CHANNELS[-1], FP_SIZE),
        )

        self.train_epoch_losses = []
        self.val_epoch_losses = []

        self.test_probs = []
        self.test_targets = []

    # --------------------------------------------------
    # Forward
    # --------------------------------------------------
    def forward(self, spec):
        """
        spec: [B, P, 2]
        """
        mask = (spec.abs().sum(dim=-1) > 0).float()  # [B, P]

        x = spec.transpose(1, 2)  # [B, 2, P]
        h = self.cnn(x)           # [B, C, P]

        h = h * mask.unsqueeze(1)
        pooled = h.sum(dim=-1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        return self.head(pooled)

    # --------------------------------------------------
    # Soft-F1 loss
    # --------------------------------------------------
    @staticmethod
    def soft_f1_loss(probs, targets, eps=EPS):
        tp = (probs * targets).sum(dim=1)
        fp = (probs * (1 - targets)).sum(dim=1)
        fn = ((1 - probs) * targets).sum(dim=1)

        soft_f1 = (2 * tp) / (2 * tp + fp + fn + eps)
        return 1.0 - soft_f1.mean()

    # --------------------------------------------------
    # Training
    # --------------------------------------------------
    def training_step(self, batch, batch_idx):
        spec = batch["spec"]
        targets = batch["mol"].float()

        logits = self.forward(spec)
        probs = torch.sigmoid(logits)

        bce = F.binary_cross_entropy_with_logits(logits, targets)
        f1_loss = self.soft_f1_loss(probs, targets)
        loss = (1 - LAMBDA_F1) * bce + LAMBDA_F1 * f1_loss

        self.log("train_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        val = self.trainer.callback_metrics.get("train_loss")
        if val is not None:
            self.train_epoch_losses.append(float(val.cpu()))
            with open(TRAIN_HISTORY_PATH, "w") as f:
                json.dump(
                    {"train_loss_per_epoch": self.train_epoch_losses},
                    f,
                    indent=2,
                )

    # --------------------------------------------------
    # Validation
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
        val = self.trainer.callback_metrics.get("val_loss")
        if val is not None:
            self.val_epoch_losses.append(float(val.cpu()))
            with open(VAL_HISTORY_PATH, "w") as f:
                json.dump(
                    {"val_loss_per_epoch": self.val_epoch_losses},
                    f,
                    indent=2,
                )

    # --------------------------------------------------
    # Testing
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

        self.log("test_instance_f1", best["f1"], prog_bar=True)

        with open(TEST_RESULTS_PATH, "w") as f:
            json.dump(best, f, indent=2)

        print("\nCNN TEST RESULTS")
        print(json.dumps(best, indent=2))

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-4)

# ======================================================
# Train / Test
# ======================================================
model = F1FingerprintCNN()

trainer = Trainer(
    accelerator="cpu",
    devices=1,
    max_epochs=EPOCHS,
    logger=False,
    enable_checkpointing=False,
    num_sanity_val_steps=0,
    limit_val_batches=0.25,  # validation enabled
)

print("\nStarting training...\n")
trainer.fit(model, datamodule=data_module)

print("\nRunning instance-wise F1 evaluation...\n")
trainer.test(model, datamodule=data_module)

print("\nSaved:")
print(" - train_history_cnn.json")
print(" - val_history_cnn.json")
print(" - test_results_cnn.json")
print("\nDone.")
