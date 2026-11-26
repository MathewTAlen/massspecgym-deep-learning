# -*- coding: utf-8 -*-
"""
Improved Single-Encoder Transformer Retrieval for MassSpecGym

Improvements over the CNN baseline:
1) Peak padding mask (mz <= 0) passed to Transformer
2) Separate intensity embedding + m/z positional encoding (physics-aligned)
3) CLS + mean pooling for more stable spectrum representation
4) Learnable temperature scaling applied to candidate scores
5) (Optional, enabled) light spectrum augmentation: peak dropout + intensity jitter during TRAIN only
6) Pre-norm TransformerEncoderLayer (norm_first=True) for stability
7) Better trainer defaults for stability (grad clip, mixed precision if available)
"""

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import Trainer

from massspecgym.data import RetrievalDataset, MassSpecDataModule
from massspecgym.data.transforms import SpecTokenizer, MolFingerprinter
from massspecgym.models.retrieval.base import RetrievalMassSpecGymModel
from massspecgym.models.base import Stage


# ======================================================
# Environment info
# ======================================================
print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())


# ======================================================
# Config
# ======================================================
N_PEAKS = 80
FP_SIZE = 2048

BATCH_SIZE = 64
NUM_WORKERS = 32
EPOCHS = 50

D_MODEL = 256
N_HEADS = 8
N_LAYERS = 4
DROPOUT = 0.10

# Learnable temperature init (good starting point)
TEMP_INIT = 0.07

# Light augmentations (TRAIN only). Set to 0.0 to disable.
PEAK_DROPOUT_P = 0.10
INTENSITY_JITTER_STD = 0.05

TRAIN_LOSS_PATH = "train_loss_history.json"
VAL_LOSS_PATH = "val_loss_history.json"
METRICS_PATH = "retrieval_transformer_single_encoder_improved_metrics.json"


# ======================================================
# Dataset
# ======================================================
dataset = RetrievalDataset(
    spec_transform=SpecTokenizer(n_peaks=N_PEAKS),
    mol_transform=MolFingerprinter(fp_size=FP_SIZE),
)

print("\nDataset size:", len(dataset))
print("Sample keys:", dataset[0].keys())


# ======================================================
# Positional Encoding (m/z-based)
# ======================================================
class MZPositionalEncoding(nn.Module):
    """
    Continuous sinusoidal positional encoding for m/z values.
    mz is continuous, so we treat it like a "position" and build sin/cos features.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        """
        mz: [B, P]
        returns: [B, P, D]
        """
        device = mz.device
        dtype = mz.dtype
        half = self.d_model // 2

        div = torch.exp(
            torch.arange(half, device=device, dtype=dtype) * -(math.log(10000.0) / half)
        )
        pe = mz.unsqueeze(-1) * div  # [B, P, half]
        pe = torch.cat([torch.sin(pe), torch.cos(pe)], dim=-1)  # [B, P, 2*half]

        if pe.size(-1) < self.d_model:
            pe = F.pad(pe, (0, self.d_model - pe.size(-1)))

        return pe


# ======================================================
# Improved Single-Encoder Retrieval Model
# ======================================================
class TransformerRetrievalSingleEncoderImproved(RetrievalMassSpecGymModel):
    """
    Single-encoder Transformer retrieval model.
    Loss: softmax CE over candidates.

    Key change: spectrum encoder is stronger & more stable.
    """

    def __init__(self):
        super().__init__()

        # Intensity embedding (separate from positional encoding)
        self.intensity_proj = nn.Linear(1, D_MODEL)

        # m/z positional encoding
        self.pos_enc = MZPositionalEncoding(D_MODEL)

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D_MODEL))
        nn.init.normal_(self.cls_token, std=0.02)

        # Pre-norm transformer improves stability
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=4 * D_MODEL,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=N_LAYERS)

        # Output head to fingerprint space
        self.output_proj = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, FP_SIZE),
        )

        # Learnable temperature (applied to similarity logits)
        self.temperature = nn.Parameter(torch.tensor(TEMP_INIT))

        # Epoch loss trackers
        self._train_epoch_losses = []
        self._val_epoch_losses = []
        self.train_loss_history = []
        self.val_loss_history = []

    # --------------------------------------------------
    def _augment_spec(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Light spectrum augmentation (TRAIN only):
        - peak dropout (drops entire peaks)
        - intensity jitter (multiplicative gaussian noise)
        """
        if (PEAK_DROPOUT_P <= 0.0) and (INTENSITY_JITTER_STD <= 0.0):
            return spec

        mz = spec[..., 0:1]
        inten = spec[..., 1:2]

        if INTENSITY_JITTER_STD > 0.0:
            inten = inten * (1.0 + INTENSITY_JITTER_STD * torch.randn_like(inten))
            inten = inten.clamp_min(0.0)

        if PEAK_DROPOUT_P > 0.0:
            keep = (torch.rand_like(mz) > PEAK_DROPOUT_P).float()
            mz = mz * keep
            inten = inten * keep

        return torch.cat([mz, inten], dim=-1)

    # --------------------------------------------------
    def encode_spectrum(self, spec: torch.Tensor) -> torch.Tensor:
        """
        spec: [B, P, 2] where last dim is (mz, intensity)
        returns: [B, FP_SIZE] normalized embedding
        """
        if self.training:
            spec = self._augment_spec(spec)

        B, P, _ = spec.shape
        mz = spec[..., 0]                 # [B, P]
        intensity = spec[..., 1:2].clamp_min(0.0)  # [B, P, 1]

        # Padding mask: mz <= 0 is padding (from tokenizer/padding)
        pad_mask = mz <= 0  # [B, P] bool, True means "ignore"

        # Embed intensity; add continuous m/z positional encoding
        h = self.intensity_proj(intensity)          # [B, P, D]
        h = h + self.pos_enc(mz)                    # [B, P, D]

        # Add CLS token
        cls = self.cls_token.expand(B, -1, -1)      # [B, 1, D]
        h = torch.cat([cls, h], dim=1)              # [B, P+1, D]

        # Add CLS to mask (CLS is never padded)
        pad_mask = torch.cat(
            [torch.zeros(B, 1, device=pad_mask.device, dtype=torch.bool), pad_mask],
            dim=1,
        )  # [B, P+1]

        # Transformer with padding mask
        h = self.transformer(h, src_key_padding_mask=pad_mask)

        # CLS + mean pooling (more stable than CLS-only)
        h_cls = h[:, 0]               # [B, D]
        h_mean = h[:, 1:].mean(dim=1) # [B, D]
        h_pool = h_cls + h_mean

        z = self.output_proj(h_pool)  # [B, FP_SIZE]
        return F.normalize(z, dim=1)

    # --------------------------------------------------
    @staticmethod
    def _get_sizes(batch):
        for k in [
            "candidate_sizes",
            "candidates_sizes",
            "index_sizes",
            "sizes",
            "lengths",
            "batch_ptr",
            "batchptr",
        ]:
            if k in batch:
                return batch[k]
        raise KeyError("No candidate sizes found in batch")

    # --------------------------------------------------
    @staticmethod
    def softmax_ce_loss(scores, labels, sizes):
        """
        scores: [sum_k] flattened scores over candidates
        labels: [sum_k] flattened {0,1} labels (one positive per query)
        sizes:  [B] number of candidates per query
        """
        device = scores.device
        sizes = sizes.to(device=device, dtype=torch.long)

        B = sizes.numel()
        offsets = torch.cat(
            [
                torch.zeros(1, device=device, dtype=torch.long),
                torch.cumsum(sizes[:-1], dim=0),
            ],
            dim=0,
        )

        qid = torch.repeat_interleave(torch.arange(B, device=device), sizes)

        pos_idx = torch.nonzero(labels > 0.5, as_tuple=False).squeeze(1)
        pos_qid = qid[pos_idx]

        # Ensure target has one positive per query in sorted order
        order = torch.argsort(pos_qid)
        pos_idx = pos_idx[order]
        target = pos_idx - offsets  # [B] target position within each query's candidate list

        max_k = int(sizes.max().item())
        score_mat = scores.new_full((B, max_k), -1e9)

        start = 0
        for i, n in enumerate(sizes.tolist()):
            score_mat[i, :n] = scores[start : start + n]
            start += n

        return F.cross_entropy(score_mat, target)

    # --------------------------------------------------
    def step(self, batch, stage: Stage):
        spec = batch["spec"]
        candidates = batch["candidates_mol"]          # [sum_k, FP_SIZE] or [B, K, FP_SIZE]
        labels = batch["labels"].float()              # [sum_k]
        sizes = self._get_sizes(batch).long()         # [B]

        z_spec = self.encode_spectrum(spec)           # [B, FP_SIZE]
        z_cand = F.normalize(candidates, dim=-1)      # candidate fingerprint vectors

        # Compute flattened scores aligned with labels
        if candidates.dim() == 2:
            # candidates already flattened: [sum_k, FP_SIZE]
            z_rep = z_spec.repeat_interleave(sizes.to(z_spec.device), dim=0)  # [sum_k, FP_SIZE]
            scores = (z_rep * z_cand).sum(dim=-1)                             # [sum_k]
        else:
            # candidates grid: [B, K, FP_SIZE]
            scores_grid = (z_spec.unsqueeze(1) * z_cand).sum(dim=-1)          # [B, K]
            scores = torch.cat(
                [scores_grid[i, : int(n)] for i, n in enumerate(sizes.tolist())],
                dim=0,
            )

        # Temperature scaling (learnable)
        temp = self.temperature.clamp(min=0.01, max=1.0)
        scores = scores / temp

        loss = self.softmax_ce_loss(scores, labels.to(scores.device), sizes)

        if stage == Stage.TRAIN:
            self._train_epoch_losses.append(loss.detach())
            return {"loss": loss}

        if stage == Stage.VAL:
            self._val_epoch_losses.append(loss.detach())
            return {"loss": loss, "scores": scores}

        return {"loss": loss, "scores": scores}

    # --------------------------------------------------
    def on_train_epoch_end(self):
        avg = torch.stack(self._train_epoch_losses).mean().item()
        self.train_loss_history.append(avg)
        self._train_epoch_losses.clear()

        with open(TRAIN_LOSS_PATH, "w") as f:
            json.dump({"train_loss_per_epoch": self.train_loss_history}, f, indent=2)

    def on_validation_epoch_end(self):
        avg = torch.stack(self._val_epoch_losses).mean().item()
        self.val_loss_history.append(avg)
        self._val_epoch_losses.clear()

        with open(VAL_LOSS_PATH, "w") as f:
            json.dump({"val_loss_per_epoch": self.val_loss_history}, f, indent=2)


# ======================================================
# Data module
# ======================================================
data_module = MassSpecDataModule(
    dataset=dataset,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
)


# ======================================================
# Train / Test
# ======================================================
model = TransformerRetrievalSingleEncoderImproved()

trainer = Trainer(
    accelerator="auto",
    devices=1,
    max_epochs=EPOCHS,
    logger=False,
    enable_checkpointing=False,
    num_sanity_val_steps=0,
    gradient_clip_val=1.0,
    precision="16-mixed" if torch.cuda.is_available() else "32-true",
)

print("\nStarting training...\n")
trainer.fit(model, datamodule=data_module)

print("\nRunning retrieval evaluation...\n")
results = trainer.test(model, datamodule=data_module)
metrics = results[0]

print("\nRetrieval metrics")
print("-" * 50)
for k, v in metrics.items():
    try:
        print(f"{k:30s}: {float(v):.4f}")
    except Exception:
        print(f"{k:30s}: {v}")
print("-" * 50)

with open(METRICS_PATH, "w") as f:
    json.dump(metrics, f, indent=2)

print("\nDone.")
