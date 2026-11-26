# -*- coding: utf-8 -*-
"""
Fully updated Dual-Encoder Transformer Retrieval for MassSpecGym (MIST-style, FP molecules)

Key improvements over the first dual-encoder version:
1) Spectrum padding mask (mz <= 0) passed to Transformer
2) Separate intensity embedding + continuous m/z positional encoding (better inductive bias)
3) CLS + mean pooling (more stable than CLS-only)
4) Learnable temperature (CLIP/MIST style logit_scale)
5) Light spectrum augmentation during TRAIN only (peak dropout + intensity jitter)
6) Recall@k logging per validation epoch (Recall@1/5/10)
7) Better Trainer defaults (auto accel, grad clip, optional mixed precision)

Notes:
- This stays "dual-encoder" in the sense that both spectrum and molecule embeddings are learnable.
- Molecule side still uses fingerprints (batch["mol"]) projected by an MLP.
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

BATCH_SIZE = 256
NUM_WORKERS = 64
EPOCHS = 50

D_MODEL = 192
N_HEAD = 8
NUM_LAYERS = 2
FF_DIM = 512
DROPOUT = 0.15

# Learnable temperature init (logit_scale = log(1/T))
TEMP_INIT = 0.15

# Light regularization (embeddings are normalized so keep small)
EMB_REG = 0.0

# Augmentations (TRAIN only). Set to 0.0 to disable.
PEAK_DROPOUT_P = 0.10
INTENSITY_JITTER_STD = 0.05

TRAIN_LOSS_PATH = "train_loss_per_epoch.json"
VAL_RECALL_PATH = "val_recall_per_epoch.json"
METRICS_PATH = "retrieval_dual_encoder_updated_metrics.json"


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
# m/z Positional Encoding
# ======================================================
class MZPositionalEncoding(nn.Module):
    """Continuous sinusoidal positional encoding for m/z values."""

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
# Dual-encoder Transformer retrieval model (UPDATED)
# ======================================================
class DualEncoderTransformerRetrievalModelUpdated(RetrievalMassSpecGymModel):

    def __init__(self):
        super().__init__()

        # -------- Spectrum encoder --------
        # Separate intensity embedding (m/z goes into positional encoding)
        self.intensity_proj = nn.Linear(1, D_MODEL)
        self.pos_enc = MZPositionalEncoding(D_MODEL)

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D_MODEL))
        nn.init.normal_(self.cls_token, std=0.02)

        spec_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEAD,
            dim_feedforward=FF_DIM,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spec_transformer = nn.TransformerEncoder(spec_layer, num_layers=NUM_LAYERS)

        self.spec_proj = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.Linear(D_MODEL, D_MODEL),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, D_MODEL),
        )

        # -------- Molecule encoder (fingerprint MLP) --------
        self.mol_proj = nn.Sequential(
            nn.Linear(FP_SIZE, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(1024, D_MODEL),
        )

        # -------- Learnable temperature (CLIP/MIST style) --------
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / TEMP_INIT)))

        # -------- Logging buffers --------
        self._train_epoch_losses = []
        self.train_loss_history = []

        self._val_scores = []
        self._val_labels = []
        self._val_sizes = []
        self.val_recall_history = {"recall@1": [], "recall@5": [], "recall@10": []}

    # --------------------------------------------------
    def _augment_spec(self, spec: torch.Tensor) -> torch.Tensor:
        """Light spectrum augmentation (TRAIN only)."""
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
        spec: [B, P, 2] (mz, intensity)
        returns: [B, D_MODEL] normalized
        """
        if self.training:
            spec = self._augment_spec(spec)

        B, P, _ = spec.shape
        mz = spec[..., 0]                       # [B, P]
        intensity = spec[..., 1:2].clamp_min(0) # [B, P, 1]

        # padding mask: padded peaks have mz == 0
        pad_mask = mz <= 0                      # [B, P] True=ignore

        h = self.intensity_proj(intensity)      # [B, P, D]
        h = h + self.pos_enc(mz)                # [B, P, D]

        cls = self.cls_token.expand(B, -1, -1)
        h = torch.cat([cls, h], dim=1)          # [B, P+1, D]

        pad_mask = torch.cat(
            [torch.zeros(B, 1, device=pad_mask.device, dtype=torch.bool), pad_mask],
            dim=1,
        )                                       # [B, P+1]

        h = self.spec_transformer(h, src_key_padding_mask=pad_mask)

        # CLS + mean pooling
        h_cls = h[:, 0]
        h_mean = h[:, 1:].mean(dim=1)
        z = self.spec_proj(h_cls + h_mean)

        return F.normalize(z, dim=1)

    # --------------------------------------------------
    def encode_molecule(self, mol_fp: torch.Tensor) -> torch.Tensor:
        """
        mol_fp: [B, FP_SIZE] or [sum_k, FP_SIZE] or [B, K, FP_SIZE]
        returns: normalized embeddings with same leading dims
        """
        z = self.mol_proj(mol_fp)
        return F.normalize(z, dim=-1)

    # --------------------------------------------------
    def contrastive_loss(self, z_spec: torch.Tensor, z_mol: torch.Tensor) -> torch.Tensor:
        """
        InfoNCE / CLIP-style cross entropy with learnable temperature.
        z_spec: [B, D]
        z_mol:  [B, D]
        """
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = scale * (z_spec @ z_mol.T)
        labels = torch.arange(z_spec.size(0), device=z_spec.device)
        return F.cross_entropy(logits, labels)

    # --------------------------------------------------
    @staticmethod
    def _get_sizes(batch):
        for k in [
            "candidate_sizes",
            "candidates_sizes",
            "batch_ptr",
            "batchptr",
            "indexes",
            "index_sizes",
            "sizes",
            "lengths",
        ]:
            if k in batch:
                return batch[k]
        return None

    # --------------------------------------------------
    def _flatten_candidate_scores(self, z_spec, cand_emb, sizes):
        """
        z_spec: [B, D]
        cand_emb: [sum_k, D] or [B, K, D]
        sizes: [B] long
        returns scores: [sum_k]
        """
        if cand_emb.dim() == 2:
            z_rep = z_spec.repeat_interleave(sizes, dim=0)
            return (z_rep * cand_emb).sum(dim=-1)

        if cand_emb.dim() == 3:
            grid = (z_spec.unsqueeze(1) * cand_emb).sum(dim=-1)  # [B, K]
            return torch.cat([grid[i, : int(n)] for i, n in enumerate(sizes.tolist()) if n > 0], dim=0)

        raise RuntimeError("Unsupported candidates format")

    # --------------------------------------------------
    def step(self, batch, stage: Stage):
        device = batch["spec"].device

        spec = batch["spec"]
        mol_fp = batch["mol"]  # positive molecule fingerprint per spectrum

        z_spec = self.encode_spectrum(spec)          # [B, D]
        z_mol = self.encode_molecule(mol_fp)         # [B, D]

        # ------------- TRAIN -------------
        if stage == Stage.TRAIN:
            loss = self.contrastive_loss(z_spec, z_mol)

            if EMB_REG > 0.0:
                # embeddings are unit-norm; keep small if you use it
                loss = loss + EMB_REG * (z_spec.norm(dim=1).mean() + z_mol.norm(dim=1).mean())

            self._train_epoch_losses.append(loss.detach())
            return {"loss": loss}

        # ------------- VAL / TEST (retrieval scoring) -------------
        candidates = batch["candidates_mol"]
        labels = batch["labels"].float()

        sizes = self._get_sizes(batch)
        if sizes is None:
            raise KeyError("Could not find candidate sizes in batch.")
        sizes = sizes.to(device=device, dtype=torch.long)

        z_cand = self.encode_molecule(candidates)
        scores = self._flatten_candidate_scores(z_spec, z_cand, sizes)

        # Accumulate for validation recall@k
        if stage == Stage.VAL:
            self._val_scores.append(scores.detach().cpu())
            self._val_labels.append(labels.detach().cpu())
            self._val_sizes.append(sizes.detach().cpu())

        return {"loss": torch.tensor(0.0, device=device), "scores": scores}

    # --------------------------------------------------
    def on_train_epoch_end(self):
        avg = torch.stack(self._train_epoch_losses).mean().item()
        self.train_loss_history.append(avg)
        self._train_epoch_losses.clear()

        print(f"[Epoch {self.current_epoch}] train_loss: {avg:.4f} | logit_scale: {self.logit_scale.exp().item():.3f}")

        with open(TRAIN_LOSS_PATH, "w") as f:
            json.dump({"train_loss_per_epoch": self.train_loss_history}, f, indent=2)

    # --------------------------------------------------
    def on_validation_epoch_end(self):
        if len(self._val_scores) == 0:
            return

        scores = torch.cat(self._val_scores)
        labels = torch.cat(self._val_labels)
        sizes = torch.cat(self._val_sizes)

        self._val_scores.clear()
        self._val_labels.clear()
        self._val_sizes.clear()

        recalls = {1: [], 5: [], 10: []}

        start = 0
        for n in sizes.tolist():
            s = scores[start:start + n]
            l = labels[start:start + n]
            start += n

            # index of positive candidate in this list
            pos_idx = (l > 0.5).nonzero(as_tuple=False).item()

            # rank of the positive (1 = best)
            rank = torch.argsort(s, descending=True).tolist().index(pos_idx) + 1

            for k in recalls:
                recalls[k].append(1.0 if rank <= k else 0.0)

        r1 = sum(recalls[1]) / len(recalls[1])
        r5 = sum(recalls[5]) / len(recalls[5])
        r10 = sum(recalls[10]) / len(recalls[10])

        self.val_recall_history["recall@1"].append(r1)
        self.val_recall_history["recall@5"].append(r5)
        self.val_recall_history["recall@10"].append(r10)

        self.log("val_recall@1", r1, prog_bar=True)
        self.log("val_recall@5", r5, prog_bar=True)
        self.log("val_recall@10", r10, prog_bar=True)

        print(f"[Epoch {self.current_epoch}] val Recall@1={r1:.4f} Recall@5={r5:.4f} Recall@10={r10:.4f}")

        with open(VAL_RECALL_PATH, "w") as f:
            json.dump({"val_recall_per_epoch": self.val_recall_history}, f, indent=2)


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
model = DualEncoderTransformerRetrievalModelUpdated()

trainer = Trainer(
    accelerator="auto",
    devices=1,
    max_epochs=EPOCHS,
    logger=False,
    enable_checkpointing=False,
    num_sanity_val_steps=0,
    accumulate_grad_batches=4,
    gradient_clip_val=1.0,
    precision="16-mixed" if torch.cuda.is_available() else "32-true",
)

print("\nStarting training...\n")
trainer.fit(model, datamodule=data_module)

print("\nTraining finished.\n")

print("\nRunning retrieval evaluation...\n")
test_results = trainer.test(model, datamodule=data_module)
metrics = test_results[0]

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

print("\nMetrics saved to:", METRICS_PATH)
print("Done.")
