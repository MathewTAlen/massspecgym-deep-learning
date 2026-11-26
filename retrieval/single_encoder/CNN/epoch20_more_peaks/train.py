# -*- coding: utf-8 -*-

import json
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
N_PEAKS = 120
FP_SIZE = 2048

BATCH_SIZE = 64
NUM_WORKERS = 32
EPOCHS = 20

D_MODEL = 256
DROPOUT = 0.1

TRAIN_LOSS_PATH = "train_loss_history.json"
VAL_LOSS_PATH = "val_loss_history.json"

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
# Single-Encoder CNN Retrieval Model (Softmax CE over candidates)
# ======================================================
class CNNRetrievalSingleEncoder(RetrievalMassSpecGymModel):
    """
    Single-encoder CNN retrieval model.
    Loss: softmax cross-entropy over candidates using provided `labels`.
    """

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.Conv1d(128, D_MODEL, kernel_size=7, padding=3),
            nn.BatchNorm1d(D_MODEL),
            nn.GELU(),
        )

        # project to FP_SIZE to match candidates_mol fingerprints
        self.output_proj = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, FP_SIZE),
        )

        # per-epoch aggregation buffers (tensors)
        self._train_epoch_losses = []
        self._val_epoch_losses = []

        # saved histories
        self.train_loss_history = []
        self.val_loss_history = []

    # --------------------------------------------------
    def encode_spectrum(self, spec):
        """
        spec: [B, P, 2] -> [B, FP_SIZE]
        """
        mask = (spec.abs().sum(dim=-1) > 0).float()  # [B, P]

        x = spec.transpose(1, 2)  # [B, 2, P]
        h = self.cnn(x)           # [B, D_MODEL, P]

        h = h * mask.unsqueeze(1)
        pooled = h.sum(dim=-1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        z = self.output_proj(pooled)  # [B, FP_SIZE]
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
        raise KeyError(f"Could not find candidate sizes in batch keys: {list(batch.keys())}")

    # --------------------------------------------------
    @staticmethod
    def softmax_ce_loss(scores, labels, sizes):
        """
        Vectorized CE over variable-length candidate lists.

        scores: [sum_candidates]
        labels: [sum_candidates] (0/1, exactly one 1 per query)
        sizes : [B]
        """
        device = scores.device
        sizes = sizes.to(device=device, dtype=torch.long)

        B = sizes.numel()
        if B == 0:
            return torch.tensor(0.0, device=device)

        # offsets for each query into the flat candidates
        offsets = torch.cat(
            [torch.zeros(1, device=device, dtype=torch.long), torch.cumsum(sizes[:-1], dim=0)],
            dim=0,
        )  # [B]

        # Build query-id per candidate position: qid[j] tells which query candidate j belongs to
        # Example: sizes=[3,2] -> qid=[0,0,0,1,1]
        qid = torch.repeat_interleave(torch.arange(B, device=device), sizes)  # [sum_candidates]

        # Get target position (arg where label==1) per query without split/loop:
        # For each query i, find the flat index j where labels[j]==1 and qid[j]==i.
        pos_idx = torch.nonzero(labels > 0.5, as_tuple=False).squeeze(1)  # [B] ideally
        if pos_idx.numel() != B:
            raise RuntimeError(
                f"Expected exactly one positive label per query (B={B}), but got {pos_idx.numel()} positives."
            )

        # Ensure positives are aligned with queries:
        # qid[pos_idx] gives query id of each positive. Sort by query id so we can map to each row.
        pos_qid = qid[pos_idx]  # [B]
        order = torch.argsort(pos_qid)
        pos_idx = pos_idx[order]
        pos_qid = pos_qid[order]

        # Sanity: should be 0..B-1
        if not torch.equal(pos_qid, torch.arange(B, device=device)):
            raise RuntimeError("Positive labels are not exactly one-per-query or are misaligned.")

        # Convert flat positive index to in-row index (0..sizes[i)-1)
        target_in_row = pos_idx - offsets  # [B]

        # Pad scores into [B, maxK]
        max_k = int(sizes.max().item())
        score_mat = scores.new_full((B, max_k), -1e9)

        # fill via one pass (loop over B, but B is batch-size, cheap; avoids split loop over candidates)
        start = 0
        for i, n in enumerate(sizes.tolist()):
            score_mat[i, :n] = scores[start:start + n]
            start += n

        return F.cross_entropy(score_mat, target_in_row)

    # --------------------------------------------------
    def step(self, batch, stage: Stage):
        spec = batch["spec"]
        candidates = batch["candidates_mol"]   # [sum,FP] or [B,K,FP]
        labels = batch["labels"].float()       # [sum] aligned with flattened candidates
        sizes = self._get_sizes(batch).long()  # [B]

        z_spec = self.encode_spectrum(spec)        # [B, FP]
        z_cand = F.normalize(candidates, dim=-1)   # [sum,FP] or [B,K,FP]

        # ---- scores ----
        if candidates.dim() == 2:
            # [sum, FP]
            z_rep = z_spec.repeat_interleave(sizes.to(z_spec.device), dim=0)  # [sum,FP]
            scores = (z_rep * z_cand).sum(dim=-1)                             # [sum]
        elif candidates.dim() == 3:
            # [B, K, FP] -> flatten by sizes for compatibility with metrics
            scores_grid = (z_spec.unsqueeze(1) * z_cand).sum(dim=-1)          # [B,K]
            sizes_list = sizes.detach().cpu().tolist()
            scores = torch.cat([scores_grid[i, :int(n)] for i, n in enumerate(sizes_list)], dim=0)
        else:
            raise RuntimeError(f"Unsupported candidates shape: {tuple(candidates.shape)}")

        loss = self.softmax_ce_loss(scores, labels.to(scores.device), sizes.to(scores.device))

        if stage == Stage.TRAIN:
            self._train_epoch_losses.append(loss.detach())
            return {"loss": loss}

        if stage == Stage.VAL:
            self._val_epoch_losses.append(loss.detach())
            return {"loss": loss, "scores": scores}  # scores required by RetrievalMassSpecGymModel

        # TEST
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
model = CNNRetrievalSingleEncoder()

trainer = Trainer(
    accelerator="auto",
    devices=1,
    max_epochs=EPOCHS,
    logger=False,
    enable_checkpointing=False,
    num_sanity_val_steps=0,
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

with open("retrieval_cnn_single_encoder_softmax_ce_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nDone.")
