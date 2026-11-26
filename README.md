# Deep learning for molecule identification from MS/MS spectra (MassSpecGym)

CNN and Transformer spectrum encoders, built in PyTorch / PyTorch Lightning, for two tasks of the
[MassSpecGym](https://github.com/pluskal-lab/MassSpecGym) benchmark:

1. **Molecular retrieval**: rank candidate molecules for a tandem mass spectrum.
2. **Fingerprint prediction**: predict a 4096-bit molecular fingerprint from a spectrum (multi-label classification).

Project for the course *Advanced AI for Bioinformatics* (C004612A, Ghent University, 2025–2026;
instructors Prof. Willem Waegeman and Prof. Thomas Demeester).

## Key result

A physics-aware **Transformer single-encoder** more than doubles top-1 retrieval accuracy over a CNN
baseline (Hit@1 **11.5 % vs 4.7 %**) and returns structurally closer top hits
(MCES@1 **21.0 vs 25.9**, lower is better).

![Retrieval results](figures/retrieval_results.png)

| Retrieval model (test set) | Epochs | Hit@1 | Hit@5 | Hit@20 | MCES@1 ↓ |
|---|---|---|---|---|---|
| CNN single-encoder (baseline) | 50 | 4.7 % | 13.9 % | 32.9 % | 25.88 |
| **Transformer single-encoder** | 20 | **11.5 %** | **26.8 %** | **47.0 %** | **21.01** |
| Transformer dual-encoder | 20 | 3.2 % | 9.4 % | 24.7 % | 25.71 |

What made the Transformer work:

- **m/z-based positional encoding**: peaks are placed by their continuous mass-to-charge value
  (sinusoidal features of m/z) instead of their index in the peak list.
- **Separate intensity embedding**, added to the m/z encoding.
- Padding mask for empty peaks, CLS + mean pooling, pre-norm encoder layers (4 layers, 8 heads, d = 256).
- **Listwise softmax cross-entropy** over each spectrum's candidate set, with a learnable temperature.
- Light training-time augmentation (peak dropout, intensity jitter) and gradient clipping.

The dual-encoder variant (learnable molecule encoder on fingerprints, CLIP-style) did not beat the
single-encoder model in this setup; it is kept as a documented negative result.

## Fingerprint prediction

![Fingerprint results](figures/fingerprint_results.png)

| Model | Epochs | Precision | Recall | F1 | Threshold τ |
|---|---|---|---|---|---|
| FCNN (baseline) | 50 | 0.37 | 0.27 | 0.31 | 0.20 |
| **CNN** | 50 | **0.41** | **0.29** | **0.34** | 0.35 |
| Transformer | 20 | 0.37 | 0.27 | 0.31 | 0.45 |

All models are trained with a combined loss, (1 − λ)·BCE + λ·(1 − soft-F1) with λ = 0.4, and the decision
threshold τ is chosen by a sweep that maximises instance-wise F1. Unlike retrieval, global attention gave
no clear gain here: local spectral patterns (CNN) were the most useful.

## Repository layout

```
retrieval/
  retrieval_report.ipynb          annotated walkthrough of the retrieval models and results
  single_encoder/CNN/epoch*/      CNN baseline: train.py + metrics and loss histories per run
  single_encoder/Transformer/     Transformer single-encoder (best model)
  dual_encoder/Transformer/       Transformer dual-encoder
fingerprint/
  fingerprint_f1_report.ipynb     annotated walkthrough of the fingerprint models and results
  FCNN/ CNN/ Transformer/         train.py + test results and training histories
figures/                          plots used in this README
hpc/run_job.pbs                   example PBS job script (CPU cluster)
```

Each `train.py` is self-contained: it loads the official MassSpecGym data module, trains the model,
evaluates on the test split and writes the metrics JSON next to it.

## Running

```bash
pip install -r requirements.txt
cd retrieval/single_encoder/Transformer/epoch20
python train.py        # downloads MassSpecGym data on first run
```

All runs here were trained on CPU (one 128-core node of the VSC Tier-2 cluster at Ghent University);
`hpc/run_job.pbs` shows the job setup. The dataset is not included in this repository; it is downloaded
automatically by the `massspecgym` package.

## Limitations

- No systematic hyperparameter search (e.g. λ in the fingerprint loss, model depth and width).
- CPU-only training limited model size and training length.

## References

- R. Bushuiev *et al.*, "MassSpecGym: A benchmark for the discovery and identification of molecules",
  NeurIPS 2024 Datasets and Benchmarks. [Code](https://github.com/pluskal-lab/MassSpecGym)

## Author

Alen T. Mathew, Ghent University · [LinkedIn](https://www.linkedin.com/in/alen-t-mathew-ba62901a5/) ·
[Google Scholar](https://scholar.google.com/citations?user=tdgTgpAAAAAJ)

Released under the MIT License.
