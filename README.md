<div align="center">

# FNL-CNN
### A Lightweight Convolutional Network With Reference-Anchored Frequency Normalization for Noise-Robust Acoustic Fault Classification of Industrial Machines

**Parameter-free RA-FreqNorm front end · 0.42 M-parameter inverted-residual CNN · Leakage-free locked-test protocol · Added-noise, machine-interference and cross-SNR robustness · INT8 edge deployment**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Acoustic%20Fault%20Classification-4C8BF5)
![Params](https://img.shields.io/badge/Parameters-0.42M-2E8B57)
![INT8](https://img.shields.io/badge/INT8-0.61%20MB-8A2BE2)
![License](https://img.shields.io/badge/License-MIT-yellow)

</div>

---

## TL;DR

**FNL-CNN** classifies industrial machine faults from sound at low signal-to-noise ratio (SNR) with a network small enough for edge hardware. Each 10-s clip is converted to a 128-band log-mel spectrogram, standardized by the proposed **Reference-Anchored Adaptive Frequency Normalization (RA-FreqNorm)**, and classified by a **0.42 M-parameter inverted-residual CNN** trained from scratch.

RA-FreqNorm has **no trainable parameters**. It removes only the *smooth* part of a clip's deviation from the training statistics, which makes the input invariant to smooth noise-floor and channel shifts while keeping narrow-band fault cues.

| | FNL-CNN |
|---|---:|
| Locked-test F1, MIMII pump (−6 dB) | **0.955** (AUC 0.996) |
| Locked-test F1, MIMII-DG fan | **0.876** (AUC 0.986) |
| F1 under added white/pink noise (vs. without RA-FreqNorm) | **0.675** (vs. 0.573) |
| AUC under added noise (vs. without RA-FreqNorm) | **0.944** (vs. 0.884) |
| Parameters / MACs per 10-s clip | **0.42 M / 96.1 M** |
| INT8 model size / CPU latency (ONNX Runtime, 1 thread) | **0.61 MB / 4.5 ms** |

> This repository contains the notebooks, result files and figures needed to reproduce every table and figure of the paper.

---

## Highlights

- **RA-FreqNorm (proposed):** per-band standardization with training-fold statistics, followed by removal of the low-order (K = 4) DCT components of each clip's band-level and log-dynamic-range deviation. Exactly invariant to smooth band offsets and contrast changes; adds 0.7 ms per clip.
- **FNL-CNN (proposed):** two-layer strided stem and three stages of inverted-residual blocks (widths 72, 112, 152); 416,386 parameters.
- **Leakage-free protocol:** one locked test set opened only after all design decisions, five-fold cross-validation, paired one-sided Wilcoxon tests.
- **Ten re-implemented published models** (acoustic, lightweight and anti-noise) trained on identical splits and seeds.
- **Robustness tests:** added white/pink noise (10, 5, 0, −5 dB), real interference from other machines, recording-aligned cross-SNR protocol, fault scarcity (10 %, 30 % of faults).
- **Replication:** RA-FreqNorm gain repeated in 10 of 10 new trainings with new seeds and new noise realizations.
- **Edge deployment:** static INT8 quantization in ONNX Runtime without accuracy loss.

---

## Method at a Glance

<p align="center"><img src="figures/main/Fig5.png" width="85%"></p>

```mermaid
flowchart LR
    A["Raw audio<br/>16 kHz, 10 s"] --> B["Log-mel spectrogram<br/>128 bands × 313 frames"]
    B --> C["RA-FreqNorm<br/>(no trainable parameters)"]
    C --> D["Stem<br/>2 × strided 3×3 conv"]
    D --> E1["Stage 1<br/>2 IR blocks, 72 ch"]
    E1 --> E2["Stage 2<br/>2 IR blocks, 112 ch"]
    E2 --> E3["Stage 3<br/>2 IR blocks, 152 ch"]
    E3 --> F["Global average pooling"]
    F --> G["Linear classifier"]
    G --> H["Validation-tuned<br/>threshold"]
```

### RA-FreqNorm

<p align="center"><img src="figures/main/Fig8.png" width="70%"></p>

1. **Per-band standardization** with training-fold mean and standard deviation of every mel band (σ_min = 0.5 dB).
2. **Reference-anchored smooth correction:** the clip's deviation of band level and log dynamic range from the training reference is projected on the first **K = 4** orthonormal DCT-II bases along the mel axis, and only this smooth component is removed.

K = 1 corrects only the overall level; K = F (128) is per-band instance normalization, which also removes fault cues. K = 4 treats profiles of up to 1.5 cycles across the 128 bands as nuisance.

### FNL-CNN architecture

<p align="center"><img src="figures/main/Fig6.png" width="85%"></p>

| Block | Configuration |
|---|---|
| Input | 1 × 128 × 313 (normalized log-mel) |
| Stem | 3×3 conv, stride 2, 16 ch → 3×3 conv, stride 2, 40 ch (BN + GELU) |
| Stage 1–3 | 2 inverted-residual blocks each (expansion 3, 3×3 depthwise, linear 1×1 projection); widths 72, 112, 152; first block of each stage has stride 2 |
| Head | Global average pooling → linear classifier |
| Size | 416,386 parameters, 96.1 M MACs per 10-s clip |

---

## 1. Datasets

The datasets are **not redistributed** in this repository. Download them from their official sources (see [`data/README.md`](data/README.md)).

| Dataset | Use in the paper | Classes |
|---|---|---|
| MIMII (pump, −6 / 0 / +6 dB) [Purohit et al., 2019] | Main pump experiments, cross-SNR protocol | normal / abnormal |
| MIMII-DG (fan; bearing, valve, slider) [Dohi et al., 2022] | Fan experiments, generalization, machine-interference noise | normal / abnormal |
| Bojnord induction-motor sound dataset | Multi-class motor faults | normal + 5 fault classes |

### Split

Each dataset is split **once**, stratified by machine ID (or section) and class, into a development pool (90 %; 80 % for Bojnord) and a **locked test set**, before any statistic is computed. Design decisions use stratified five-fold cross-validation on the development pool, with 15 % of each training fold held out for early stopping and threshold selection.

---

## 2. Signal Representation

| Setting | Value |
|---|---|
| Sampling rate | 16 kHz, mono |
| Clip length | 10 s (crop or wrap-pad) |
| STFT | Hann window, 2048 samples, hop 512 |
| Mel filterbank | 128 bands, 20 Hz – 8 kHz |
| Frames | 313 |
| Augmentation (training only) | random 6-s crop; frequency and time masks (12 / 40), each with probability 0.5 |

---

## 3. Training Configuration

| Setting | FNL-CNN / ablations |
|---|---|
| Initialization | random (trained from scratch) |
| Optimizer | AdamW, linear warm-up + cosine decay |
| Peak LR / weight decay | 2e-3 / 1e-2 |
| Epochs (minimum / patience) | 60 (15 / 12) |
| Warm-up epochs | 5 |
| Batch size | 32 (16 for Bojnord) |
| Loss | cross-entropy with square-root inverse-frequency class weights + label smoothing 0.05 |
| Decision | fault probability vs. threshold tuned on the validation split |
| Hardware | 2 × NVIDIA T4, mixed precision |

---

## 4. Main Results

### Locked test set (three seeds, mean)

| Model | Pump F1 | Fan F1 | Bojnord macro-F1 |
|---|---:|---:|---:|
| ResNet-18 (ImageNet) | 0.938 | 0.799 | – |
| FNL-CNN without RA-FreqNorm | 0.951 | 0.856 | 0.859 |
| **FNL-CNN (proposed)** | **0.955** | **0.876** | 0.773 |

### Robustness under added noise (locked pump + fan, 8 noisy versions)

| Model | Params | F1 | AUC |
|---|---:|---:|---:|
| TinyCNN-SE | 0.10 M | 0.479 | 0.861 |
| ResNet-18 | 11.2 M | 0.546 | 0.861 |
| EfficientNetV2-S (Sun) | 20.2 M | 0.657 | 0.920 |
| FNL-CNN, per-band standardization | 0.42 M | 0.573 | 0.884 |
| **FNL-CNN + RA-FreqNorm** | **0.42 M** | **0.675** | **0.944** |

Replication with five new seeds and a new noise realization: F1 0.557 → 0.703, AUC 0.885 → 0.933 (10 of 10 trainings).

### Cross-SNR (train at one SNR, test the same recordings at another)

| Model | Mean F1, 6 mismatched pairs |
|---|---:|
| ResNet-18 | 0.676 |
| FNL-CNN without RA-FreqNorm | 0.744 |
| **FNL-CNN** | **0.779** |
| FNL-CNN, multi-condition training (all SNRs) | **0.973** |

### Edge deployment

| Metric | Value |
|---|---:|
| FP32 / INT8 model size | 1.66 MB / 0.61 MB |
| CPU latency, PyTorch FP32 (1 thread, batch 1) | 8.7 ms per clip |
| CPU latency, ONNX Runtime INT8 | 4.5 ms per clip |
| RA-FreqNorm cost | 0.7 ms per clip |

See the paper for all 19 tables, significance tests and the comparison with ten published models.

---

## 5. Repository Structure

```text
FNL-CNN/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md                     # where to download MIMII, MIMII-DG, Bojnord
│
├── notebooks/
│   ├── 01_problem_evidence/          # Problems 1–3: Figs. 1–4, Table II
│   ├── 02_fnl_cnn_main/              # FNL-CNN + ablations: CV, locked test, cross-SNR, cost, XAI
│   ├── 03_published_baselines/       # re-implemented published models (Table XIII)
│   ├── 04_robustness_and_proof/      # added noise, transfer, interference, PCEN/CMVN, replication
│   ├── 05_mimii_dg_generalization/   # MIMII-DG bearing / valve / slide rail (Table XII)
│   └── 99_development_archive/       # earlier exploratory notebooks (not needed to reproduce)
│
├── results/                          # CSV/JSON outputs written by the notebooks
│
├── figures/
│   ├── main/                         # Fig1.png … Fig23.png
│   └── supplementary/                # FigS1.png … FigS3.png
│
└── paper/                            # preprint / accepted version (added after acceptance)
```

### Notebook → paper mapping

| Notebook | Reproduces |
|---|---|
| `01_problem_evidence/fnl_ps.ipynb`, `fnl_pse.ipynb` | Figs. 1–4, Table II |
| `02_fnl_cnn_main/fnl_final.ipynb` | Tables VII–XI, Figs. 9–17 |
| `03_published_baselines/fnl_pub.ipynb`, `fnl_tcse.ipynb` | Table XIII |
| `04_robustness_and_proof/fnl_next.ipynb` | Added noise, fault scarcity, replication (Tables XIV–XVII, Figs. 18–21) |
| `04_robustness_and_proof/fnl_proof.ipynb` | Transfer, machine interference, PCEN/CMVN (Table XVIII, Fig. 22) |
| `04_robustness_and_proof/fnl_vs_freqaffnet*.ipynb` | Table XIX, Fig. 23 |
| `05_mimii_dg_generalization/dgx_ra.ipynb`, `dgx_extend.ipynb` | Table XII |

---

## 6. Quick Start

```bash
git clone https://github.com/<your-username>/FNL-CNN.git
cd FNL-CNN
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the datasets as described in [`data/README.md`](data/README.md).
2. Set `DATA_ROOT` in the first cell of each notebook to your dataset folder.
3. Run the notebooks in folder order (`01` → `05`). Each notebook writes its tables to `results/` and its figures to `figures/`.

The experiments were run on Kaggle with 2 × NVIDIA T4 GPUs. Each notebook also runs on a single GPU with a longer runtime.

---

## 7. Reproducibility

- Fixed seeds for Python, NumPy and PyTorch; deterministic cuDNN where available.
- Splits are created once and saved, so every model sees identical folds and the same locked test set.
- FNL-CNN and its ablation share code, splits and seeds, so their paired difference isolates RA-FreqNorm.
- Exact runtimes vary with GPU, CUDA and PyTorch versions.

---

## 8. Limitations

- One locked split with three seeds; RA-FreqNorm and K = 4 were chosen on the same data (a separate replication with new seeds and noise is included).
- Noise robustness is tested with added and recorded background noise, not with new field recordings.
- Unseen machine units and the DCASE two-microphone setting are not addressed.
- Latency was measured on an x86 CPU, not on microcontrollers.

---

## Citation

If you use this code or the RA-FreqNorm module, please cite:

```bibtex
@article{chowdhury_fnlcnn,
  title   = {FNL-CNN: A Lightweight Convolutional Network With Reference-Anchored Frequency Normalization for Noise-Robust Acoustic Fault Classification of Industrial Machines},
  author  = {Chowdhury, Avijit and Islam, Md. Saiful and Zabin, Mahe},
  journal = {Discover Applied Sciences},
  note    = {Under review},
  year    = {2026}
}
```

---

## Contact

- Avijit Chowdhury, Chittagong University of Engineering & Technology (CUET) — 24mete701@student.cuet.ac.bd
- Mahe Zabin, Woosong University — mahezabin@wsu.ac.kr

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). The datasets keep their own licenses.

<div align="center">

### FNL-CNN
**Lightweight · Noise-robust · Parameter-free normalization · Edge-ready**

</div>
