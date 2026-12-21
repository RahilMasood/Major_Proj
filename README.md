# Federated Learning — Sybil & Malicious Client Detection

**Detection of Sybil and Malicious Clients in Federated Learning Using Gradient-Based Feature Engineering**

Command-line research package: federated training, gradient-based anomaly detection, and paper-ready artefacts (tables, matrices, figures, round-by-round explanations). There is **no web UI**.

| Review / demo need | How this project addresses it |
|---|---|
| Clear metrics, not a fancy UI | CLI writes CSV/MD/PNG under `--out` |
| Multiple datasets | MNIST, Fashion-MNIST, KMNIST, CIFAR-10, CIFAR-100 |
| Non-IID without raw client data | Default `non_iid.source = estimated` (output-layer bias → class skew) |
| Explain removals | Feature/signal matrices + `explanations_all.txt` per client |
| Four gradient signals | `magnitude`, `variance`, `cosine`, `distance` logged and scored |
| Graphs for report | `figures/`, `round_metrics.md`, `matrices/*.csv` |

> **Quick start:** see **[INSTRUCTIONS.txt](./INSTRUCTIONS.txt)** for numbered install and run steps (suitable for submission checklists).

---

## Table of contents

1. [Prerequisites](#1-prerequisites)
2. [Project layout](#2-project-layout)
3. [Installation](#3-installation)
4. [Step-by-step execution](#4-step-by-step-execution)
5. [Configuration](#5-configuration)
6. [CLI reference](#6-cli-reference)
7. [Output artefacts](#7-output-artefacts)
8. [Research overview](#8-research-overview)
9. [Suggested experiments](#9-suggested-experiments)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Prerequisites

| Requirement | Details |
|---|---|
| **Python** | 3.10 or newer (3.11–3.12 recommended) |
| **pip** | Package installer (included with Python) |
| **Virtual env** | Strongly recommended (`venv`) |
| **Network** | First run downloads datasets via `torchvision` |
| **GPU** | Optional; `device: auto` uses CUDA when available |
| **Disk** | ~2 GB for env, datasets, and typical `results/` |

**Dependencies** (from `requirements.txt`):

- `numpy` ≥ 1.24  
- `torch` ≥ 2.0, `torchvision` ≥ 0.15  
- `scikit-learn` ≥ 1.3  
- `matplotlib` ≥ 3.7  
- `pydantic` ≥ 2.6  

No database, Docker, or Node.js is required.

---

## 2. Project layout

```
Major Project Code/
├── main.py              # CLI entry point
├── requirements.txt
├── README.md
├── INSTRUCTIONS.txt     # Step-by-step run guide (plain text)
├── configs/             # Example JSON run configs
├── research/            # FL simulator + detection pipeline
├── data/                # Created automatically (dataset cache)
└── results/             # Created by experiments (--out)
```

**Pipeline (modules under `research/`):**

```
main.py → runner → datasets/data → client/attacks → features → detection
       → aggregation → metrics → explain → report → compare / paper_suite
```

---

## 3. Installation

### 3.1 Open a terminal in the project root

Folder that contains `main.py`.

**Windows (PowerShell):**

```powershell
cd "C:\Users\HP\Desktop\Major Project\Final Documents\Major Project Code"
```

**Linux / macOS:**

```bash
cd "/path/to/Major Project Code"
```

### 3.2 Create and activate a virtual environment

```bash
python -m venv .venv
```

| OS | Activate |
|---|---|
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows CMD | `.venv\Scripts\activate.bat` |
| Linux / macOS | `source .venv/bin/activate` |

### 3.3 Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a **CUDA-enabled** PyTorch build (faster CIFAR experiments), follow [pytorch.org](https://pytorch.org) for your platform, then install remaining packages from `requirements.txt` if needed. The code runs on **CPU** without changes.

### 3.4 Verify

```bash
python main.py presets
```

You should see named presets (`quick_smoke`, `hidden_sybil`, …) with descriptions and no error trace.

Datasets download on first use into `./data` (listed in `.gitignore`).

---

## 4. Step-by-step execution

### Step A — Smoke test (fast wiring check)

```bash
python main.py run --preset quick_smoke --out ./results/smoke -v
```

Check `results/smoke/SUMMARY.md` and `results/smoke/figures/accuracy_loss.png`.

### Step B — Primary demo (hidden Sybil)

```bash
python main.py run --preset hidden_sybil --out ./results/hidden_sybil -v
```

### Step C — Dataset + privacy-preserving Non-IID

```bash
python main.py run --dataset fashion_mnist --non-iid-source estimated --seed 42 --out ./results/fmnist -vv
```

`cifar10` accepts the alias `sifaton` (same dataset).

### Step D — JSON config

```bash
python main.py run --config configs/sybil_and_noniid.json --out ./results/from_config -v
```

Other samples: `configs/smoke_adaptive.json`, `configs/paper_sybil_noniid.json`.

### Step E — Cross-dataset comparison (≥3 datasets)

```bash
python main.py compare --datasets mnist,fashion_mnist,kmnist,cifar10 --num-rounds 8 --out ./results/compare
```

Produces `comparison.md`, `comparison.csv`, `comparison.png`, plus full per-dataset reports.

### Step F — Full paper suite (long run)

```bash
python main.py paper_suite --out ./results/paper_suite
```

| Flag | Purpose |
|---|---|
| `--quick` | 3 rounds, 1 repeat — smoke only, not paper numbers |
| `--skip-cifar` | Omit CIFAR-10 runs |
| `--skip-compare` | Skip cross-dataset compare step |
| `--repeats 3` | Multi-seed statistics (default 3) |

Read `results/paper_suite/PAPER_MANIFEST.md` when finished.

### Step G — Re-print explanations

```bash
python main.py explain --events ./results/hidden_sybil/events.json --round 5
```

---

## 5. Configuration

All tunables live in a single **RunConfig** model (`research/config.py`). The CLI merges sources in this order:

1. `--preset` (partial config from `research/presets.py`)  
2. `--config` JSON file  
3. Flags: `--dataset`, `--seed`, `--num-clients`, `--num-rounds`, `--non-iid-source`  
4. `--set dotted.path=value` (JSON literals, e.g. `detection.threshold_mode=fixed`)

**Inspect schema and defaults:**

```bash
python main.py schema > schema.json
python main.py defaults
```

### Key settings

| Setting | Default | Meaning |
|---|---|---|
| `device` | `auto` | `cpu`, `cuda`, `mps`, or auto-detect |
| `data.dataset` | `mnist` | Built-in name or `npz` / `image_folder` + `custom_path` |
| `data.data_dir` | `./data` | Dataset cache directory |
| `data.split` | `dirichlet` | `iid`, `shard`, or `dirichlet` heterogeneity |
| `detection.non_iid.source` | `estimated` | No raw labels on server (deployable mode) |
| `aggregation.filter_labels` | `malicious`, `sybil` | Removed from FedAvg each round |
| `seed` | random if omitted | Fixed integer for reproducibility |
| `repeats` | `1` | Multiple seeds → mean ± std in summary |

**Non-IID sources:**

| Source | Private labels? | Use |
|---|---|---|
| `estimated` | No | Default; paper claim |
| `oracle` | Yes (simulation) | Upper bound / ablation |
| `self_reported` | Client-supplied | Attack-surface study |
| `none` | N/A | Ablation |

**Custom data:**

- `dataset: "npz"`, `custom_path: "/path/to/file.npz"` — arrays `x_train`, `y_train`, `x_test`, `y_test`  
- `dataset: "image_folder"`, `custom_path: "/root"` — `train/<class>/` and `test/<class>/`

---

## 6. CLI reference

```text
python main.py run          # one experiment
python main.py compare      # multi-dataset protocol
python main.py paper_suite  # batch paper experiments
python main.py presets      # list scenarios
python main.py schema       # JSON schema
python main.py defaults     # default RunConfig JSON
python main.py explain      # explanations from events.json
```

**`run` options:** `--preset`, `--config`, `--dataset`, `--non-iid-source`, `--seed`, `--num-clients`, `--num-rounds`, `--set`, `--out`, `-v` / `-vv`

**Named presets (use `python main.py presets` for full list):**

| Preset | Role |
|---|---|
| `quick_smoke` | Fast wiring test |
| `hidden_sybil` | Coordinated Sybil near consensus |
| `no_attack_false_positives` | Control — every flag is FPR |
| `extreme_heterogeneity` | Honest but severe Non-IID |
| `loud_scaler`, `stealthy_label_flip`, `backdoor`, … | Attack-specific scenarios |
| `legacy_baseline` | Older scoring behaviour for comparison |

---

## 7. Output artefacts

| Path | Purpose |
|---|---|
| `INDEX.md` | Start here after a run |
| `SUMMARY.md` / `summary.json` | Headline metrics, threshold justification |
| `round_metrics.md` | Per-round accuracy, loss, P/R/F1/FPR |
| `client_decisions.csv` | Per-client features, scores, labels |
| `matrices/feature_matrix_round_*.csv` | Raw gradient features |
| `matrices/signal_matrix_round_*.csv` | Anomaly scores |
| `matrices/similarity_round_*.csv` (+ PNG) | Pairwise coordination |
| `explanations_all.txt` | Natural-language reasons |
| `figures/accuracy_loss.png` | Global learning curve |
| `figures/detection_rates.png` | Detection metrics |
| `figures/heterogeneity_vs_score.png` | Core claim visualization |
| `figures/non_iid_estimated_vs_true.png` | Estimator vs ground truth (eval) |
| `events.json` | Full reproducible log |

**Classifications:** `benign` | `non_iid_benign` | `suspicious` | `malicious` | `sybil` — by default only `malicious` and `sybil` are excluded from aggregation.

---

## 8. Research overview

### Claim (one sentence)

An unusual gradient is **not** automatically malicious: Non-IID clients can differ legitimately. The server estimates heterogeneity **without raw data**, applies **bounded tolerance** to magnitude/distance anomalies, and removes a client only when multi-feature evidence (and optional coordination) crosses a threshold.

### Non-IID without client data (`estimated`)

1. Use the client’s **output-layer bias update** from the model delta.  
2. For cross-entropy, bias gradients relate to `(predicted_prob − local_class_frequency)`.  
3. Softmax-rescale → approximate local class distribution.  
4. **Jensen–Shannon divergence** vs global prior → severity in `[0, 1]`.

Ground-truth JS from the simulator is logged as `true_non_iid` for evaluation only; it is **not** used in decisions when `source=estimated`.

### Per-round detection

1. Stack updates → four (plus optional) gradient features.  
2. Robust median reference → per-signal anomaly scores (clients × signals).  
3. Bounded Non-IID tolerance on magnitude/distance.  
4. Weighted sum → base score; cosine similarity → Sybil groups → coordination boost.  
5. If `final ≥ malicious_threshold` → label `malicious` / `sybil` → excluded from FedAvg.

### Methodological notes

- Attacker IDs are for **evaluation metrics only**; the detector does not receive them.  
- Bias-based Non-IID estimation is an **approximation** — use `non_iid_estimated_vs_true` plots.  
- Thresholds should be justified with sweeps / validation for publication.  
- This is a **research simulator**, not a production IDS.

---

## 9. Suggested experiments

1. **Control:** `--preset no_attack_false_positives`  
2. **Extreme honest Non-IID:** `--preset extreme_heterogeneity`  
3. **Hidden Sybil:** `--preset hidden_sybil`  
4. **Cross-dataset:** `main.py compare` on MNIST / Fashion-MNIST / CIFAR-10  
5. **Ablation:** `--non-iid-source none` vs `estimated` vs `oracle` (same `--seed`)

---

## 10. Troubleshooting

| Issue | Suggestion |
|---|---|
| `python` not found | Install Python 3.10+ with PATH, or use `py -3.12` on Windows |
| Cannot activate venv on PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use CMD |
| Slow runs | `quick_smoke`, `--quick` on `paper_suite`, `--num-rounds 5`, GPU, or `data.train_fraction` |
| OOM | Lower `federation.batch_size` or `num_clients` via `--set` |
| Dataset download fails | Retry; check network; cache is under `./data` |

For a printable checklist, use **[INSTRUCTIONS.txt](./INSTRUCTIONS.txt)**.

---

## Licence / citation

Use this codebase and generated artefacts in your major-project report and viva. Cite the methodology and datasets (MNIST, Fashion-MNIST, KMNIST, CIFAR) per your institution’s guidelines.