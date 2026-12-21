# Current Code — Research Package

**Detection of Sybil and Malicious Clients in Federated Learning Using Gradient-Based Feature Engineering**

This folder is the research-paper codebase. There is **no web UI**. Every run writes tables, matrices, graphs, and round-by-round explanations you can cite or put in an appendix.

It addresses the review feedback on the earlier “New Code” prototype:

| Review ask | How this package answers it |
|---|---|
| Good accuracy / clear results, not a fancy UI | CLI + CSV/MD tables + PNG figures under `--out` |
| Add another dataset and test | Built-in: MNIST, Fashion-MNIST, KMNIST, CIFAR-10, CIFAR-100; `compare` runs ≥3 |
| Which client is Non-IID **without accessing data** | Default `non_iid.source = estimated` (output-layer bias → class skew) |
| Why clients are removed; statistics / matrix | Feature + signal matrices per round; explanation text per client |
| How the 4 gradient parameters change for attackers | `magnitude`, `variance`, `cosine`, `distance` logged raw + as anomaly scores |
| Simple graphs / tables / matrices | `figures/`, `round_metrics.md`, `matrices/*.csv`, `explanations_all.txt` |

Core algorithms are the hardened detection stack (absolute scoring, additive Sybil evidence, bounded Non-IID tolerance, Sybil payloads). The packaging is research-first.

---

## 1. Research claim in one sentence

> An unusual gradient is **not** automatically malicious: Non-IID clients can look different for legitimate reasons. We estimate heterogeneity **without raw data**, give bounded tolerance to magnitude/distance anomalies, and remove a client only when multi-feature anomaly evidence (plus optional coordination) crosses a threshold.

---

## 2. How Non-IID is detected **without accessing client data**

The server never sees images or labels. Default mode is **`estimated`**:

1. Take the client’s **output-layer bias update** (already in the model delta).
2. For cross-entropy, bias gradients relate to `(predicted_prob − local_class_frequency)`.
3. Softmax-rescale the bias delta → approximate local class distribution.
4. Compute **Jensen–Shannon divergence** vs the federation’s global class prior → Non-IID severity in `[0, 1]`.

References / related ideas: weight-divergence measures of Non-IID (Zhao et al.), privacy-preserving Non-IID quantification via aggregated statistics / sketches (e.g. distribution sketches, encrypted CDFs), and model-update similarity as a heterogeneity signal. Our estimator is deliberately **lightweight and deployable**: it uses only the update the server already receives.

| Source | Uses private labels? | Role in a paper |
|---|---|---|
| `estimated` (**default**) | No | Claimed deployable method |
| `oracle` | Yes (simulation only) | Upper-bound / ablation |
| `self_reported` | Client may lie | Attack-surface study |
| `none` | N/A | Ablation: no Non-IID awareness |

True JS divergence from the simulated partition is still **logged for evaluation** (`true_non_iid`) but is **not** fed into decisions when `source=estimated`.

---

## 3. How removal works (the “matrix” story)

Each round:

1. Stack client updates → compute the **4 features** (and optional extras).
2. Compare each feature to a **robust median reference** → per-signal anomaly scores (matrix: clients × signals).
3. Apply **bounded Non-IID tolerance** to magnitude/distance only.
4. Weighted sum → **base score**.
5. Pairwise **cosine similarity matrix** → coordinated groups → additive coordination evidence.
6. `final = clip(base + boost × coordination)`.
7. If `final ≥ malicious_threshold` → `malicious` or `sybil` → **excluded from FedAvg**.
8. `non_iid_benign` / `suspicious` / `benign` are **kept** by default.

Artefacts:

- `matrices/feature_matrix_round_R.csv` — raw features  
- `matrices/signal_matrix_round_R.csv` — anomaly scores after robust z / normalisation  
- `matrices/similarity_round_R.csv` (+ PNG heatmap)  
- `explanations/round_RR.txt` — prose reason for every client  

---

## 4. Install

```bash
cd "Current Code"
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Datasets download automatically into `./data`.

---

## 5. Run

### One experiment (recommended first)

```bash
python main.py run --preset hidden_sybil --out ./results/hidden_sybil -v
```

### Explicit dataset + privacy-preserving Non-IID

```bash
python main.py run --dataset fashion_mnist --non-iid-source estimated --seed 42 --out ./results/fmnist -vv
```

### Cross-dataset comparison (≥3 datasets)

```bash
python main.py compare --datasets mnist,fashion_mnist,cifar10 --num-rounds 8 --out ./results/compare
```

Writes `comparison.md`, `comparison.csv`, `comparison.png`, plus a full report folder per dataset.

### Re-print explanations later

```bash
python main.py explain --events ./results/hidden_sybil/events.json --round 5
```

### List presets / schema

```bash
python main.py presets
python main.py schema > schema.json
```

---

## 6. What each output file is for

| Path | Use in the paper |
|---|---|
| `SUMMARY.md` / `summary.json` | Headline numbers |
| `round_metrics.md` | Per-round accuracy, loss, P/R/F1/FPR table |
| `client_decisions.csv` | Every client every round (features + scores + labels) |
| `matrices/*` | Feature / signal / similarity / confusion matrices |
| `explanations_all.txt` | “Why was client X flagged / kept?” |
| `figures/accuracy_loss.png` | Global learning curve |
| `figures/detection_rates.png` | Detection recall / F1 / FPR |
| `figures/heterogeneity_vs_score.png` | Core claim plot |
| `figures/non_iid_estimated_vs_true.png` | Estimator fidelity (eval only) |
| `events.json` | Full reproducible log |

---

## 7. Pipeline (modules)

```
main.py
  → research.runner          federated rounds
  → research.datasets/data   MNIST / Fashion / KMNIST / CIFAR / custom
  → research.client/attacks  local train + label-flip / scale / Sybil payload / …
  → research.features        4(+n) gradient features + Non-IID estimate
  → research.detection       PCA-ready features, K-Means (descriptive), Isolation Forest,
                             multi-feature score, Non-IID tolerance, Sybil groups
  → research.aggregation     FedAvg (or median / trimmed_mean / Krum) after filtering
  → research.metrics         accuracy / F1 / detection P/R/F1 / FPR
  → research.explain         human reasons
  → research.report          tables, matrices, graphs
  → research.compare         multi-dataset sweep
```

Classifications: `benign` | `non_iid_benign` | `suspicious` | `malicious` | `sybil`.  
Only `malicious` and `sybil` are removed by default.

---

## 8. Suggested paper experiments

1. **Control (no attackers):** `--preset no_attack_false_positives` — every flag is an FPR.  
2. **Extreme Non-IID, no attackers:** `--preset extreme_heterogeneity` — does unusual-but-honest get punished?  
3. **Hidden Sybil:** `--preset hidden_sybil` — coordination must add evidence.  
4. **Cross-dataset:** `main.py compare` on MNIST / Fashion-MNIST / CIFAR-10.  
5. **Ablation:** `--non-iid-source none` vs `estimated` vs `oracle` (same seed).

---

## 9. Methodological honesty

- Detection metrics use **simulated attacker IDs for evaluation only**; the detector never receives them.  
- Bias-based Non-IID estimation is an **approximation** (momentum / multi-epoch blur). Report estimated-vs-true plots; do not claim perfect recovery of label distributions.  
- Thresholds (`malicious_threshold=0.62`, Sybil similarity, etc.) should be justified with a threshold sweep / validation protocol for camera-ready claims.  
- This is a **research simulator**, not a production IDS.

---

## 10. Relation to other folders

| Folder | Role |
|---|---|
| `New code/` | Early linear prototype (MNIST-only, oracle Non-IID, Sybil payload bug) |
| `fedsec/` + root `main.py` | Full simulator including optional web control panel |
| **`Current Code/`** | **Use this for the paper** — same science, research outputs, no UI |
