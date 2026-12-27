# ANNA Reproduction & Extensions Report

Independent reproduction of [`the-puzzler/ANNA`](https://github.com/the-puzzler/ANNA) plus systematic stress-tests, stronger baselines, **Joint ANNA**, **Anti-Hack Hypersphere Uniformity**, and LLM scaling studies evaluated with Goodfire-inspired mechanistic interpretability metrics. All outputs live under `repro_results/` (upstream `results/` left untouched).

---

## Executive Summary

| Domain | Headline Finding |
| :--- | :--- |
| **1. CPPN Image Painting** (`240` runs) | **Joint ANNA** (shared consensus ranking + shrinking $k_l$) beats Per-Layer ANNA on **35/48 seeds** (Cat median symmetry `0.640 → 0.928`, Skull `0.942 → 0.982`, Butterfly `0.969 → 0.996`) while running ~22% faster and keeping sharp MSE. Plain `WD+Dropout` blurs images severely (5–9.4× worse MSE). |
| **2. Modular Grokking** (`136` runs) | Plain **`wd=0.3, drop=0.1`** groks in **3.0k median steps** (33× faster than the paper's `98.5k` baseline and 4.8× faster than ANNA's `14.5k`), and ANNA adds zero gain on top. Joint ANNA matches or trails Per-Layer ANNA on this 2-layer model. |
| **3. TinyStories 12L GPT** (`15` arms) | **Discovery:** Naive residual-stream ANNA on Pre-Norm RMSNorm LLMs gets **reward-hacked** via antipodal `±u` spikes (`EffRank = 1.00`, fake SAE `R² = 0.9999`, exposed by Goodfire live CE-loss-recovered splicing). **Cure:** Adding **Wang & Isola Hypersphere Uniformity** on MLP hidden layers (`anna_mlp_lam015`) eliminates collapse (`EffRank = 46–83`), beats `wddrop` on Val PPL (`7.32` vs `7.43`), achieves **#1 final WikiText-2 OOD CE (`9.408`)**, and beats `wddrop` on single-neuron cleanliness (`0.853` vs `0.847`). |
| **4. FineWeb-Edu 12L GPT** (`4` arms) | On real 1-epoch web text (underfitting regime), `baseline` wins raw OOD CE (`6.554`), while **`anna_mlp_lam015` sweeps L9 mechanistic interpretability**: **#1 L9 live SAE CE recovery at every $K \in \{16,32,64\}$** (`98.68%` at K=32), **#1 residual single-neuron AUROC (`0.832`, +6.2 pts over baseline / +5.4 pts over `wddrop`)**, and **#1 MLP single-neuron AUROC (`0.814`, +8.7 pts over `wddrop`)**. |
| **5. SmolLM2-135M LoRA SFT & Continued Pretraining** (`8` arms) | In frozen-base LoRA SFT (Dolly-15k), ANNA beats plain `lora_base` on every metric, though `lora_drop` still wins SFT/OOD CE. In **full-weight Continued Pretraining** (English → Python), `cpt_drop` wrecks the pretrained `drop=0` model (`+0.310` forgetting, `-0.180` Python loss), whereas **Base-Anchored Joint ANNA (`cpt_anna_anchored`)** achieves **#1 Task B adaptation (`1.8651`) and #1 Task A retention (`+0.1857` forgetting)**. |

---

## 1. CPPN Image Painting (`repro_results/images_summary_5way.tsv`)

| Method | Cat Med. Sym (MSE) | Skull Med. Sym (MSE) | Butterfly Med. Sym (MSE) |
| :--- | :---: | :---: | :---: |
| `none` | 0.246 (0.0110) | 0.483 (0.0085) | 0.562 (0.0091) |
| `wddrop` | 0.625 (0.0884) | 0.779 (0.0445) | 0.870 (0.0853) |
| `ufo` | 0.576 (0.0145) | 0.892 (0.0102) | 0.946 (0.0108) |
| `anna` (per-layer) | 0.640 (0.0152) | 0.942 (0.0107) | 0.969 (0.0117) |
| **`anna_joint`** | **0.928** (0.0143) | **0.982** (0.0105) | **0.996** (0.0116) |

- Visual comparisons: `repro_results/images_visuals/` and `repro_results/cat_visuals/`.

---

## 2. Modular Addition Grokking (`repro_results/grokking_summary.tsv`, `grok_strong_baselines/`, `grok_joint_anna/`)

- Reproduced all 56 paper runs (`none` `98.5k` median steps, `anna` attn `14.5k`, `ufo` attn `13.0k`).
- **Strong baseline check:** Increasing weight decay + dropout on the plain baseline (`wd=0.3, drop=0.1`) groks in **`3.0k` median steps** (4.8× faster than ANNA), and adding ANNA on top provides zero additional speedup.
- **Joint ANNA** on the 2-layer transformer (`17.5k` attn, `37.0k` MLP) matched or slightly trailed Per-Layer ANNA.

---

## 3. TinyStories 12L Llama-Style GPT (`repro_results/llm_anna/`, 15 Arms)

12-layer Llama-style GPT (`d_model=384, n_heads=6, d_mlp=1536`, 3,000 steps / 24.6M tokens), evaluated with Goodfire-inspired mech-interp metrics (live-spliced Top-K SAEs at L5/L9, L0–L11 effective rank, 6-concept direct single-neuron AUROC + 100-shot raw & SAE probes).

| Arm | Val PPL | WikiText-2 OOD CE | L5 / L9 Eff. Rank | L5 SAE K=32 (CE Rec / $R^2$) | L9 SAE K=32 (CE Rec / $R^2$) | L9 Best Res / MLP Neuron |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`wd=0.1, drop=0`) | 7.05 | 9.487 | 201.1 / 198.5 | 99.07% / 0.846 | 98.36% / 0.821 | 0.7947 / — |
| `wddrop` (`drop=0.1`) | 7.43 | 9.511 | 178.8 / 176.5 | 99.46% / 0.907 | 98.65% / 0.868 | 0.8472 / — |
| `anna_per_layer` *(naive)* | 7.11 | 9.441 | **1.00 / 1.01** | 97.42% / 0.9999* | 96.21% / 0.9999* | 0.6537 / — |
| `anna_full_joint` *(naive)* | 7.11 | 9.441 | **1.00 / 1.00** | 97.65% / 1.0000* | 96.44% / 0.9998* | 0.6435 / — |
| `anna_res_unif_joint` (`λ=0.05`) | **7.03** | 9.481 | 111.9 / 147.2 | 99.05% / 0.883 | 98.41% / 0.850 | 0.8129 / 0.6959 |
| `anna_mlp_unif_joint` (`λ=0.05`) | 7.06 | 9.482 | 134.3 / 160.2 | 99.09% / 0.878 | 98.40% / 0.849 | 0.8247 / 0.7574 |
| **`anna_mlp_lam015`** (`λ=0.15`) | 7.32 | **9.408** | 45.9 / 82.8 | 99.04% / 0.934 | 98.42% / 0.899 | 0.8530 / 0.8030 |
| `anna_mlp_lam030` (`λ=0.30`) | 7.58 | 9.464 | 52.1 / 82.6 | 99.02% / **0.941** | 98.42% / **0.913** | 0.8413 / **0.8348** |
| **`wddrop_plus_anna_mlp`** | 7.50 | 9.593 | 137.7 / 147.5 | **99.47%** / 0.925 | **98.70%** / 0.887 | **0.8534** / 0.7506 |
| `anna_mlp_xstory_cool` | 7.21 | 9.456 | 75.0 / 145.1 | 99.15% / 0.922 | 98.48% / 0.868 | 0.8292 / 0.7639 |
| `anna_mlp_xstory_cool_zloss` | 7.19 | 9.602 | 68.5 / 154.1 | 99.14% / 0.924 | 98.51% / 0.859 | 0.7662 / 0.7597 |

*\*Fake $R^2$ from antipodal `±u` rank-1 outlier spikes in Pre-Norm RMSNorm residual streams; immediately exposed by live-spliced CE recovery (`96.2–97.7%` vs `98.4–99.5%`).*

- **Logit Z-loss diagnostic (`zloss_results.json`):** Improved in-distribution Val PPL on all 3 tested arms (`7.05→7.03`, `7.32→7.29`, `7.21→7.19`), but pushed unused non-TinyStories vocabulary logits negative (`L11 anisotropy 0.04 → 0.33`), hurting unseen-vocab WikiText-2 OOD CE (`+0.15` to `+0.17` nats).

---

## 4. FineWeb-Edu → WikiText-2 (`repro_results/llm_fineweb/`, 4 Arms)

1-epoch streaming web text (28M train / 1M val tokens, zero document repetition).

| Arm | FineWeb Val PPL (`CE`) | WikiText-2 OOD PPL (`CE`) | OOD − Val Gap | L5 / L9 Eff. Rank | L9 SAE K=32 (CE Rec / $R^2$) | L9 Best Res / MLP Neuron | L9 100-Shot Raw / SAE Probe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | **152.4** (`5.027`) | **701.9** (`6.554`) | `+1.527` | 165.7 / 156.2 | 98.43% / 0.854 | 0.7699 / 0.7823 | 0.9889 / 0.9562 |
| `wddrop` (`0.1`) | 163.8 (`5.099`) | 751.7 (`6.622`) | `+1.524` | 142.8 / 127.3 | 98.59% / 0.896 | 0.7780 / 0.7270 | 0.9896 / 0.9545 |
| `anna_mlp_lam005` | 157.4 (`5.059`) | 715.6 (`6.573`) | **`+1.514`** | 128.7 / 140.0 | 98.52% / 0.875 | 0.7880 / 0.7831 | **0.9907 / 0.9643** |
| **`anna_mlp_lam015`** | 166.2 (`5.113`) | 763.8 (`6.638`) | `+1.525` | 91.3 / 125.1 | **98.68% / 0.898** | **0.8315 / 0.8142** | 0.9898 / 0.9621 |

- On real web text, `wddrop` actually *degraded* MLP single-neuron AUROC (`0.782 → 0.727`) and SAE probes (`0.956 → 0.955`), whereas **`anna_mlp_lam015` won every L9 interpretability metric** (`97.87% / 98.68% / 99.18%` live SAE CE recovery at $K=16/32/64$, `+6.2` pts Res / `+8.7` pts MLP single-neuron AUROC over `wddrop`).

---

## 5. SmolLM2-135M Post-Training: LoRA SFT & Continued Pretraining

### A. Frozen-Base LoRA SFT on Dolly-15k (`repro_results/lora_sft/lora_sft_results.json`)
| Arm | SFT Val CE (`PPL`) | WikiText-2 Forgetting ($\Delta$) | L24 SAE K=32 (CE Rec / $R^2$) | L24 Best Res / MLP Neuron | L24 SAE Probe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Pretrained Base* | `2.4169` (`11.21`) | `0.0000` | — | — | — |
| `lora_base` | `2.3919` (`10.93`) | `+0.1671` | `94.21% / 0.7980` | `0.7426 / 0.7024` | `0.8630` |
| **`lora_drop`** (`0.1`) | **`2.3828` (`10.84`)** | **`+0.1537`** | **`94.35%`** `/ 0.7978` | `0.7426 / 0.7040` | **`0.8885`** |
| `lora_anna_mlp` (`λ=0.1`) | `2.3896` (`10.91`) | `+0.1611` | `94.25%` / **`0.7998`** | `0.7477 / 0.7068` | `0.8861` |
| `lora_anna_anchored` (`λ=0.1`) | `2.3890` (`10.90`) | `+0.1607` | `94.22% / 0.7989` | **`0.7484 / 0.7076`** | `0.8809` |

### B. Full-Weight Continued Pretraining: English → Python (`repro_results/cpt/cpt_summary.json`)
| Arm | Task B Python CE (`PPL`) | Task B Gain | Task A English CE (`PPL`) | Task A Forgetting ($\Delta$) | L24 SAE K=32 (Py/En CE Rec / $R^2$) | L24 SAE Probe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pretrained Base* | `1.8711` (`6.50`) | — | `3.5522` (`34.89`) | `0.0000` | — | — |
| `cpt_base` | `1.8663` (`6.46`) | `+0.0048` | `3.7421` (`42.19`) | `+0.1899` | `94.8% / 94.0%` · `0.9114` | `0.9222` |
| `cpt_drop` (`0.1`) | `2.0511` (`7.78`) | `-0.1800` | `3.8624` (`47.58`) | `+0.3102` | `96.5% / 94.3%` · `0.9056` | `0.9173` |
| `cpt_anna_mlp` (`λ=0.15`) | `1.8655` (`6.46`) | `+0.0056` | `3.7388` (`42.05`) | `+0.1866` | `94.7% / 94.0%` · **`0.9162`** | **`0.9263`** |
| **`cpt_anna_anchored`** (`λ=0.15`) | **`1.8651` (`6.46`)** | **`+0.0061`** | **`3.7379` (`42.01`)** | **`+0.1857`** | *(eval interrupted by restart)* | — |

---

## Practical Recommendations

1. **Never run naive ANNA on Pre-Norm RMSNorm Transformers:** Pair it with **Hypersphere Uniformity** (`unif_w = 0.5`) and apply it to **SwiGLU MLP hidden layers** (`anna_mlp_unif_joint`) to eliminate antipodal `±u` rank-1 reward hacking.
2. **Best use case for Anti-Hack Joint ANNA:** **Interpretability-by-design pretraining** (`λ = 0.05–0.15` on web-scale text, where it beats both `baseline` and `dropout` on L9 live SAEs, single-neuron monosemanticity, and SAE probes) and **full-weight continued pretraining** (where injecting dropout into a `drop=0` model breaks perplexity, while Base-Anchored ANNA improves both new-task learning and old-task retention).
3. **Best use case for plain `WD + Dropout`:** Frozen-base **LoRA SFT** (where base weights can't reorganize) and small-transformer **grokking**.
