# TC: teacher contraction

TC organises a network's internal representations without an external model. An EMA copy of the network (the teacher) picks each sample's nearest neighbours in every layer, and the network pulls those neighbours' normalised activations together. A variance floor stops neurons going flat.

```
loss        = task + λ · (contraction + 0.06 · floor)
contraction = mean over layers l, anchors a, teacher top-k_l neighbours b of ‖ĥ_a − ĥ_b‖²   (ĥ = L2-normalised layer activations)
floor       = mean over neurons of relu(0.25 − std)
k_l         = round(k_first · (k_last / k_first)^((l − 1) / (L − 1)))           (layer l = 1..L)
```

- **Teacher:** a snapshot of the network at step 1k, then an EMA (0.999).
- **Top-k depth schedule:** early layers contract over many neighbours (broad), deep layers over few (tight).
  - "Top-k 128 → 5" means k_first = 128 and k_last = 5. It is used everywhere in this repo.
  - On the 16-layer CPPN it gives 128, 103, 83, 67, 54, 43, 35, 28, 23, 18, 15, 12, 10, 8, 6, 5.
  - On the 2-layer transformer it gives 128, 5.
  - Code: `topk_schedule` in `tc/regularisers.py`.
- **Anchors:** 512 per step, each searched against a pool of 1,024 samples.
- **Strength λ:** ramps from 0 at step 1k to full at step 2k.

The baseline is the UFO from *Are UFOs Real?* (github.com/fl97inc/are-ufos-real), a selective autoencoder trained alongside the network.

### UFO baseline: changes from the paper

These settings are unchanged from the paper:
- the autoencoder: bottleneck 4, hidden 64, AE learning rate 1e-3;
- λ 0.3;
- selectivity 1 → 0.1 over 20k steps;
- 50k steps.

Four changes, found on the butterfly (8 seeds) and used for every CPPN result here:

| setting | paper | here | why |
|---|---|---|---|
| output clamp (saturation, value) | hard clamp | straight-through clamp | the hard clamp kills the gradient, and colour greys out: colour kept 2/8 → 8/8 |
| pixels per step | full image (65,536) | 4,096 | 10× faster; no loss once the clamp is straight-through |
| λ warm-up | off before 1k, full by 5k | full from step 0 | early layers become symmetric while they form: 6/8 seeds |
| initial weights | ×1 | ×0.5 | symmetry ≥ 0.9 on 8/8 seeds, independent of seed |

- **Shared changes:** the clamp, the pixel count and the init apply to every method here (TC, UFO and no regulariser). Only the λ warm-up change is specific to the UFO.
- **AE precision:** the AE also runs in bf16 for speed; its losses are within 2% of fp32.
- **Blind grades** (1–5, butterfly / apple / skull):

  | | butterfly | apple | skull |
  |---|---|---|---|
  | this version | 4.25 | 2.50 | 2.75 |
  | paper's settings | 3.00 | 1.75 | 1.75 |

- **Grokking:** uses the paper's code and settings unchanged.

## Results

### 1. Four-image comparison

`results/images_summary.tsv`, `results/images_per_seed.tsv`

- **Setup:** CPPNs (16 layers × 23 nodes) paint each image for 50k steps. Pairs share the same initial weights.
- **Seeds:** 16–31; the apple uses 16–79 (64 seeds), because whether it keeps its colour varies a lot from run to run.
- **TC:** λ 3, top-k 128 → 5 on every image. The floor is off on the apple, where it destroys the colour.
- **UFO:** the paper's recipe: bottleneck 4, λ 0.3, selectivity 1 → 0.1 over 20k steps.

Each cell is TC / UFO / no regulariser. Symmetry values are means; image MSE values are medians.

| image | symmetry | early-layer symmetry | image MSE (median) |
|---|---|---|---|
| butterfly | 0.95 / 0.91 / 0.83 | 0.91 / 0.81 / 0.75 | 0.0050 / 0.0059 / 0.0056 |
| skull | 0.89 / 0.78 / 0.67 | **0.93 / 0.78** / 0.66 | 0.0038 / 0.0040 / 0.0010 |
| cat | 0.61 / 0.62 / 0.35 | 0.63 / 0.70 / 0.52 | **0.0123 / 0.0138** / 0.0077 |
| apple | **0.98 / 0.94** / 0.84 | **0.94 / 0.90** / 0.83 | 0.048 / 0.051 / 0.063 |

- **Significant differences (paired by seed, Wilcoxon):** the cells in bold, all in TC's favour.
  - Skull, early-layer symmetry: TC ahead in 11/16 pairs, p = 0.025.
  - Cat, image MSE: TC lower in 14/16 pairs, p = 0.009.
  - Apple, symmetry: TC ahead in 45/64 pairs, p < 0.001.
  - Apple, early-layer symmetry: TC ahead in 35/64 pairs, p = 0.017.
  - No difference is significant in the UFO's favour.
- **Apple colour** (image MSE < 0.015): TC 19, UFO 17, no regulariser 0, out of 64 runs.
- **Pooled over all 112 pairs** (sign test):
  - symmetry: TC ahead in 67, p = 0.047;
  - early-layer symmetry: 62, p = 0.30;
  - image MSE: TC lower in 67, p = 0.047.
- **Failed runs are kept.** At this learning rate (3e-3, no decay), some runs diverge late (final MSE ≈ 0.3–0.4):
  - apple: 12 unregularised, 7 UFO and 1 TC run;
  - skull: 1 unregularised run.

**Summary:** with a single setting, TC organises the network at least as much as the UFO does, at the same or lower image error, with no second model.

### 2. Cat

`results/cat_stages.tsv`

Each method runs the same five stages:

1. **Organise:** train 8 seeds and continue the most symmetric.
2. **Polish twice:** lower the strength and decay the learning rate.
3. **Sparsify, then prune:** an edge log-sum penalty, then remove weak edges.
4. **Refine:** image loss only, with the wiring fixed.

Settings:

- **TC:** λ 3 → 1.5 → 0.6, top-k 128 → 5, sparsity 2e-5. Polish and sparsify at learning rate 1e-3: at 3e-3 TC's polish is unstable, and the final symmetry was 0.59.
- **UFO:** λ 0.1 → 0.05 → 0.02, sparsity 1.1e-5, learning rate 3e-3.
- **Both:** organise at learning rate 3e-3; refine at 1e-4.
- Sparsity is used only on the cat.

| | seed | image MSE | symmetry | early-layer symmetry | edges |
|---|---|---|---|---|---|
| TC, organised | 3 | 0.0112 | 0.84 | 0.90 | 8,096 |
| TC, final | 3 | 0.0092 | 0.85 | 0.95 | 777 |
| UFO, organised | 2 | 0.0123 | 0.85 | 0.80 | 8,096 |
| UFO, final | 2 | 0.0089 | 0.83 | 0.84 | 680 |

At about the same sparsity, the final TC cat matches the UFO cat on image error and is more symmetric, most clearly in the early layers.

### 3. Grokking

`results/grokking_summary.tsv`, `results/grokking_runs.tsv`

- **Task and code:** the paper's (x / y mod 97, 2-layer transformer, AdamW), 8 seeds per arm.
- **What is regularised:** the "=" token's attention weights in both layers, for both TC and the UFO.
- **TC settings:** λ 3, top-k 128 (layer 1) → 5 (layer 2), teacher snapshot at step 250. The floor is on the std relative to the layer's mean std.
- **Grok:** validation accuracy ≥ 99%.

Median steps to grok (min–max over runs that grokked):

| weight decay | arm | grokked | median steps (min–max) |
|---|---|---|---|
| 0.03 | weight decay only | 8/8 | 104,500 (82k–129k) |
| 0.03 | UFO, attention | 8/8 | 15,500 (8k–29k) |
| 0.03 | UFO, MLP | 8/8 | 30,000 (18k–64k) |
| 0.03 | **TC, attention** | 8/8 | **27,500** (15k–54k) |
| 0 | UFO, attention | 8/8 | 30,000 (8k–75k) |
| 0 | **TC, attention** | 7/8 by 200k | **122,500** (32k–165k) |

- With weight decay, TC groks 3.8× faster than weight decay alone, which puts it level with the UFO on the MLP and behind the UFO on attention.
- With no weight decay, the TC run that never grokked counts at the 200k cap.

## Reproduce

```
pip install -r requirements.txt
bash experiments/images.sh      # result 1
bash experiments/cat.sh         # result 2
git clone https://github.com/fl97inc/are-ufos-real third_party/are-ufos-real
bash experiments/grok.sh        # result 3
```

Each script writes its runs to `runs/` and its tables to `results/`. Training is chaotic, so a rerun matches these tables in distribution, not seed by seed.

## Files

| | |
|---|---|
| `tc/cppn.py` | CPPN, rendering, metrics |
| `tc/regularisers.py` | TC and the UFO |
| `tc/train.py` | trainer: TC, UFO or none, plus the cat's polish, sparsify, prune and refine stages |
| `grok/tc_grok.py` | grokking: the paper's code for the baseline and the UFO, and TC on the same representation |
| `experiments/` | one script per result |
| `analysis/`, `grok/summary.py` | turn runs into the `results/` tables |
| `data/` | the four target images |

**Metrics:**

- **Symmetry:** the mean |correlation| between each non-constant node's activation map and its mirror image, per layer, then averaged over layers.
- **Early-layer symmetry:** the same over layers 1–3.
