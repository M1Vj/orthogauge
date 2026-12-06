# ORTHOGAUGE

**Zero-Shot Cross-Family Jacobian-Space AI Text Detection via Procrustes-Aligned Tangent Geometry**

[![Version](https://img.shields.io/badge/version-1.1.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Pre-Registered](https://img.shields.io/badge/protocol-pre--registered-orange.svg)](PREREGISTRATION.md)

ORTHOGAUGE builds upon the Platonic Representation Hypothesis in Jacobian-Space ([`arXiv:2611.33304v1`](https://arxiv.org/abs/2611.33304)) to move beyond cross-family representation alignment into **zero-shot, training-free, first-order geometric AI text detection**. While relying solely on zero-order final-layer token probabilities is prone to ESL iso-perplexity false positives, instruction-chat collapse, and decoding-time entropy shaping (`EASE`), ORTHOGAUGE uses isolated-vocabulary Procrustes rotations and word-centered J-space probe kernels to compare **static-stripped intermediate-layer Jacobian sensitivity circuits** across fully disjoint transformer families.

> **Execution Status (Complete Stage-0 3-Family Falsification):** Primary artifacts including 4 P0 + 5 P1 adversarial audit fixes, an open-data spine of `5,972` documents (`600`-doc `group_id`-disjoint `199 dev / 401 gate` Stage-0 pilot), three-family exact `87%`-depth $`J_\ell`$ extraction, real-GPU Theorem 2 VJP verification (`< 1e-6` `fp32`), three-family cross-architecture alignment (`CKA_J` `0.8158`–`0.8510`), complete 3-pair 10,000-resample Stage-0 Kill-Gate evaluation (**unanimous 3/3 `HALT_H2_NULL`**), and all four publication figures have been confirmed through SHA-256 on-disk manifests in [`results/manifests/`](results/manifests/). Adhering to [`PREREGISTRATION.md`](PREREGISTRATION.md), Stages 1–4 expansion and 7B scaling have been halted. Further results and mechanistic discoveries can be found in [`paper/orthogauge.md`](paper/orthogauge.md).

---

## AI Involvement & Transparency Disclosure

AI coding and research agents were heavily involved across the creation, execution, analysis, auditing, and writing of ORTHOGAUGE: ideation and literature synthesis, mathematical and experimental design refinement, software engineering and unit testing, remote GPU experiment orchestration, statistical analysis and figure generation, automated adversarial/privacy/number-parity auditing, and manuscript and documentation drafting and editing.

All work ran under the human author's direction, oversight, verification, and release approval. Every empirical metric in this repository is checked automatically against SHA-256-verified JSON manifests (`scripts/verify_paper_numbers.py`), and all mathematical claims are backed by offline unit tests and real-GPU verification. Full responsibility for the protocol, claims, and published artifacts rests with the human author.

---

## Core Mathematical & Engineering Contributions (v1.1)

Mathematical guarantees below were pre-registered in [`PREREGISTRATION.md`](PREREGISTRATION.md) prior to GPU allocation. They are enforced through automated unit tests and manifest verification:

| Guarantee | Scope | What ORTHOGAUGE v1.1 Enforces |
|---|---|---|
| **P0-1: Theorem 2 Predictor-Shifted Pullback** | `spans.py`, `jacobian.py` | Partitions suffix attention by **left-shifted predictor-position spans** $`\tilde{S}_m = \{t_1 - 1, \dots, t_k - 1\}`$ (isolating trailing position $`T-1`$), computing all $`M`$ exact multi-token span pullbacks in **one suffix backward pass** ($`\approx 1.26\,F_{\mathrm{full}}`$ at $`87\%`$ depth) and eliminating the $`4.2\%`$–$`63.8\%`$ unshifted-span gradient bug. |
| **P0-2: Full Static Span Subspace Stripping** | `jacobian.py` | Orthonormalizes the full span subspace $`\mathcal{S}_m = \mathrm{span}(\{u_{a_j}, v_{a_j}\}_{j=1}^{k})`$ ($`\dim \le 2k \ll d`$) via rank-revealing thin SVD in `float64`, guaranteeing exact zero skip-connection leakage ($`\lVert g^\perp \rVert_2 = 0`$) under pure skip $`J = I`$ for all $`k \ge 1`$. |
| **P0-3: Exact `Doc-KS-Lift` & Logit-Cov Control** | `kernels.py` | Computes exact word-centered cosine kernel $`K_S[s,t] = G_{st}/\sqrt{G_{ss}G_{tt}}`$ in $`O(NTd + N^2 T)`$ without $`O(d^3)`$ matrix square roots; proves strict $`\mathrm{GL}(d)`$ invariance at $`\beta = 0`$ vs. $`O(d)`$ invariance at $`\beta = 0.05`$ with top-1 PC deflation; mandates **Final-Layer Logit-Cov CKA** ($`K_{U, h_L}`$) control. |
| **P0-4: Batched Exact $`J_\ell`$ Extraction** | `jacobian.py` | Extracts exact context-averaged $`J_\ell`$ at $`\ell \in \{53\%, 87\%\}`$ using `torch.autograd.grad(..., is_grads_batched=True)` in cotangent chunks of `64` and microbatches of `16`, fitting cleanly inside atomic GPU bursts. |
| **P1-1: Symmetrized $`S_{\mathrm{C1}}`$ & Orthogonal Default** | `procrustes.py` | Symmetrizes `Procrustes-ΔJ` across both directions for rectangular widths $`d_A \neq d_B`$, defaults to zero-hyperparameter plain orthogonal Procrustes ($`\eta = 1.0`$) with $`\eta \ge 0.1`$ floor for whitened ablations, and defines explicit operator typicality $`\rho_{\mathrm{op}}(x,t)`$ for `NL-J-Decomp` ($`S_{\mathrm{C2}}`$). |
| **P1-2: Custom `ALL_ATTENTION_FUNCTIONS` Hook** | `attention_hook.py` | Memory-efficient `SpanBlockDetachedAttentionFn` running post-QK-norm/RoPE with GQA `repeat_kv` support and `max_length = 512` (`1024` ablation). |
| **P1-3 / P1-4: Loader Guards & Disjoint Splits** | `data.py`, `models.py` | K4 text canonicalization (`arXiv:2511.09200v1`), `OLMo-2` `.bin`/`use_cache=False` guards, `DetectRL-X` `ijson` streaming, `W&I+LOCNESS` `replacement=null` guard, `ELLIPSE` password support, and strict `group_id`-disjoint splits (`199 dev / 401 gate`). |
| **P1-5: Hardened Stage-0 Kill-Gate** | `stats.py` | Freezes independent H1/H3 signs on `dev`, evaluates out-of-sample on `gate` with strict `AND` semantics on Gate 2, $`K_{U, h_L}`$ + shuffled-probe nulls, Gate 3 $`J = I`$ and Static $`H`$-Space controls, and explicit `PROCEED_FULL` / `PIVOT_TIER1_ONLY` / `PIVOT_TIER2_ONLY` / `HALT_H2_NULL` decisions. |

---

## Verified Empirical Results (`results/manifests/`)

Values below are read directly from SHA-256-verified JSON manifests stored in [`results/manifests/`](results/manifests/) and are automatically checked by [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

### 1. Real-GPU Theorem 2 Single-Pass VJP Verification & Exact $`J_\ell`$ Extraction (`87%` Depth, Tesla T4)

| Observer Model | Architecture / Norm | Layer $`\ell`$ (`87%`) | Passages | $`\lVert J_\ell \rVert_F`$ | `float32` Max Rel. $`L_2`$ Err (`n=4`) | `float32` Mean Rel. $`L_2`$ Err (`n=4`) | `float16` Max Rel. $`L_2`$ Err (`n=10`) | `float16` Mean Rel. $`L_2`$ Err (`n=10`) | Numerical Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `Qwen/Qwen2.5-3B` | Pre-Norm RMSNorm + GQA | `31` | `64` | `55.3986` | `8.473e-07` | `7.880e-07` | `0.001777` | `0.001418` | **PASS** |
| `allenai/OLMo-2-0425-1B` | Post-Norm + QK-Norm | `13` | `128` | `90.9215` | `9.578e-07` | `7.788e-07` | `0.002425` | `0.001710` | **PASS** |
| `HuggingFaceTB/SmolLM2-1.7B` | Llama Pre-Norm RMSNorm | `20` | `128` | `77.2150` | `7.367e-07` | `6.047e-07` | `0.001474` | `0.001223` | **PASS** |

*Pre-registered numerical thresholds: `< 1e-4` (`float32`) and `< 1e-2` (`float16`/`bfloat16`). All three architectures clear these thresholds by >100× in `float32` and 4.1×–6.8× in `float16`.*

![Real-GPU Theorem 2 Single-Pass VJP Verification and Exact J_ell Extraction](paper/figures/fig2_theorem2_vjp_verification.png)

### 2. Three-Family Cross-Architecture Platonic Alignment (`87%` Depth, Stem-Disjoint Held-Out Words)

| Disjoint Family Pair | `CKA_J` (J-Space) | `CKA_U` ($`J = I`$) | J-over-U Lift | `CKA_H` (Static $`H`$) | Orth. Val $`\cos_{\mathrm{sym}}`$ ($`\eta = 1.0`$) | Best Whitened $`\eta`$ | Whitened Val $`\cos_{\mathrm{sym}}`$ | Static $`H`$ Val $`\cos_{\mathrm{sym}}`$ | Shuffled Null $`R^{\mathrm{shuf}}`$ $`\cos_{\mathrm{sym}}`$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B` $`\leftrightarrow`$ `OLMo-2-0425-1B` | `0.8158` | `0.7054` | `+0.1104` | `0.8640` | `0.6533` | `0.20` | `0.6923` | `0.6886` | `0.0009` |
| `Qwen2.5-3B` $`\leftrightarrow`$ `SmolLM2-1.7B` | `0.8510` | `0.6793` | `+0.1718` | `0.8674` | `0.6627` | `0.35` | `0.6817` | `0.6991` | `0.0010` |
| `OLMo-2-0425-1B` $`\leftrightarrow`$ `SmolLM2-1.7B` | `0.8247` | `0.7249` | `+0.0998` | `0.9016` | `0.6659` | `0.20` | `0.6997` | `0.7036` | `0.0013` |

*All three pairs clear the Stage-0 `CKA_J >= 0.70` numerical gate (`0.8158`–`0.8510`). They lift J-space alignment above static unembeddings (`CKA_U`) by `+0.0998` to `+0.1718`. Validation cosines also gain `>510×` orthogonal (`>540×` whitened) lift over shuffled-word null rotations (`0.0009`–`0.0013`).*

![Cross-Family Platonic J-Space Alignment and Procrustes Transfer Geometry](paper/figures/fig1_cross_family_geometry.png)

### 3. Complete Stage-0 3-Family Frozen Kill-Gate Results (`HALT_H2_NULL` on 3/3 Pairs)

Out-of-sample evaluation was conducted on the `401`-document frozen `gate` fold (`10,000` cluster-bootstrap resamples). The `dev`-locked `H3: Human > AI` sign stood at `-1`. See [`results/manifests/stage0_analysis_3family.json`](results/manifests/stage0_analysis_3family.json):

| Disjoint Pair | `S_C3a` Gate AUROC (Iso-PPL Resid / $`p`$) | `S_C1_orth` Gate AUROC (Iso-PPL Resid / $`p`$) | `H_space` Control AUROC ($`\Delta`$ vs. `S_C1`) | `S_C1_rshuf` Null (`+1` sign) | `S_C3b_local_gram` Gate AUROC (Iso-PPL Resid / $`p`$) | `S_C1` Native / ESL FPR (1% Cal.) | Realized AI TPR (`S_C1` / `S_C3b` / `S_C3a`) | Kill-Gate Verdict |
|---|---|---|---|---|---|---:|---:|:---:|
| `Qwen2.5-3B` $`\leftrightarrow`$ `SmolLM2-1.7B` | `0.602` (`0.376` / `0.4298`) | `0.761` (`0.812` / `8.69e-10`) | `0.775` (`-0.014`) | `0.730` | `0.579` (**`0.792` / `6.58e-09`**) | `2.3%` / `0.0%` | `0.0%` / `0.0%` / `13.9%` | **`HALT_H2_NULL`** |
| `Qwen2.5-3B` $`\leftrightarrow`$ `OLMo-2-0425-1B` | `0.630` (`0.550` / `0.8037`) | `0.717` (`0.432` / `0.5110`) | `0.713` (`+0.004`) | `0.637` | `0.566` (**`0.790` / `9.27e-04`**) | `0.8%` / `0.0%` | `0.5%` / `0.0%` / `1.0%` | **`HALT_H2_NULL`** |
| `OLMo-2-0425-1B` $`\leftrightarrow`$ `SmolLM2-1.7B` | `0.523` (`0.376` / `0.0283`) | `0.754` (`0.560` / `0.0970`) | `0.761` (`-0.006`) | `0.655` | `0.620` (**`0.814` / `0.0020`**) | `0.0%` / `0.0%` | `0.0%` / `3.0%` / `2.5%` | **`HALT_H2_NULL`** |

![Stage-0 Kill-Gate Leaderboard, Iso-PPL Residualized AUROC, and Nested Logistic LRT Significance](paper/figures/fig3_stage0_killgate_and_isoppl.png)

**Core Scientific Takeaways:**

- **Unanimous 3/3 Falsification Honored (`HALT_H2_NULL`):** Tier 1 (`S_C3a`) misses Gate 1 (`0.523`–`0.630` against the differenced shuffled null `S_C3a_shuf_null` `0.596`–`0.637` and raw `K_S_shuf_null` `0.587`–`0.659`) as well as Gate 2 (`0.376`–`0.550`). Tier 2 (`S_C1_orth`, `0.717`–`0.761`; whitened `0.722`–`0.769`) falls short of Gate 3 across all 3/3 pairs compared to static `H_space_procrustes` (`0.713`–`0.775`, $`\Delta \in [-0.014, +0.004] < +0.03`$, Holm $`p \ge 0.818`$) and misses Gate 2 on 2/3 pairs (`0.432`, $`p = 0.511`$; `0.560`, $`p = 0.097`$). Because the Stage-0 pilot has `0%` Human-vs-AI source-corpus overlap, this cross-corpus shift strengthens the falsification of Tier 1 and Tier 2. Under [`PREREGISTRATION.md`](PREREGISTRATION.md), the full Stages 1–4 9,000-doc expansion remains halted.
- **Mean-Cone Anisotropy Confound:** A dominant anisotropic cone runs through contextual span pullbacks. As a result, even random shuffled Procrustes `R_shuf` can reach `0.637`–`0.730` AUROC under an inverted `+1` sign. [`scripts/stage0_within_corpus_diag.py`](scripts/stage0_within_corpus_diag.py) runs the follow-up unit-normalized doc-centering and dev-cone-projection ablation ($`g - (g \cdot \mu)\mu`$) on a strictly within-corpus `400`-doc slice (`DetectRL-X` + `MAGE`).
- **Exploratory Rotation-Free `S_C3b_local_gram` Replicates 3/3 on Iso-PPL (Hypothesis-Generating & Confound-Audited):** Document mean-centering before unit $`L_2`$-normalization together with unbiased double U-centered `dCKA` removes constant document-level additive cone offsets without needing a Procrustes rotation $`R`$ (while remaining potentially sensitive to span-varying norm/angle projections $`(s_m - \bar{s})\mu`$, which require explicit unit-norm and dev-cone-projection ablations). That leaves this exploratory companion diagnostic (`S_C3b`) as the **sole** geometric signal passing pre-registered Iso-PPL residualized detection across all 3/3 pairs (`0.792`, $`p = 6.58 \times 10^{-9}`$ under `q3b_smol` LRT quasi-separation; `0.790`, $`p = 9.27 \times 10^{-4}`$; `0.814`, $`p = 0.0020`$), while its pooled Gate AUROC (`0.566`–`0.620`) reflects a sign-flip between `clean_ai` (`0.273`–`0.373`, `H1`) versus `paraphrase_ai` (`0.654`–`0.707`) and `frontier_chat_ai` (`0.747`–`0.779`, `H3`). This observation is strictly **hypothesis-generating** because three Stage-0 pilot confounds remain uncontrolled: `100%` `RAID` (`clean_ai`) vs. `91%`–`100%` `DetectRL-X` (`paraphrase_ai`/`frontier_chat_ai`) corpus aliasing; parallel sign-flips and strong correlation (`r = -0.56` to `-0.78`) with omitted zero-order `LEF` (`0.978`–`0.987` raw Iso-PPL AUROC; adding `LEF` + length collapses `S_C3b`'s LRT to $`p \ge 0.389`$) and static `PHD`; and a `~90`–`110`-token ESL-vs-AI document-length gap on the Iso-PPL slice.
- **Zero-Peeking ESL Fairness (`0.0%` ESL FPR vs. Vacuous AI Recall) & Halted 7B Scope:** At the `n = 67` native-dev `1%` FPR sample-maximum cutoff, `0.0%` ESL FPR for `S_C1_orth`, `S_C1_whitened`, `S_C3b_local_gram`, and `H_space_procrustes` co-occurs with vacuous `0.0%`–`0.5%` realized AI TPR (`3.0%` AI TPR vs. `5.3%` Native FPR on `olmo1b_smol` `S_C3b`; `13.9%` / `1.0%` / `2.5%` for `S_C3a`). All nine scalar/SOTA baselines also clear the $`\le 3.0\%`$ K5 ESL cap (`0.0%`–`1.5%` ESL FPR) at up to `31.3%` realized AI TPR, though `Binoculars`, `Fast-DetectGPT`, and `DivEye` show higher native-FPR variance and weaker paraphrase/frontier AUROC vs. ESL essays. Meanwhile, 7B+ cross-family scaling (`Qwen2.5-7B ↔ OLMo-2-1124-7B ↔ Mistral-7B-v0.3`) was intentionally halted under the unanimous Kill-Gate. Upstream Colab higher-VRAM capacity `503` contention also occurred after confirming that batched `mb=8, chunk=32` execution fits in L4 VRAM. Ready-to-run disk-chunked replication scripts are available in [`scripts/stage0_burst_c_killgate.py`](scripts/stage0_burst_c_killgate.py) and [`scripts/stage1_7b_mistral_and_53pct.py`](scripts/stage1_7b_mistral_and_53pct.py).

![Native 1% FPR Threshold Transfer and Per-Stratum AI Detection vs. ESL Human Essays](paper/figures/fig4_esl_fpr_and_strata.png)

---

## Repository Structure

```text
orthogauge/
├── PREREGISTRATION.md                 # Locked v1.1 hypotheses (H1/H2/H3), P0/P1 fixes & Kill-Gate
├── CITATION.cff                       # Software & research citation metadata
├── LICENSE                            # MIT License
├── pyproject.toml                     # Package definition & dependencies (torch>=2.6, pytest)
├── configs/
│   └── orthogauge_v1.1.yaml           # Pinned HF SHAs, depths, Procrustes/kernel/gate thresholds
├── paper/
│   ├── orthogauge.md                  # Publication-grade manuscript with verified tables & math
│   └── figures/                       # Publication figures (PNG + SVG)
├── results/
│   └── manifests/                     # SHA-256 verified JSON metrics & summaries
├── src/orthogauge/
│   ├── attention_hook.py              # P1-2 custom ALL_ATTENTION_FUNCTIONS Theorem 2 backend
│   ├── baselines.py                   # Late-2026 zero-shot SOTA & geometric baselines
│   ├── data.py                        # P1-3/P1-4 canonicalization, streaming loaders & disjoint splits
│   ├── jacobian.py                    # P0-1/P0-2/P0-4 batched J_ell, Theorem 2 pullback & SVD stripping
│   ├── kernels.py                     # P0-3 word-centered cosine K_S, dCKA, K_{U,h_L} & shuf null
│   ├── models.py                      # Pinned HF model registry, loader guards & App. R folding
│   ├── procrustes.py                  # P1-1 orthogonal/whitened Procrustes, S_C1, S_C2 & S_C3b
│   ├── spans.py                       # Synchronized UTF-8 character spans & P0-1 predictor blocks
│   ├── stats.py                       # DeLong, cluster bootstrap, spline residualization, LRT & Kill-Gate
│   └── vocab.py                       # Shared single-token vocabulary intersection & stem-disjoint splits
├── scripts/
│   ├── verify_paper_numbers.py        # Strict manifest-vs-paper number & GFM/LaTeX verifier CLI
│   ├── verify_manifests.py            # SHA-256 manifest verifier (committed & optional artifacts_tmp)
│   ├── audit_privacy.py               # Automated secret, email & local-path privacy scanner
│   ├── analyze_stage0_results.py      # Stage-5 statistical synthesis (DeLong, Holm, LRT, ESL drift)
│   ├── generate_paper_figures.py      # Data-driven publication figure generator (PNG + SVG)
│   └── stage0_*.py / stage1_*.py / stage4_*.py  # Atomic resumable GPU burst pipelines
└── tests/
    ├── test_theorem2_fd.py            # float64 central FD verification of Theorem 2 (Pre-Norm & Post-Norm)
    ├── test_static_stripping.py       # P0-2 exact pure-skip zero-leakage tests (d=4096, k=1..4)
    ├── test_kernels_and_procrustes.py # P0-3 GL(d)/O(d) invariance & P1-1 rectangular symmetry tests
    ├── test_spans_data_and_gate.py    # P1-3/P1-4/P1-5 span, loader, disjointness & Kill-Gate tests
    └── test_baselines_and_stats.py    # Offline unit tests for baselines, residualization & LRT stats
```

---

## Installation & Reproducible Verification

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Offline Unit Tests (CPU, Zero Model Downloads)

Validates Theorem 2 `float64` finite differences (`< 1e-8`), P0-2 pure-skip zero leakage (`< 1e-10`), P0-3 $`\mathrm{GL}(d)`$ vs. $`O(d)`$ kernel invariance, P1-1 rectangular Procrustes symmetry, P1-3/P1-4 loader and disjointness guards, and P1-5 Kill-Gate logic:

```bash
pytest -q
```

### 3. Strict Manuscript Number & GFM/LaTeX Verifier

Confirms every reported metric in `paper/orthogauge.md` and `README.md` against all JSON manifests in `results/manifests/` within `<= 0.0005` tolerance. It also checks GFM table column parity, LaTeX delimiter/percent hygiene, embedded figure links, privacy paths, and zero unresolved placeholders:

```bash
# Strict publication gate (zero unresolved placeholders, zero warnings)
python scripts/verify_paper_numbers.py
```

### 4. Privacy & Secret Audit

Searches all tracked files and the full git commit history for emails, private keys, tokens, and local home paths:

```bash
python scripts/audit_privacy.py
```

### 5. Statistical Synthesis & Publication Figures

```bash
# Requires Stage-0 score parquets generated via scripts/stage0_gate_from_atomic_j.py (gitignored under artifacts_tmp/)
python scripts/analyze_stage0_results.py \
  --scores-parquet artifacts_tmp/stage0_gate_q3b_smol/stage0_scores_600_q3b_smol.parquet \
                   artifacts_tmp/stage0_gate2/stage0_scores_600_q3b_olmo1b.parquet \
                   artifacts_tmp/stage0_gate_olmo_smol/stage0_scores_600_olmo1b_smol.parquet \
  --out-json results/manifests/stage0_analysis_3family.json \
  --out-tables-md results/manifests/stage0_tables_3family.md \
  --n-boot 10000

python scripts/generate_paper_figures.py \
  --analysis-json results/manifests/stage0_analysis_3family.json \
  --out-dir paper/figures
```

---

## Pre-Registration & Manuscript

- **Pre-Registered Protocol:** [`PREREGISTRATION.md`](PREREGISTRATION.md)
- **Frozen Hyperparameters & Model SHAs:** [`configs/orthogauge_v1.1.yaml`](configs/orthogauge_v1.1.yaml)
- **Full Manuscript:** [`paper/orthogauge.md`](paper/orthogauge.md)

---

## License & Citation

Released under the [MIT License](LICENSE). If you use ORTHOGAUGE in your research, please cite:

```bibtex
@software{mabansag2026orthogauge,
  author  = {Mabansag, Vj Formaran},
  title   = {{ORTHOGAUGE}: Zero-Shot Cross-Family Jacobian-Space AI Text Detection via Procrustes-Aligned Tangent Geometry},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/M1Vj/orthogauge}
}
```
