# ORTHOGAUGE

**Zero-Shot Cross-Family Jacobian-Space AI Text Detection via Procrustes-Aligned Tangent Geometry**

[![Version](https://img.shields.io/badge/version-1.1.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Pre-Registered](https://img.shields.io/badge/protocol-pre--registered-orange.svg)](PREREGISTRATION.md)

ORTHOGAUGE extends the Platonic Representation Hypothesis in Jacobian-Space ([`arXiv:2611.33304v1`](https://arxiv.org/abs/2611.33304)) from cross-family representation alignment to **zero-shot, training-free, first-order geometric AI text detection**. Rather than relying solely on zero-order final-layer token probabilities—which suffer from ESL iso-perplexity false positives, instruction-chat collapse, and decoding-time entropy shaping (`EASE`)—ORTHOGAUGE compares **static-stripped intermediate-layer Jacobian sensitivity circuits** across completely disjoint transformer families using isolated-vocabulary Procrustes rotations and word-centered J-space probe kernels.

> **Execution Status:** Mathematical framework, 4 P0 + 5 P1 adversarial audit fixes, `5,972`-document open-data evaluation spine (`600`-doc `group_id`-disjoint `199 dev / 401 gate` Stage-0 pilot), three-family exact $87\%$-depth Jacobian extraction, real-GPU Theorem 2 VJP verification, and three-family cross-architecture alignment are verified from on-disk manifests in [`results/manifests/`](results/manifests/). Active Colab GPU runs for the frozen Stage-0 detection gate (`PENDING_STAGE0_GATE`) and 7B observer scaling (`PENDING_7B_PAIR`) drop directly into [`paper/orthogauge.md`](paper/orthogauge.md).

---

## AI Involvement & Transparency Disclosure

AI coding and research agents were heavily involved across the creation, execution, analysis, auditing, and writing of ORTHOGAUGE: ideation and literature synthesis, mathematical and experimental design refinement, software engineering and unit testing, remote GPU experiment orchestration, statistical analysis and figure generation, automated adversarial/privacy/number-parity auditing, and manuscript and documentation drafting and editing.

All work ran under the human author's direction, oversight, verification, and release approval. Every empirical metric in this repository is checked automatically against SHA-256-verified JSON manifests (`scripts/verify_paper_numbers.py`), and all mathematical claims are backed by offline unit tests and real-GPU verification. Full responsibility for the protocol, claims, and published artifacts rests with the human author.

---

## Core Mathematical & Engineering Contributions (v1.1)

Every mathematical guarantee below was locked in [`PREREGISTRATION.md`](PREREGISTRATION.md) prior to GPU allocation and is enforced by automated unit tests and manifest verification:

| Guarantee | Scope | What ORTHOGAUGE v1.1 Enforces |
|---|---|---|
| **P0-1: Theorem 2 Predictor-Shifted Pullback** | `spans.py`, `jacobian.py` | Partitions suffix attention by **left-shifted predictor-position spans** $\tilde{S}_m = \{t_1 - 1, \dots, t_k - 1\}$ (isolating trailing position $T-1$), computing all $M$ exact multi-token span pullbacks in **one suffix backward pass** ($\approx 1.26\,F_{\mathrm{full}}$ at $87\%$ depth) and eliminating the $18.7\%$–$76.4\%$ unshifted-span gradient bug. |
| **P0-2: Full Static Span Subspace Stripping** | `jacobian.py` | Orthonormalizes the full span subspace $\mathcal{S}_m = \mathrm{span}(\{u_{a_j}, v_{a_j}\}_{j=1}^{k})$ ($\dim \le 2k \ll d$) via rank-revealing thin SVD in `float64`, guaranteeing exact zero skip-connection leakage ($\lVert g^\perp \rVert_2 = 0$) under pure skip $J = I$ for all $k \ge 1$. |
| **P0-3: Exact `Doc-KS-Lift` & Logit-Cov Control** | `kernels.py` | Computes exact word-centered cosine kernel $K_S[s,t] = G_{st}/\sqrt{G_{ss}G_{tt}}$ in $O(NTd + N^2 T)$ without $O(d^3)$ matrix square roots; proves strict $\mathrm{GL}(d)$ invariance at $\beta = 0$ vs. $O(d)$ invariance at $\beta = 0.05$ with top-1 PC deflation; mandates **Final-Layer Logit-Cov CKA** ($K_{U, h_L}$) control. |
| **P0-4: Batched Exact $J_\ell$ Extraction** | `jacobian.py` | Extracts exact context-averaged $J_\ell$ at $\ell \in \{53\%, 87\%\}$ using `torch.autograd.grad(..., is_grads_batched=True)` in cotangent chunks of `64` and microbatches of `16`, fitting cleanly inside atomic GPU bursts. |
| **P1-1: Symmetrized $S_{\mathrm{C1}}$ & Orthogonal Default** | `procrustes.py` | Symmetrizes `Procrustes-ΔJ` across both directions for rectangular widths $d_A \neq d_B$, defaults to zero-hyperparameter plain orthogonal Procrustes ($\eta = 1.0$) with $\eta \ge 0.1$ floor for whitened ablations, and defines explicit operator typicality $\rho_{\mathrm{op}}(x,t)$ for `NL-J-Decomp` ($S_{\mathrm{C2}}$). |
| **P1-2: Custom `ALL_ATTENTION_FUNCTIONS` Hook** | `attention_hook.py` | Memory-efficient `SpanBlockDetachedAttentionFn` running post-QK-norm/RoPE with GQA `repeat_kv` support and `max_length = 512` (`1024` ablation). |
| **P1-3 / P1-4: Loader Guards & Disjoint Splits** | `data.py`, `models.py` | K4 text canonicalization (`arXiv:2511.09200v1`), `OLMo-2` `.bin`/`use_cache=False` guards, `DetectRL-X` `ijson` streaming, `W&I+LOCNESS` `replacement=null` guard, `ELLIPSE` password support, and strict `group_id`-disjoint splits (`199 dev / 401 gate`). |
| **P1-5: Hardened Stage-0 Kill-Gate** | `stats.py` | Freezes independent H1/H3 signs on `dev`, evaluates out-of-sample on `gate` with strict `AND` semantics on Gate 2, $K_{U, h_L}$ + shuffled-probe nulls, Gate 3 $J = I$ and Static $H$-Space controls, and explicit `PROCEED_FULL` / `PIVOT_TIER1_ONLY` / `PIVOT_TIER2_ONLY` / `HALT_H2_NULL` decisions. |

---

## Verified Empirical Results (`results/manifests/`)

Every number below is read verbatim from SHA-256-verified JSON manifests in [`results/manifests/`](results/manifests/) and automatically checked by [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

### 1. Real-GPU Theorem 2 Single-Pass VJP Verification & Exact $J_\ell$ Extraction (`87%` Depth, Tesla T4)

| Observer Model | Architecture / Norm | Layer $\ell$ (`87%`) | Passages | $\lVert J_\ell \rVert_F$ | `float32` Max Rel. $L_2$ Err (`n=4`) | `float32` Mean Rel. $L_2$ Err (`n=4`) | `float16` Max Rel. $L_2$ Err (`n=10`) | `float16` Mean Rel. $L_2$ Err (`n=10`) | Numerical Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `Qwen/Qwen2.5-3B` | Pre-Norm RMSNorm + GQA | `31` | `64` | `55.3986` | `8.473e-07` | `7.880e-07` | `0.001777` | `0.001418` | **PASS** |
| `allenai/OLMo-2-0425-1B` | Post-Norm + QK-Norm | `13` | `128` | `90.9215` | `9.578e-07` | `7.788e-07` | `0.002425` | `0.001710` | **PASS** |
| `HuggingFaceTB/SmolLM2-1.7B` | Llama Pre-Norm RMSNorm | `20` | `128` | `77.2150` | `7.367e-07` | `6.047e-07` | `0.001474` | `0.001223` | **PASS** |

*Pre-registered numerical thresholds: `< 1e-4` (`float32`) and `< 1e-2` (`float16`/`bfloat16`). All three architectures pass by >100× in `float32` and 4.1×–6.8× in `float16`.*

### 2. Three-Family Cross-Architecture Platonic Alignment (`87%` Depth, Stem-Disjoint Held-Out Words)

| Disjoint Family Pair | `CKA_J` (J-Space) | `CKA_U` ($J = I$) | J-over-U Lift | `CKA_H` (Static $H$) | Orth. Val $\cos_{\mathrm{sym}}$ ($\eta = 1.0$) | Best Whitened $\eta$ | Whitened Val $\cos_{\mathrm{sym}}$ | Static $H$ Val $\cos_{\mathrm{sym}}$ | Shuffled Null $R^{\mathrm{shuf}}$ $\cos_{\mathrm{sym}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B` $\leftrightarrow$ `OLMo-2-0425-1B` | `0.8158` | `0.7054` | `+0.1104` | `0.8640` | `0.6533` | `0.20` | `0.6923` | `0.6886` | `0.0009` |
| `Qwen2.5-3B` $\leftrightarrow$ `SmolLM2-1.7B` | `0.8510` | `0.6793` | `+0.1718` | `0.8674` | `0.6627` | `0.35` | `0.6817` | `0.6991` | `0.0010` |
| `OLMo-2-0425-1B` $\leftrightarrow$ `SmolLM2-1.7B` | `0.8247` | `0.7249` | `+0.0998` | `0.9016` | `0.6659` | `0.20` | `0.6997` | `0.7036` | `0.0013` |

*All three pairs exceed the Stage-0 `CKA_J >= 0.70` numerical gate (`0.8158`–`0.8510`), lift J-space alignment `+0.0998` to `+0.1718` above static unembeddings (`CKA_U`), and collapse cleanly to `0.0009`–`0.0013` under shuffled-word null rotations. See [`paper/figures/fig1_cross_family_geometry.png`](paper/figures/fig1_cross_family_geometry.png) and [`paper/figures/fig2_theorem2_vjp_verification.png`](paper/figures/fig2_theorem2_vjp_verification.png).*

### 3. Active GPU Runs (`PENDING_STAGE0_GATE` / `PENDING_7B_PAIR`)

- **Stage-0 600-Doc Frozen Kill-Gate (`199 dev / 401 gate`):** `PENDING_STAGE0_GATE` — full leaderboard, Iso-PPL spline residualization, nested LRT, and ESL realized 1% FPR transfer across all three disjoint pairs.
- **Primary 7B Triangle (`Qwen2.5-7B`, `OLMo-2-1124-7B`, `Mistral-7B-v0.3`):** `PENDING_7B_PAIR` — `87%` and `53%` depth exact $J_\ell$ extraction and out-of-sample gate evaluation.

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
│   └── figures/                       # Publication figures (PNG/PDF)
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
│   ├── audit_privacy.py               # Automated secret, email & local-path privacy scanner
│   ├── analyze_stage0_results.py      # Stage-5 statistical synthesis (DeLong, Holm, LRT, ESL drift)
│   ├── generate_paper_figures.py      # Data-driven publication figure generator (PNG + PDF)
│   └── stage0_*.py / stage1_*.py / stage4_*.py  # Atomic resumable GPU burst pipelines
└── tests/
    ├── test_theorem2_fd.py            # float64 central FD verification of Theorem 2 (Pre-Norm & Post-Norm)
    ├── test_static_stripping.py       # P0-2 exact pure-skip zero-leakage tests (d=4096, k=1..4)
    ├── test_kernels_and_procrustes.py # P0-3 GL(d)/O(d) invariance & P1-1 rectangular symmetry tests
    └── test_spans_data_and_gate.py    # P1-3/P1-4/P1-5 span, loader, disjointness & Kill-Gate tests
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

Verifies Theorem 2 `float64` finite differences (`< 1e-8`), P0-2 pure-skip zero leakage (`< 1e-10`), P0-3 $\mathrm{GL}(d)$ vs. $O(d)$ kernel invariance, P1-1 rectangular Procrustes symmetry, P1-3/P1-4 loader & disjointness guards, and P1-5 Kill-Gate logic:

```bash
pytest -q
```

### 3. Strict Manuscript Number & GFM/LaTeX Verifier

Verifies every reported metric in `paper/orthogauge.md` and `README.md` against `results/manifests/*.json` within `<= 0.0005` tolerance and checks for GFM table, LaTeX delimiter, privacy path, and figure link hazards:

```bash
# Pre-final draft mode (permits explicit PENDING_* placeholders & pending figures)
python scripts/verify_paper_numbers.py --allow-pending

# Strict publication gate (FAILS if any PENDING_* placeholder or missing figure remains)
python scripts/verify_paper_numbers.py
```

### 4. Privacy & Secret Audit

Scans all tracked files and full git commit history for emails, private keys, tokens, and local home paths:

```bash
python scripts/audit_privacy.py
```

### 5. Statistical Synthesis & Publication Figures (Post-GPU Scoring)

```bash
python scripts/analyze_stage0_results.py \
  --scores-parquet results/stage0_t4_3family_scores_600.parquet \
  --out-json results/manifests/stage0_statistical_synthesis.json \
  --n-boot 10000

python scripts/generate_paper_figures.py \
  --verdicts-json results/manifests/stage0_killgate_verdicts.json \
  --synth-json results/manifests/stage0_statistical_synthesis.json \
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
  author  = {Mabansag, Vj},
  title   = {{ORTHOGAUGE}: Zero-Shot Cross-Family Jacobian-Space AI Text Detection via Procrustes-Aligned Tangent Geometry},
  version = {1.1.0},
  year    = {2026},
  url     = {https://github.com/M1Vj/orthogauge}
}
```
