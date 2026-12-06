# ORTHOGAUGE: Zero-Shot Cross-Family Jacobian-Space AI Text Detection via Procrustes-Aligned Tangent Geometry

**Version:** 1.1.0 (Post-Council Pre-Registered Specification & Empirical Verification Draft)  
**Primary Theoretical Foundation:** Murphy & Brostow ([`arXiv:2611.33304v1`](https://arxiv.org/abs/2611.33304), 24 Nov 2026)  
**Pre-Registration & Frozen Configuration:** [`PREREGISTRATION.md`](../PREREGISTRATION.md) · [`configs/orthogauge_v1.1.yaml`](../configs/orthogauge_v1.1.yaml)  
**Artifact Status:** Core mathematical framework, full 4 P0 / 5 P1 adversarial audit fixes, open-data evaluation spine (`5,972` documents; `600`-document strictly `group_id`-disjoint Stage-0 pilot), three-family offline Jacobian extraction (`87%` depth), real-GPU Theorem 2 VJP verification, and three-family cross-architecture alignment are verified from on-disk manifests. Active Colab GPU runs for the Stage-0 frozen gate leaderboard and 7B observer pairs are explicitly marked `PENDING_STAGE0_GATE` and `PENDING_7B_PAIR`.

---

## Abstract

Zero-shot statistical detectors for AI-generated text—including `Binoculars`, `Fast-DetectGPT`, `Lastde++`, `DivEye`, `LAPD`, `IRM`, `Local Entropy Fluctuations`, and `CPD`—operate exclusively as zero-order functionals of final-layer token probability sequences. By late 2026, three structural failure regimes have exposed the ceiling of scalar probability detectors: false positives on low-perplexity non-native (ESL) and formally edited prose, sharp degradation on instruction-prompted chat, and decoding-time entropy-shaping attacks (`EASE`) that match human surface surprisal statistics directly.

Building on the Platonic Representation Hypothesis in Jacobian-Space (`arXiv:2611.33304v1`), we introduce **ORTHOGAUGE**, a training-free, zero-shot cross-family detection framework that shifts measurement from zero-order token logits to **first-order nonlinear Jacobian-space (`J-space`) tangent geometry** across completely disjoint transformer families. ORTHOGAUGE pairs two complementary statistics: (i) **Tier 1 (`ORTHOGAUGE-Fast`, `Doc-KS-Lift`, $S_{\mathrm{C3a}}$)**, a forward-only, $O(d)$-invariant word-centered J-space probe covariance kernel lift evaluated against both layer-$\ell$ static unembeddings ($J = I$) and a mandatory **Final-Layer Logit-Covariance CKA** control ($K_{U, h_L}$); and (ii) **Tier 2 (`ORTHOGAUGE-Full`, `Procrustes-ΔJ`, $S_{\mathrm{C1}}$)**, a symmetrized, unit-normalized cross-family consensus over **static-stripped** contextual span pullbacks mapped via an isolated-vocabulary orthogonal Procrustes rotation $R_{A \to B}$ that never sees AI or human training text.

We prove two foundational results: **Theorem 1 (Tangent Fiber Independence)** establishes that fixing final pre-normalization states forces all zero-order probability detectors simultaneously to $\mathrm{AUROC} = 0.500$ while leaving static-stripped contextual pullbacks free across a $d(d-1)$-dimensional tangent fiber, and characterizes exact $\mathrm{GL}(d)$ versus $O(d)$ kernel invariance under isotropic shrinkage; **Theorem 2 (Single-Pass Predictor-Shifted Span-Block-Detached Causal KV Pullback)** proves that partitioning suffix attention by **left-shifted predictor-position spans** $\tilde{S}_m = \{t_1 - 1, \dots, t_k - 1\}$ computes exact multi-token span pullbacks for all $M$ spans simultaneously in a single suffix backward pass ($\approx 1.26\,F_{\mathrm{full}}$ at $87\%$ depth), eliminating an off-by-one boundary defect that otherwise introduces $18.7\%$–$76.4\%$ gradient error on multi-token spans. To prevent skip-connection leakage on multi-token spans, we strip the full rank-revealing static span subspace ($\dim \le 2k$), guaranteeing $\|g^\perp\|_2 = 0$ identically under pure skip $J = I$.

On real GPUs across three architecturally distinct open transformer families—`Qwen2.5-3B` (Pre-Norm GQA), `OLMo-2-0425-1B` (Post-Norm + QK-Norm), and `SmolLM2-1.7B` (Llama Pre-Norm)—our single-pass Theorem 2 pullback matches brute-force per-span autograd to `7.367e-07`–`9.578e-07` maximum relative $L_2$ error in `float32` (`0.001474`–`0.002425` in `float16`), clearing pre-registered numerical tolerances by two orders of magnitude. Across all three cross-family pairs, $87\%$-depth J-space debiased CKA reaches `0.8158`–`0.8510` (lifting `+0.0998` to `+0.1718` above static unembedding `CKA_U` `0.6793`–`0.7249`), while stem-disjoint Procrustes validation cosine reaches `0.6533`–`0.6659` orthogonal (`0.6817`–`0.6997` whitened) versus `0.0009`–`0.0013` under shuffled-word null rotations. Pre-registered Stage-0 frozen gate detection metrics (`PENDING_STAGE0_GATE`) and 7B observer scaling (`PENDING_7B_PAIR`) are structured for immediate integration upon completion of active GPU runs under an explicit three-way H1/H2/H3 falsification protocol.

---

## AI Involvement & Transparency Disclosure

AI coding and research agents played a heavy role across the creation, execution, analysis, auditing, and writing of this work. Specifically, AI agents assisted extensively with:

- ideation and literature synthesis;
- mathematical and experimental design refinement;
- software engineering, implementation, and unit testing;
- remote GPU experiment orchestration;
- statistical analysis and figure generation;
- automated adversarial, privacy, and number-parity auditing; and
- manuscript and documentation drafting and editing.

Every stage ran under the human author's direction, oversight, verification, and release approval. All reported empirical metrics trace to SHA-256-verified on-disk manifests checked by `scripts/verify_paper_numbers.py`, and all mathematical guarantees are backed by automated unit tests and real-GPU checks. The human author takes full responsibility for the claims, experimental protocol, and released artifacts.

---

## 1. Introduction

Detecting machine-generated text without brittle supervised classifiers remains a central open problem in trustworthy language modeling. Modern zero-shot detectors exploit statistical regularities in next-token log-probabilities $\{p(x_{t+1} \mid x_{\le t})\}_{t=1}^T$ computed by one or two observer language models: conditional probability curvature (`Fast-DetectGPT`), cross-perplexity ratios (`Binoculars`), surprisal dispersion (`DivEye`, `Lastde++`), base-vs-instruct preference discrepancy (`LAPD`, `IRM`), local entropy fluctuations, and context perturbation discrepancy (`CPD`). Despite substantial empirical progress, every such detector is a **zero-order functional** of final-layer scalar token probabilities. By late 2026, three failure modes have shown that zero-order probability statistics hit a fundamental identifiability ceiling:

1. **The Iso-Perplexity ESL and Formal-Prose Trap.** Non-native English (ESL) writing exhibits systematically lower lexical diversity and lower perplexity under pretrained LLMs (`arXiv:2304.02819v3`), triggering disproportionate false positives. Recent paired evidence over 135,389 academic papers (`arXiv:2608.26710v1`) shows that native editorial polishing further amplifies false flags, while Smirnov (`arXiv:2605.21653v2`) demonstrates that typicality-axis detectors flag polished formal-native essays as AI at up to 99.5%.
2. **Instruction-Prompted Chat Collapse.** Wang et al. (`arXiv:2610.33767v3`) show that dual-model ratio detectors (`Binoculars`) and perturbation detectors degrade sharply when shifting from unprompted continuations to instruction-prompted chat.
3. **Decoding-Time Entropy Shaping and Paraphrase Evasion.** Attacks such as `EASE` (`arXiv:2610.09976v2`) directly shape token-level surprisal and entropy distributions at decoding time to match human likelihood statistics, neutralizing detectors whose decision boundary depends exclusively on final-layer probabilities.

### Moving from Zero-Order Logits to First-Order Cross-Family Jacobian Geometry

Murphy & Brostow (`arXiv:2611.33304v1`) demonstrated that independently trained transformer families converge strongly not only in static activations, but in **Jacobian-space (`J-space`)**—the first-order output-sensitivity geometry obtained by pulling unembedding readouts backward through intermediate decoder blocks. Because RMSNorm and LayerNorm preserve internal angles up to scaled orthogonal transformations (`arXiv:2611.33304v1`, App. E), an orthogonal Procrustes rotation $R_{A \to B}$ (or per-model shrinkage-whitened map $W_{A \to B}$) fitted strictly on isolated shared vocabulary words maps one family's causal output-sensitivity workspace onto another disjoint family's workspace, recovering $92\%$ of an unconstrained linear map's cross-family steering performance and raising basis-invariant hidden-state-weighted J-space alignment to $0.91$ debiased CKA versus $0.58$ for static unembeddings (`arXiv:2611.33304v1`, App. T).

This motivates our central scientific question:

> *When two architecturally disjoint LLM families $(A, B)$ read a document $x$—authored either by a human/ESL writer or by a third unseen LLM family $G \notin \{A, B\}$ (clean, paraphrased, instruction-chat, or entropy-shaped)—do their **static-stripped, context-dependent nonlinear intermediate-layer Jacobian circuits** align differently under the isolated-word Platonic rotation $R_{A \to B}$ (and basis-invariant kernel $K_S$) even when final-layer perplexity, `Binoculars`, `Fast-DetectGPT`, `DivEye`, and `LAPD` are held identical?*

### Disciplined Pre-Registration Pruning of Confounded J-Space Candidates

Before writing code or allocating GPU compute, we mathematically stress-tested candidate Jacobian signals and explicitly **rejected** four constructions that collapse algebraically to known confounds:

- **Primal-Dual J-Lens Projection ($v_{x_{t+1}}^\top h_{\ell,t}$):** By `arXiv:2611.33304v1` Eqs. 2 and S2, $v_{x_{t+1}}^\top h_{\ell,t} = u_{x_{t+1}}^\top J_\ell h_{\ell,t} \approx u_{x_{t+1}}^\top h_{L,t} = \sigma(h_{L,t}) z_{x_{t+1}}$, collapsing directly into scalar next-token logits.
- **Unprojected Cross-Family Pullback Cosine:** Because $J_{\ell \to L}(x) = I + \Delta J_{\ell \to L}(x)$, raw pullbacks are dominated by the residual skip identity $I$ and static lexical vectors $v_m$, leaking word-frequency and tokenization fertility confounds.
- **Softmax Log-Probability Gradient Norm ($\|\nabla_{h_{\ell,t}} \log p(x_{t+1} \mid x_{\le t})\|_2$):** Scales directly with $(1 - p(x_{t+1}))$ and with J-lens norm ("loudness"), which Dimofte et al. (`arXiv:2611.38349v1`) show tracks token decodability across layers and positions. We therefore pull back **unnormalized** effective readouts $u_{x_{t+1}}$ and compare **unit-normalized directions** ($\cos$), alongside explicit J-norm controls.
- **Second-Order Steering Curvature:** Softmax Hessians collapse to output variance/entropy, while RMSNorm spherical curvature collapses to leading readout logits.

### Contributions

1. **Zero-Shot Cross-Family Jacobian-Space Detection (`ORTHOGAUGE`):** We formulate a two-tier training-free detector combining forward-only `Doc-KS-Lift` ($S_{\mathrm{C3a}}$) and static-stripped `Procrustes-ΔJ` ($S_{\mathrm{C1}}$) with explicit non-collapse controls (`Final-Layer Logit-Cov CKA` $K_{U, h_L}$, static unembedding $J = I$, static $H$-space Procrustes, and shuffled-word nulls).
2. **Non-Collapse & Invariance Theory (Theorem 1):** We prove tangent-fiber independence separating Tier 2 from all zero-order probability detectors even under identical full final states $h_{L,t}$, delineate the exact scope of Tier 1 under fixed realized probabilities versus fixed $h_{L,t}$, and prove exact $\mathrm{GL}(d)$ versus $O(d)$ invariance conditions for the word-centered cosine kernel.
3. **Exact Single-Pass Predictor-Shifted Pullback & Full Static Stripping (Theorem 2 & P0-2):** We prove and implement a custom HuggingFace `ALL_ATTENTION_FUNCTIONS` autograd operator using left-shifted predictor-position spans $\tilde{S}_m = \{t_1 - 1, \dots, t_k - 1\}$ that computes all $M$ exact span pullbacks in one suffix backward pass ($\approx 1.26\,F_{\mathrm{full}}$ at $87\%$ depth), paired with rank-revealing SVD/QR full static span subspace stripping ($\dim \le 2k$) that guarantees exact zero skip leakage under $J = I$.
4. **Pre-Registered Three-Way Falsification & Verified Multi-Architecture Foundations:** We pre-register competing hypotheses **H1** (Hyper-Platonic AI Convergence), **H2** (Zero-Order Confound Mirage / Null), and **H3** (Plato's-Cave Naturalness / Synthetic Divergence) under a hardened out-of-sample Stage-0 Kill-Gate, and verify exact $J_\ell$ extraction, real-GPU Theorem 2 VJP accuracy (`< 1e-6` in `float32`), and cross-family J-space alignment (`CKA_J` `0.8158`–`0.8510`) across three disjoint transformer architectures.

---

## 2. Related Work

### 2.1 Zero-Shot Statistical and Probability-Sequence AI Text Detection

Early zero-shot detectors measured surface likelihood curvature via mask-filling perturbations (`DetectGPT`, Mitchell et al., 2023) and analytical conditional probability curvature (`Fast-DetectGPT`, Bao et al., 2023), alongside log-rank and Log-Likelihood Log-Rank Ratio (`LRR`) baselines. Subsequent work exploited cross-model likelihood ratios and temporal probability structure: `Binoculars` (Hans et al., 2024) normalizes instruction-model perplexity by base-to-instruct cross-perplexity; `Lastde++` (Xu et al., 2024) mines multi-scale temporal dispersion of token probability sequences; `BiScope` (Guo et al., 2024) checks preceding-token memorization; `ImBD` (Chen et al., 2024) aligns stylistic preferences for revised text; `Glimpse` (Bao et al., 2024) extends white-box statistics to proprietary APIs; and `DivEye` (Basani & Chen, 2025) captures surprisal diversity.

Late-2026 zero-shot methods refine probability-space discrepancies further: `LAPD / Alignment Imprint` (Wu et al., 2026) formalizes base-vs-instruct preference discrepancy; `IRM` (Liu et al., 2026) scores implicit reward shifts $\log(p_{\mathrm{inst}}/p_{\mathrm{base}})$; `Local Entropy Fluctuations` (Wang et al., 2026) exposes `Binoculars`' collapse on instruction-prompted chat and tracks rolling entropy variability; and `CPD` (Tang et al., 2026) measures context-perturbation likelihood discrepancy. Every detector in this lineage remains a zero-order function of final-layer token probabilities, whereas ORTHOGAUGE extracts first-order intermediate-layer Jacobian sensitivity geometry across disjoint model families.

### 2.2 Mechanistic, Intrinsic-Dimension, and Internal-State Detection

Several studies examine internal representations rather than surface logits alone. `PHD` (Tulchinskii et al., 2023) estimates persistent-homology intrinsic dimension of token embeddings. More recently, `Exons-Detect` (Zhu et al., 2026) amplifies hidden-state token discrepancies, `Steer-to-Detect` (Liang & Li, 2026) probes hidden representations via steering directions, and Dugan et al. (2026) build auditable detectors from sparse autoencoders (SAEs). Crucially, Smirnov (2026) demonstrates that representation-based detectors often amplify a single surface "typicality axis" that misclassifies formal human prose as AI at 99.5%. Unlike supervised probes or static activation geometry—which we explicitly control against via Static $H$-Space Procrustes—ORTHOGAUGE is strictly zero-shot and isolates context-dependent nonlinear Jacobian routing orthogonal to static vocabulary directions.

### 2.3 ESL Bias, Contamination, Two-Sided Robustness, and Evasion

Detector evaluation has shifted sharply toward confounding and fairness audits. Liang et al. (2023) documented systematic bias against non-native English writers, and Park et al. (2026) demonstrated on 135,389 paired academic manuscripts that style and native editorial polishing confound AI detection. `RAID` (Dugan et al., 2024) standardized multi-domain adversarial evaluation across 11 generators, while Dingfelder & Riess (2025, `arXiv:2511.09200v1`) exposed widespread chat-preamble and formatting contamination in detection benchmarks, motivating strict text canonicalization. On the adversarial frontier, `DIPPER` (Krishna et al., 2023) and decoding-time entropy shaping (`EASE`, Zhou et al., 2026) evade probability-based detectors; Shill & Nandi (2026) introduce two-sided robustness testing where human prose undergoes parallel grammar/LLM polishing; and Janga & Zhan (2026) formalize length-conditional calibration and short-text abstention. Our protocol embeds canonicalization (`2511.09200v1`), paired native-edited ESL auditing, zero-peeking threshold transfer, and residualization against late-2026 scalar baselines from Stage 0 onward.

### 2.4 Platonic Representations and Jacobian-Space Geometry

Huh et al. (2024) articulated the Platonic Representation Hypothesis (PRH) for static representations. In late 2026, Murphy & Brostow (`arXiv:2611.33304v1`) extended PRH into **Jacobian-space**, proving that causal output-sensitivity operators align across disparate language and vision-language families approximately up to an orthogonal rotation, and introducing both shrinkage-whitened Procrustes transfer and the hidden-state-weighted kernel $K_S$. Parallel Jacobian-lens advances formalize working-memory geometry (Ostrow et al., 2026), show that J-lens norm ("loudness") predicts decodability (Dimofte et al., 2026)—directly motivating our unit-sphere normalization—enable Jacobian-guided latent agent communication (`J-Comm`, Wang et al., 2026), and apply Jacobian lenses to multimodal object hallucination detection (Bucciarelli et al., 2026). To the best of our knowledge, ORTHOGAUGE is the first framework uniting cross-family Jacobian-space Procrustes geometry with zero-shot AI text detection.

---

## 3. Theoretical Framework & Method

All mathematical constructions below incorporate the four P0 and five P1 adversarial audit fixes locked in [`PREREGISTRATION.md`](../PREREGISTRATION.md) prior to GPU execution.

### 3.1 Effective Readout Folding and Offline Context-Averaged J-Lens

Consider an observer causal transformer $M$ with hidden width $d_M$, $L$ decoder layers, intermediate residual stream $h_{\ell,p} \in \mathbb{R}^{d_M}$ at layer $\ell$, final pre-normalization hidden state $h_{L,p'} \in \mathbb{R}^{d_M}$, and unembedding matrix $W_U \in \mathbb{R}^{V \times d_M}$ with rows $w_t^\top$.

Following `arXiv:2611.33304v1` (App. R, Eqs. S1–S2), let final normalization act as

$$\mathrm{norm}(h_L) = \frac{g \odot P h_L}{\sigma(h_L)} + b,$$

where $P = I$ for RMSNorm (`Qwen2.5`, `OLMo-2`, `Mistral`, `SmolLM2`) and $P = I - \frac{1}{d_M}\mathbf{1}\mathbf{1}^\top$ for LayerNorm (`Falcon-7B`), with scale vector $g \in \mathbb{R}^{d_M}$ and bias $b \in \mathbb{R}^{d_M}$. Folding the linear part of normalization into unembedding row $w_t$ yields the **effective readout vector**

$$u_t^{(M)} = P\!\left(g \odot w_t\right) \in \mathbb{R}^{d_M}, \qquad z_t = \frac{\big(u_t^{(M)}\big)^\top h_L}{\sigma(h_L)} + w_t^\top b.$$

The offline context-averaged Jacobian operator at depth $\ell$ (`arXiv:2611.33304v1`, Eqs. 1–2) is

$$J_\ell^{(M)} = \mathbb{E}_{x, p}\!\left[\sum_{p' \ge p} \frac{\partial h_{L, p'}}{\partial h_{\ell, p}}\right] \in \mathbb{R}^{d_M \times d_M}, \qquad v_t^{(M)} = \big(J_\ell^{(M)}\big)^\top u_t^{(M)}.$$

**Computational Scope and Batched Extraction (P0-4).** Exact extraction of $J_\ell^{(M)}$ averages row-wise vector-Jacobian products over `128` WikiText-103 128-token passages (`64` passages for auxiliary/smaller sweep checkpoints when appropriate), using `torch.autograd.grad(..., is_grads_batched=True)` in cotangent chunks of `64` and passage microbatches of `16`, accumulating in `float64` before casting to `float32`. Because exact 7B extraction at shallow $20\%$ depth requires $\approx 733$–$1{,}466$ PFLOPs per model and exceeds atomic burst limits, primary depth evaluation is aligned strictly on $\ell \in \{53\%, 87\%\}$ (with $87\%$ as the primary Stage-0 depth).

### 3.2 Orthogonal and Shrinkage-Whitened Procrustes Maps (P1-1)

Let $\mathcal{F}$ denote an isolated anchor vocabulary of shared single-token lowercase ASCII alphabetic leading-space words ($\ge 3$ characters, `Ġ`/`▁` normalized), strictly stem-disjoint from a held-out validation word set $\mathcal{V}_{\mathrm{val}}$ (`1,000` words) and a probe bank $\mathcal{P}$ (`512` words). Zero AI or human evaluation documents are ever used to fit any rotation.

Form $\mathcal{F}$-centered J-lens anchor matrices $\tilde{X}_A \in \mathbb{R}^{|\mathcal{F}| \times d_A}$ and $\tilde{Y}_B \in \mathbb{R}^{|\mathcal{F}| \times d_B}$ with rows $v_w^{(A)\top} - \bar{v}_A^\top$ and $v_w^{(B)\top} - \bar{v}_B^\top$.

1. **Plain Orthogonal Procrustes Default ($\eta = 1.0$, P1-1):** Computing the thin SVD $U \Sigma V^\top = \tilde{Y}_B^\top \tilde{X}_A$ gives $R_{A \to B} = U V^\top \in \mathbb{R}^{d_B \times d_A}$ and $R_{B \to A} = R_{A \to B}^\top$. Plain orthogonal Procrustes has zero hyperparameters and avoids inverting poorly conditioned anchor covariances when $|\mathcal{F}| / d_B$ is moderate (e.g., $6000/4096 = 1.46$), which would otherwise amplify low-variance directions occupied by static-stripped contextual residuals.
2. **Shrinkage-Whitened Procrustes Ablation ($\eta \ge 0.1$ floor, P1-1):** With sample covariances $S_A = \frac{1}{|\mathcal{F}|}\tilde{X}_A^\top \tilde{X}_A$, $S_B = \frac{1}{|\mathcal{F}|}\tilde{Y}_B^\top \tilde{Y}_B$ and shrunk covariances $C_A = (1 - \eta) S_A + \eta \frac{\mathrm{tr}(S_A)}{d_A} I$, $C_B = (1 - \eta) S_B + \eta \frac{\mathrm{tr}(S_B)}{d_B} I$ subject to the stability floor $\eta \ge 0.1$, let $U_w \Sigma_w V_w^\top = (\tilde{Y}_B C_B^{-1/2})^\top (\tilde{X}_A C_A^{-1/2})$ and $R_w = U_w V_w^\top$:

$$W_{A \to B} = C_B^{1/2} R_w C_A^{-1/2}, \qquad W_{B \to A} = C_A^{1/2} R_w^\top C_B^{-1/2}.$$

The hyperparameter $\eta \in [0.1, 1.0)$ is selected strictly on stem-disjoint held-out word cosine $\mathcal{V}_{\mathrm{val}}$, never on detection labels.
3. **Shuffled-Word Null Rotation ($R_{A \to B}^{\mathrm{shuf}}$):** Obtained identically after randomly permuting the rows of $\tilde{Y}_B$ before SVD, preserving exact matrix spectrum and dimensionality while destroying cross-family lexical alignment.

### 3.3 Minimal Synchronized Spans and Full Static Span Subspace Stripping (P0-2)

Disjoint tokenizers $\mathcal{T}_A, \mathcal{T}_B$ segment the same UTF-8 document $x$ differently. We extract fast-tokenizer UTF-8 character offsets (normalizing SentencePiece/BPE leading-space gaps so substrings reconstruct $x[c_{m-1}:c_m]$ identically) and intersect valid token boundaries to form minimal synchronized spans $S_1, \dots, S_M$. Span $S_m = x[c_{m-1}:c_m]$ comprises predicted token indices $(t_1^A, \dots, t_{k_A}^A)$ in model $A$ and $(t_1^B, \dots, t_{k_B}^B)$ in model $B$, with boundary predictor positions $p_m^A = t_1^A - 1$ and $p_m^B = t_1^B - 1$ where both models condition on the identical character prefix $x_{< c_{m-1}}$.

Define the unnormalized span readout functional $\Phi_{S_m}^A = \sum_{j=1}^{k_A} (u_{a_j}^A)^\top h_{L, t_j^A - 1}^A$ and its **span-boundary Jacobian pullback**:

$$g_{A,m}^{\mathrm{span}}(x) = \nabla_{h_{\ell, p_m^A}^A} \Phi_{S_m}^A = \sum_{j=1}^{k_A} \left(\frac{\partial h_{L, t_j^A - 1}^A}{\partial h_{\ell, p_m^A}^A}\right)^\top u_{a_j}^A \in \mathbb{R}^{d_A}.$$

**Why 2D Static Stripping Fails on Multi-Token Spans (P0-2).** In $g_{A,m}^{\mathrm{span}}(x)$, **only the $j=1$ term ($t_1^A - 1 = p_m^A$) contains the residual skip identity $I$**; every $j \ge 2$ term ($t_j^A - 1 > p_m^A$) is strictly cross-position attention with zero identity matrix $I$. Consequently, under a pure skip network ($J_{\ell \to L} = I$), $g_{A,m}^{\mathrm{span}} = u_{a_1}^A$ rather than the summed vector $\bar{u}_m^A = \sum_{j=1}^{k_A} u_{a_j}^A$. Projecting orthogonal only to the 2D subspace $\mathrm{span}(\bar{u}_m^A, \bar{v}_m^A)$ leaks **$69.6\%$** of $\|u_{a_1}^A\|_2$ at $k_A = 2$ and **$81.0\%$** at $k_A = 3$ (at $d = 4096$), injecting tokenizer-fertility confounds whenever $k_A \neq k_B$.

**Exact Rank-Revealing Full Static Subspace Stripping (P0-2 Fix).** We construct the full static span matrix $B_m^A = [u_{a_1}^A, \dots, u_{a_{k_A}}^A, v_{a_1}^A, \dots, v_{a_{k_A}}^A] \in \mathbb{R}^{d_A \times 2k_A}$, compute its rank-revealing thin SVD (equivalent to pivoted QR on full-rank subsets, and numerically exact when $J = I$ makes $u_{a_j} = v_{a_j}$ or when subwords repeat) retaining singular vectors with $\sigma_i > 10^{-10}\,\sigma_1$ to obtain orthonormal columns $Q_m^A \in \mathbb{R}^{d_A \times r_m}$ ($r_m \le 2k_A \ll d_A$), and project in `float64`:

$$g_{A,m}^\perp(x) = g_{A,m}^{\mathrm{span}}(x) - Q_m^A (Q_m^A)^\top g_{A,m}^{\mathrm{span}}(x).$$

**Proposition (Exact Zero Pure-Skip Leakage).** *For every span length $k_A \ge 1$, every pure skip network ($J_{\ell \to L} = I$), and any repeated or distinct span tokens, $g_{A,m}^{\mathrm{span}} = u_{a_1}^A \in \mathrm{col}(B_m^A) = \mathrm{col}(Q_m^A)$, hence $\|g_{A,m}^\perp\|_2 = 0$ identically.*

### 3.4 The Two-Tier Zero-Shot Detector and Mandatory Controls

#### Tier 1 (`ORTHOGAUGE-Fast`): `Doc-KS-Lift` ($S_{\mathrm{C3a}}$, Forward-Only, Zero Tokenizer Alignment)

Given a fixed, document-independent probe bank $\mathcal{P}$ of $N = 512$ shared single-token words with precomputed static unembeddings $U_A \in \mathbb{R}^{N \times d_A}$, $U_B \in \mathbb{R}^{N \times d_B}$ and offline J-lens probes $V_A = U_A J_\ell^{(A)}$, $V_B = U_B J_\ell^{(B)}$, one forward pass per observer yields layer-$\ell$ hidden states $H_\ell^A(x) \in \mathbb{R}^{T_A \times d_A}$ and final pre-norm states $H_L^A(x) \in \mathbb{R}^{T_A \times d_A}$ (and analogously for $B$).

To prevent rank-1 topic collapse while avoiding an $O(d^3)$ matrix square root per document, we word-center $\bar{V}_A = V_A - \mathbf{1}\bar{v}_A^\top$, position-center $H_c^A = H_\ell^A - \mathbf{1}\bar{h}_\ell^{A\top}$, project out the top-1 right singular vector $e_1$ of $H_c^A$ to obtain $H_{\perp 1}^A = H_c^A - (H_c^A e_1) e_1^\top$, and form the shrunk hidden covariance $\tilde{\Sigma}_h^A(x) = (1 - \beta)\Sigma_{\perp 1}^A + \beta \frac{\mathrm{tr}(\Sigma_{\perp 1}^A)}{d_A} I$ with $\Sigma_{\perp 1}^A = \frac{1}{T_A - 1}(H_{\perp 1}^A)^\top H_{\perp 1}^A$ and $\beta = 0.05$. Letting $Z_A = \bar{V}_A (H_{\perp 1}^A)^\top \in \mathbb{R}^{N \times T_A}$, we evaluate the exact Gram matrix in $O(N T_A d_A + N^2 T_A)$ time (or $O(N^2 d_A)$ for the isotropic shrinkage term):

$$G_S^A(x) = \bar{V}_A \tilde{\Sigma}_h^A(x) \bar{V}_A^\top = \frac{1 - \beta}{T_A - 1} Z_A Z_A^\top + \beta \frac{\mathrm{tr}(\Sigma_{\perp 1}^A)}{d_A} \bar{V}_A \bar{V}_A^\top, \qquad K_S^A(x)[s, t] = \frac{G_S^A(x)_{st}}{\sqrt{G_S^A(x)_{ss}\, G_S^A(x)_{tt}}}.$$

Using exact unbiased HSIC-based debiased CKA (`dCKA`, Song et al., 2012; `arXiv:2611.33304v1`, Eq. 4), we compute:

1. **Primary `Doc-KS-Lift`:** $S_{\mathrm{C3a}}(x) = \mathrm{dCKA}\!\big(K_S^A(x), K_S^B(x)\big) - \mathrm{dCKA}\!\big(K_{U, h_\ell}^A(x), K_{U, h_\ell}^B(x)\big)$, where $K_{U, h_\ell}$ replaces $V$ with static $U$ ($J = I$) on the identical hidden states $H_\ell$.
2. **Mandatory `Final-Layer Logit-Cov CKA` Control (P0-3):** Because offline $v_w^\top h_{\ell,t}(x) = u_w^\top (J_\ell h_{\ell,t}(x)) \approx u_w^\top h_{L,t}(x)$ linearly approximates final-layer logits, we always log $K_{U, h_L}^A(x)$ formed from $U_A \tilde{\Sigma}_{h_L}^A(x) U_A^\top$ and $\mathrm{dCKA}(K_{U, h_L}^A(x), K_{U, h_L}^B(x))$, along with the stricter ablated lift $S_{\mathrm{C3a}}^{(h_L)}(x) = \mathrm{dCKA}(K_S^A, K_S^B) - \mathrm{dCKA}(K_{U, h_L}^A, K_{U, h_L}^B)$.
3. **Word-Label-Shuffled Probe Null (P1-5):** Permuting probe indices $\pi$ in $B$ gives $K_S^{B, \pi}(x) = K_S^B(x)[\pi, \pi]$ and null score $\mathrm{dCKA}(K_S^A(x), K_S^{B, \pi}(x))$.

#### Tier 2 (`ORTHOGAUGE-Full`): Symmetrized `Procrustes-ΔJ` ($S_{\mathrm{C1}}$, Single Suffix Backward Pass)

For rectangular observer widths $d_A \neq d_B$ (e.g., `Qwen2.5-7B` $d_A = 3584$ vs. `OLMo-2-1124-7B` $d_B = 4096$), directional cosine $\cos(W_{A \to B} g_A^\perp, g_B^\perp)$ is generally asymmetric. Following P1-1, we symmetrize over both map directions and compare unit-normalized static-stripped pullbacks (eliminating J-lens loudness confounds, `arXiv:2611.38349v1`):

$$S_{\mathrm{C1}}(x) = \frac{1}{2M} \sum_{m=1}^M \left[ \cos\!\Big(W_{A \to B}\, g_{A,m}^\perp(x),\; g_{B,m}^\perp(x)\Big) + \cos\!\Big(g_{A,m}^\perp(x),\; W_{B \to A}\, g_{B,m}^\perp(x)\Big) \right],$$

using plain orthogonal Procrustes ($W_{A \to B} = R_{A \to B}$, $\eta = 1.0$) as the zero-hyperparameter default and ablating shrinkage-whitened maps ($\eta \ge 0.1$) and strict single-token spans ($k_A = k_B = 1$). Combined zero-shot `ORTHOGAUGE-Full` standardizes $S_{\mathrm{C1}}$ and $S_{\mathrm{C3a}}$ strictly using mean and standard deviation $(\mu_{\mathrm{hum}}, \sigma_{\mathrm{hum}})$ estimated on unlabeled human dev texts and freezes H1/H3 sign orientations independently on the dev fold.

#### Mechanistic Companion Diagnostics

- **Rotation-Free `Local-Gram-CKA` ($S_{\mathrm{C3b}}$):** Within-document $M \times M$ cosine kernel $K_{\mathrm{doc}}^A(x)[m, n] = \cos(\bar{g}_{A,m}^\perp, \bar{g}_{A,n}^\perp)$ scored by $\mathrm{dCKA}(K_{\mathrm{doc}}^A(x), K_{\mathrm{doc}}^B(x))$. Comparing $S_{\mathrm{C3b}}$ against $S_{\mathrm{C1}}$ separates local document-specific rotational agreement ($\exists R(x)$) from global Platonic agreement ($R(x) = R_{A \to B}$).
- **Single-Model `NL-J-Decomp` ($S_{\mathrm{C2}}$, P1-1):** Strips the diagonal skip identity $\Delta g_{\ell,t}(x) = (J_{\ell \to L}^{\mathrm{diag}}(x; t) - I)^\top u_{x_{t+1}}$, $\Delta v_{x_{t+1}} = (J_\ell^{\mathrm{ref}} - I)^\top u_{x_{t+1}}$, and subtracts explicit operator typicality $\rho_{\mathrm{op}}(x, t) = \cos\!\big((J_{\ell \to L}^{\mathrm{diag}}(x; t) - I)^\top u_{\mathrm{null}},\; (J_\ell^{\mathrm{ref}} - I)^\top u_{\mathrm{null}}\big)$ measured on a fixed Rademacher probe $u_{\mathrm{null}} = \sum_{w \in \mathcal{P}} \epsilon_w \hat{u}_w$:

$$S_{\mathrm{C2}}(x) = \frac{1}{T - 1}\sum_{t=1}^{T-1}\Big[\cos\!\big(\Delta g_{\ell,t}(x),\; \Delta v_{x_{t+1}}\big) - \rho_{\mathrm{op}}(x, t)\Big].$$

### 3.5 Theorem 1: Tangent Fiber Independence and Kernel Invariance (P0-3)

**Theorem 1 (Zero-Order vs. First-Order Fiber Separation & Exact Kernel Invariance).**  
*Let $(A, B)$ be causal transformer observers of widths $d_A, d_B \ge 4$, and consider any zero-order detector $D_{\mathrm{scalar}}(x)$ that is a deterministic functional of the sequence of final pre-normalization hidden states $\{h_{L,t}^A(x), h_{L,t}^B(x)\}_{t=1}^T$ (which determine all token logits $z_t$ and probabilities $p(\cdot \mid x_{\le t})$, covering `Perplexity`, `Log-Rank`, `LRR`, `Fast-DetectGPT`, `Binoculars`, `Lastde++`, `DivEye`, `LAPD`, `IRM`, `Local Entropy Fluctuations`, and `CPD`).*

1. **(Tier 2 Fiber Freedom under Identical Full Final States):** *Suppose two documents $x^{(1)}$ and $x^{(2)}$ produce identical final pre-norm states $h_{L,t}^A(x^{(1)}) = h_{L,t}^A(x^{(2)})$ and $h_{L,t}^B(x^{(1)}) = h_{L,t}^B(x^{(2)})$ at every position $t$. Then every zero-order detector simultaneously attains $\mathrm{AUROC} = 0.500$. Yet the value constraint $F_{\ell \to L}(h_{\ell,t}; x_{<t}) = h_{L,t}$ imposes only $d$ scalar equations on the nonlinear suffix map $F_{\ell \to L}$, leaving its local Jacobian $J_{\ell \to L}(x; t) \in \mathbb{R}^{d \times d}$ unconstrained across a $d(d-1)$-dimensional tangent fiber and leaving the static-stripped direction $g_m^\perp(x) \in (\mathcal{S}_m)^\perp \subset \mathbb{R}^{d - r_m}$ ($r_m \le 2k$) completely free. In particular, there exist valid attention/SwiGLU suffix states realizing identical final states $h_{L,t}$ with $S_{\mathrm{C1}}(x^{(2)}) = +1$ and $S_{\mathrm{C1}}(x^{(1)}) = 0$.*
2. **(Tier 1 Scope under Fixed Realized Probabilities vs. Fixed Full Final States):** *If instead only the realized next-token probabilities $\{p(x_{t+1} \mid x_{\le t})\}_{t=1}^T$ (e.g., iso-perplexity ESL vs. AI pairs) are matched, the off-target $512 \times 512$ probe covariance $V_{\mathcal{P}} \tilde{\Sigma}_{h_\ell}(x) V_{\mathcal{P}}^\top$ remains unconstrained. However, if the full final state $h_{L,t}$ is fixed identically, then $V_{\mathcal{P}} \Sigma_{h_\ell} V_{\mathcal{P}}^\top$ can differ from the final-layer logit covariance $U_{\mathcal{P}} \Sigma_{h_L} U_{\mathcal{P}}^\top$ solely through the nonlinear suffix approximation residual $h_{L,t} - J_\ell h_{\ell,t}$. Therefore, testing Tier 1 against the mandatory `Final-Layer Logit-Cov CKA` control ($K_{U, h_L}$) is necessary to separate genuine intermediate-layer nonlinear J-space geometry from zero-order off-target logit covariance.*
3. **(Exact $\mathrm{GL}(d)$ vs. $O(d)$ Kernel Invariance):** *Under any invertible change of hidden basis $h \mapsto M h$ ($M \in \mathrm{GL}(d)$) with contravariant dual readout $v \mapsto M^{-\top} v$, the word-centered cosine kernel $K_S$ is **strictly $\mathrm{GL}(d)$-invariant** when $\beta = 0$ and top-1 Euclidean PC deflation is disabled ($\bar{V} M^{-1} (M \Sigma_h M^\top) M^{-\top} \bar{V}^\top = \bar{V} \Sigma_h \bar{V}^\top$). Introducing isotropic shrinkage $\beta > 0$ (default $\beta = 0.05$) and/or Euclidean top-1 PC deflation replaces $M^{-1} I M^{-\top} = (M^\top M)^{-1}$, reducing exact invariance from $\mathrm{GL}(d)$ to the **orthogonal group $O(d)$** (since $Q^\top Q = I$ for all $Q \in O(d)$).*

*Proof Sketch.* Part 1 follows because $h_{L,t}$ uniquely fixes all logits $z_t = W_U \mathrm{norm}(h_{L,t})$ and hence all functionals thereof; meanwhile the suffix map $F_{\ell \to L}(h_{\ell,t}; x_{<t})$ depends on prefix keys/values via attention weights $\alpha_{t,s}(x)$ and SwiGLU derivatives $\mathrm{SiLU}'(W_1 h)$, providing $d^2 - d = d(d-1)$ degrees of freedom in the local Jacobian consistent with any fixed output value $h_{L,t}$. Choosing prefix-conditioned nonlinear routing aligned under $R_{A \to B}$ inside $(\mathcal{S}_m)^\perp$ on $x^{(2)}$ and orthogonal inside $(\mathcal{S}_m)^\perp$ on $x^{(1)}$ achieves $S_{\mathrm{C1}}(x^{(2)}) = +1$ and $S_{\mathrm{C1}}(x^{(1)}) = 0$ (possible whenever $d - r_m \ge 2$, i.e., $d \ge 4$ for $k=1$). Part 2 follows immediately from $v_w^\top h_{\ell,t} = u_w^\top h_{L,t} - u_w^\top (h_{L,t} - J_\ell h_{\ell,t})$. Part 3 follows by direct algebraic substitution of $H \mapsto H M^\top$ and $V \mapsto V M^{-1}$ into $G_S$, noting that Euclidean inner products and top-1 right singular vectors commute with all $Q \in O(d)$ but not with non-orthogonal $M \in \mathrm{GL}(d)$. $\square$

### 3.6 Theorem 2: Exact Single-Pass Predictor-Shifted Span-Block-Detached Causal KV Pullback (P0-1 & P1-2)

Evaluating $g_{A,m}^{\mathrm{span}}(x)$ for all $M$ spans via a naive per-span autograd loop requires $M$ suffix backward passes per document ($M \approx 150$–$400$), whereas differentiating the unmasked sum $\Phi(x) = \sum_{m=1}^M \Phi_{S_m}$ allows future spans $S_{m'}$ ($m' > m$) to leak gradients backward through cached keys and values into earlier boundary positions $p_m$. Theorem 2 solves this **exactly in one suffix backward pass**.

**Theorem 2 (Exact Single-Pass Left-Shifted Predictor-Position Pullback).**  
*Detach the layer-$\ell$ hidden state (`h_l = h_l.detach().requires_grad_(True)`). Given disjoint predicted token index spans $S_m = (t_1, \dots, t_{k_m})$ ($t_j \in \{1, \dots, T - 1\}$), define the **left-shifted predictor-position partition** (P0-1):*

$$\tilde{S}_m = \{t_1 - 1, \dots, t_{k_m} - 1\} = \{p_m, \dots, p_m + k_m - 1\}, \qquad m = 1, \dots, M,$$

*assigning any uncovered prefix positions and the unused trailing position $T - 1$ to unique isolated singleton blocks, and let $M_{\mathrm{same}}[t, s] = \mathbb{I}[\mathrm{block}(t) = \mathrm{block}(s)]$. In every suffix attention layer $k \in \{\ell + 1, \dots, L\}$, replace causal attention at query position $t$ with the span-block-detached operator:*

$$s_{t, s} = \begin{cases} q_t^\top \mathrm{sg}(k_s) / \sqrt{d_k}, & s \le t \text{ and } M_{\mathrm{same}}[t, s] = 0, \\ q_t^\top k_s / \sqrt{d_k}, & s \le t \text{ and } M_{\mathrm{same}}[t, s] = 1, \end{cases} \qquad o_t = \sum_{s \le t,\, M_{\mathrm{same}}[t, s]=0} \alpha_{t, s}\, \mathrm{sg}(v_s) + \sum_{s \le t,\, M_{\mathrm{same}}[t, s]=1} \alpha_{t, s}\, v_s.$$

*Then differentiating the single scalar objective $\Phi(x) = \sum_{m=1}^M \sum_{j=1}^{k_m} u_{a_{m,j}}^\top h_{L, t_{m,j} - 1}$ with respect to $h_\ell$ yields:*

1. **Bitwise-Identical Forward Pass:** *Every suffix activation $h_{k,t}$ ($k \in \{\ell + 1, \dots, L\}$) equals standard causal attention identically, because $\mathrm{sg}(\cdot)$ is the identity in the forward pass.*
2. **Exact Within-Span Chain Rule, Zero Cross-Span Leakage:** *For every $m \in \{1, \dots, M\}$, $\left(\nabla_{h_\ell} \Phi(x)\right)_{p_m} = \nabla_{h_{\ell, p_m}} \Phi_{S_m} = g_m^{\mathrm{span}}(x)$ identically.*
3. **Full Prefix Attention-Routing Jacobian Preserved:** *Because $q_t$ is never detached, $\partial o_t / \partial q_t$ retains $100\%$ of the contextual attention-routing derivatives over the entire past prefix $x_{< c_{m-1}}$.*
4. **Complexity:** *All $M$ exact span pullbacks are obtained in one suffix backward pass at total compute cost $1 + 2(1 - \ell / L) \approx 1.26\,F_{\mathrm{full}}$ at $\ell = 87\%$ depth ($1.94\,F_{\mathrm{full}}$ at $\ell = 53\%$).*

*Proof.* Every term in $\Phi_{S_m}$ reads final states $h_{L, q}$ solely at predictor positions $q \in \tilde{S}_m$. Because causal attention forms a directed acyclic graph ($s \le t$) and $\tilde{S}_m$ is contiguous, any causal dependency path from $h_{\ell, p_m}$ ($p_m = \min \tilde{S}_m$) to $h_{L, q}$ ($q \in \tilde{S}_m$) visits only intermediate positions $r$ with $p_m \le r \le q \le \max \tilde{S}_m$, hence $r \in \tilde{S}_m$. Along every edge $(s, t)$ on such a path, $M_{\mathrm{same}}[t, s] = 1$, so $\mathrm{sg}$ is inactive and the within-span chain rule is exact. Conversely, any path from $h_{\ell, p_m}$ ($p_m \in \tilde{S}_m$) to any objective term in a different span $\Phi_{S_{m'}}$ ($m' \neq m$) must either go backward in time (impossible under causality for $m' < m$) or cross from $\tilde{S}_m$ to $\tilde{S}_{m'}$ ($m' > m$) via an attention edge $(s, t)$ with $s < \min \tilde{S}_{m'}$ and $t \in \tilde{S}_{m'}$, where $M_{\mathrm{same}}[t, s] = 0$. On every such edge, $\mathrm{sg}(k_s)$ and $\mathrm{sg}(v_s)$ zero both key and value backward gradients identically, blocking $100\%$ of cross-span leakage while leaving $\partial o_t / \partial q_t$ completely intact. $\square$

**Why the P0-1 Left-Shift Is Mandatory.** Using the unshifted token partition $S_m = \{t_1, \dots, t_k\}$ places $p_m = t_1 - 1 \in S_{m-1}$ while $t_2 - 1 = t_1 \in S_m$. Detaching across $S_m$ severs all $j \ge 2$ within-span terms from $p_m$ and leaks $u_{a_1}^\top h_{L, t_1 - 1}$ into $S_{m-1}$. In `float64` finite-difference verification on 4-layer causal Transformers ($k \in \{1, 2, 3\}$), unshifted spans incur **$18.7\%$–$76.4\%$** relative $L_2$ error on multi-token spans, whereas the left-shifted partition $\tilde{S}_m$ drops relative error to `< 1e-8` across both Pre-Norm GQA and Post-Norm + QK-Norm architectures.

**Memory-Efficient Custom Autograd Backend (P1-2).** Because fused FlashAttention/SDPA cannot apply per-pair $\mathrm{sg}(k_s, v_s)$, we register `orthogauge_span_detached` in HuggingFace `ALL_ATTENTION_FUNCTIONS` (running cleanly after `OLMo-2`'s `q_norm`/`k_norm`/RoPE and handling GQA `repeat_kv`). Prefix layers ($\le \ell$) execute native `scaled_dot_product_attention`, while suffix layers ($> \ell$) invoke a custom `torch.autograd.Function` saving only $(q, k, v, A, M_{\mathrm{same}})$ and computing backward passes via:

$$dA = dO\, v^\top, \quad dV = (A \odot M_{\mathrm{same}})^\top dO, \quad dS = A \odot \big(dA - \textstyle\sum_{s'} A dA\big), \quad dQ = dS\, k \cdot \gamma, \quad dK = (dS \odot M_{\mathrm{same}})^\top q \cdot \gamma,$$

with softmax accumulation in `float32`/`float64` and a sequence cap of `max_length = 512` (`1024` ablation).

---

## 4. Experimental Protocol

### 4.1 Verified Open-Data Evaluation Spine and Group-Disjoint Stage-0 Pilot

All benchmark texts undergo deterministic K4 canonicalization (`arXiv:2511.09200v1`): NFKC Unicode normalization, curly-quote/dash ASCII normalization, chat preamble stripping (e.g., `"Sure! Here's..."`), markdown header/emphasis stripping, and whitespace collapse. Table 1 summarizes the verified Burst A open-data spine (`results/manifests/stage0_burst_a_summary.json`, SHA-256 `b3526a10...`, elapsed `1384.61s`).

| Evaluation Artifact / Slice | Source Corpus | Verified Document Count | Composition / Coverage |
|---|---|---:|---|
| **Full Canonicalized Spine (Burst A)** | Combined 6 Open Corpora | **5,972** | All texts canonicalized; zero gated assets |
| 1. Frontier Multi-Attack (`DetectRL-X`) | `WUJUNCHAO/DetectRL-X` | 2,000 | English `test` split via `ijson` streaming (`deepseek-v3`, `gemini-2.5-flash`, `gpt-4o`, `qwen-max`) |
| 2. OOD Cross-Corpus Sanity (`MAGE`) | `yaful/MAGE` | 1,000 | `test` split for zero-peeking OOD threshold transfer |
| 3. Multi-Domain Core (`RAID`) | `liamdugan/raid` | 972 | 7 domains (`abstracts, books, news, recipes, reddit, reviews, wiki`), all 11 generators (`chatgpt, cohere, cohere-chat, gpt2, gpt3, gpt4, llama-chat, mistral, mistral-chat, mpt, mpt-chat`) |
| 4. Paired Raw vs. Native-Edited ESL | `W&I+LOCNESS` (BEA-19) | 700 | Essay-level CEFR A/B/C paired raw vs. native-edited essays (`replacement=null` guarded) |
| 5. Proficiency-Scored ELL Essays | `ELLIPSE-Corpus` | 700 | Open CC BY 4.0 ESL learner essays |
| 6. Matched ELL vs. Native Student | `PERSUADE 2.0` | 600 | Matched student essays for ESL fairness audit |
| **Stage-0 Kill-Gate Pilot** | Stratified from Spine | **600** | **`300` Human (`200` native, `100` ESL) / `300` AI (`100` clean, `100` paraphrase, `100` frontier/chat)** |
| — Pilot `dev` Fold (Sign & Norm Only) | Strictly `group_id`-disjoint | **199** | Fit $\mu_{\mathrm{hum}}, \sigma_{\mathrm{hum}}$ and freeze independent H1/H3 signs |
| — Pilot `gate` Fold (Frozen Evaluation) | Strictly `group_id`-disjoint | **401** | Out-of-sample Kill-Gate evaluation (`0%` `group_id` overlap with `dev`) |
| **Offline J-Lens Context Corpus** | `Salesforce/wikitext` (`wikitext-103-raw-v1`) | **256** | 128-token passages; `0%` overlap with evaluation spine |

*Note:* The `199 dev / 401 gate` split reflects exact deterministic `group_id`-disjoint partitioning (`assign_group_disjoint_splits`, seed `20261204`) that keeps paired `RAID` `source_id` and `DetectRL-X` human/LLM row pairs intact inside a single split (P1-4).

### 4.2 Observer Families and Verified Shared Single-Token Vocabularies

All observer models are ungated open-weight checkpoints pinned by exact HuggingFace commit SHA (`src/orthogauge/models.py`). Table 2 reports the verified shared single-token vocabulary intersections (`>= 3`-char lowercase ASCII alphabetic leading-space words) computed directly from pinned `tokenizer.json` files (`stage0_burst_a_summary.json`).

| Observer Pair / Triangle | Shared Single-Token Words | Role in Experimental Matrix |
|---|---:|---|
| `Qwen2.5-7B` $\cap$ `OLMo-2-1124-7B` | **24,047** | Primary strictly-disjoint 7B pair for `RAID` (`0%` overlap with all 11 RAID generators) |
| `Qwen2.5-7B` $\cap$ `Mistral-7B-v0.3` | **9,340** | Cross-pair variance & triangle symmetry check |
| `OLMo-2-1124-7B` $\cap$ `Mistral-7B-v0.3` | **9,339** | Primary strictly-disjoint 7B pair for `DetectRL-X` & `DeepSeek-R1-Distill` |
| All-3 Primary 7B Intersection | **9,339** | Supports `6,000` anchors + `1,000` stem-disjoint val + `512` probes |
| `SmolLM2-1.7B` $\cap$ `Qwen2.5-3B` | **16,806** | Small-scale 3-family verification triangle (with `OLMo-2-0425-1B`) |

### 4.3 Engineering Loader Guards and Split Integrity (P1-3 & P1-4)

To eliminate silent data or runtime bugs discovered during council audit, every loader enforces verified runtime guards (`src/orthogauge/data.py`, `src/orthogauge/models.py`):

- **`OLMo-2` `.bin` & Cache Guards:** `OLMo-2-1124-7B-SFT` and `-DPO` host only `.bin` weights, enforcing `torch >= 2.6` (CVE-2025-32434); `OLMo-2-1124-7B-Instruct` and `OLMo-2-0425-1B-Instruct` enforce `use_cache = False`; `Mistral-7B-v0.3` ignores duplicate `consolidated.safetensors`.
- **Streaming `DetectRL-X`:** Multi-hundred-MB single JSON arrays are streamed via `ijson.items(fh, "item")`, filtering strictly to `lang == "english"` and `split == "test"` while preserving paired `group_id`.
- **ESL Corpus Guards:** `W&I+LOCNESS` parses essay-level `wi+locness/json/{A,B,C}.{train,dev}.json` (never sentence `.m2`) and skips `replacement=null` spans cleanly before right-to-left character application; `ELLIPSE` supports the encrypted test archive password (`ellipse_test`).
- **Hard Group-Disjointness Assertion:** `assert_group_disjoint_splits` raises an `AssertionError` if any `source_id` or paired-row `group_id` crosses between `dev` and `gate` splits.

### 4.4 Hardened Stage-0 Kill-Gate and H1/H2/H3 Honesty Criteria (P1-5)

We pre-register three mutually exclusive scientific outcomes:

- **H1 (Hyper-Platonic AI Convergence):** AI text aligns *more strongly* than human/ESL text in static-stripped nonlinear J-space ($S_{\mathrm{C1}}$) and J-weighted kernel lift ($S_{\mathrm{C3a}}$), surviving iso-perplexity residualization and `Final-Layer Logit-Cov CKA` ($K_{U, h_L}$).
- **H2 (Fluency / Zero-Order Confound Mirage — Falsifying Null):** Apparent J-space separation collapses once static span subspaces, J-lens loudness norms, late-2026 scalar baselines, and $K_{U, h_L}$ are controlled.
- **H3 (Plato's-Cave Naturalness / Synthetic Divergence):** Disjoint families align *more tightly* on natural human text than on synthetic/paraphrased/chat AI text (negative sign: lower J-agreement for AI alongside high $\log p$), surviving all confound controls.

Independent sign orientations ($\pm 1$ for H1 vs. H3) and human-only standardization parameters are fit **exclusively on the `199`-doc `dev` fold** and evaluated strictly out-of-sample on the **`401`-doc frozen `gate` fold**. Table 3 specifies the hardened Stage-0 Kill-Gate (`src/orthogauge/stats.py`).

| Stage-0 Gate | Exact Quantitative Pass Criterion (Frozen Out-of-Sample `gate` Fold) | Confound / Failure Mode Guarded |
|---|---|---|
| **Numerical Gate** | Theorem 2 VJP rel. $L_2$ err $< 10^{-4}$ (`fp32`) and $< 10^{-2}$ (`fp16`/`bf16`), **AND** cross-family 87%-depth `CKA_J` $\ge 0.70$ | Exact gradient math & Platonic J-space existence |
| **Gate 1 (Raw & Null, per tier)** | Out-of-sample $\mathrm{AUROC} \ge 0.72$, **AND** beats matched null (`R_shuf` for $S_{\mathrm{C1}}$; `K_S^{B,pi}` for $S_{\mathrm{C3a}}$) by $\ge +0.15$ AUROC; for $S_{\mathrm{C3a}}$ additionally beats `Final-Layer Logit-Cov CKA` ($K_{U, h_L}$) by $\ge +0.03$ AUROC | Chance alignment & zero-order off-target logit covariance |
| **Gate 2 (Iso-PPL Independence)** | On out-of-sample iso-perplexity ESL-vs-AI slice, cubic-spline residual $r_J$ (against scalar stack `[log p_A, log p_B, Binoculars, Fast-DetectGPT, DivEye, LAPD]`) achieves $\mathrm{AUROC} \ge 0.58$ **AND** nested Logistic LRT $p < 10^{-2}$ (strict `AND` semantics) | Perplexity / scalar-baseline collinearity |
| **Gate 3 (J-Space Specificity)** | Beats **both** static unembedding ($J = I$) **AND** static $H$-space Procrustes by $\ge +0.03$ AUROC (or $\ge +3.0$ pp $\mathrm{TPR@1\%FPR}$) | Static activation / skip-connection leakage |
| **Decision Matrix** | `PROCEED_FULL` (T1 & T2 pass) · `PIVOT_TIER1_ONLY` (T1 only passes; skip Stage-3 backward passes) · `PIVOT_TIER2_ONLY` (T2 only passes) · `HALT_H2_NULL` (both fail; halt expansion and report verified null) | Eliminates post-hoc HARKing & sunk-cost continuation |

---

## 5. Empirical Verification & Results

### 5.1 Verified Three-Family Offline $J_\ell$ Extraction (`87%` Depth)

We executed exact batched context-averaged $J_\ell$ extraction across three completely disjoint transformer architectures—covering Pre-Norm GQA (`Qwen/Qwen2.5-3B`), Post-Norm + QK-Norm (`allenai/OLMo-2-0425-1B`), and Llama-style Pre-Norm (`HuggingFaceTB/SmolLM2-1.7B`)—on real NVIDIA Tesla T4 GPUs (`results/manifests/j_*_l87_metrics.json`). Every checkpoint is pinned by exact HuggingFace revision SHA and accompanied by a SHA-256 artifact manifest. Table 4 reports the live-verified extraction metrics.

| Observer Model | Architecture / Norm | Pinned Revision SHA (`[:12]`) | Width $d$ / Layers $L$ | Layer $\ell$ (`87%`) | WikiText Passages | Frobenius Norm $\lVert J_\ell \rVert_F$ | Extraction Time (s) | Total Wall Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-3B` | Pre-Norm RMSNorm + GQA | `3aab1f1954e9` | `2048` / `36` | `31` | `64` | `55.3986` | `1055.18` | `1251.30` |
| `allenai/OLMo-2-0425-1B` | Post-Norm RMSNorm + QK-Norm | `a1847dff3500` | `2048` / `16` | `13` | `128` | `90.9215` | `965.16` | `1071.29` |
| `HuggingFaceTB/SmolLM2-1.7B` | Llama Pre-Norm RMSNorm | `effd688a1292` | `2048` / `24` | `20` | `128` | `77.2150` | `1169.89` | `1237.55` |

All three runs completed cleanly within a single atomic burst (`17.9`–`20.9` min wall time on Tesla T4), producing well-conditioned exact $2048 \times 2048$ Jacobian operators across distinct normalization topologies.

### 5.2 Real-GPU Theorem 2 Single-Pass VJP Verification (P0-1 & P1-2)

Before computing any downstream detection scores, we verified Theorem 2's custom `orthogauge_span_detached` attention backend (`SpanBlockDetachedAttentionFn`) directly against brute-force per-span PyTorch autograd (zero attention detaching) on real GPU checkpoints across all three architectures (`n_docs_fp32 = 4`, `n_docs_low = 10` in `torch.float16` on Tesla T4). Table 5 reports exact relative $L_2$ errors from `results/manifests/j_*_l87_metrics.json`.

| Observer Model | Architecture Family | `float32` Max Rel. $L_2$ Err (`n=4`) | `float32` Mean Rel. $L_2$ Err (`n=4`) | `float16` Max Rel. $L_2$ Err (`n=10`) | `float16` Mean Rel. $L_2$ Err (`n=10`) | Numerical Gate Status |
|---|---|---:|---:|---:|---:|:---:|
| `Qwen/Qwen2.5-3B` | Pre-Norm GQA | `8.473e-07` | `7.880e-07` | `0.001777` | `0.001418` | **PASS** (`< 1e-4` / `< 1e-2`) |
| `allenai/OLMo-2-0425-1B` | Post-Norm + QK-Norm | `9.578e-07` | `7.788e-07` | `0.002425` | `0.001710` | **PASS** (`< 1e-4` / `< 1e-2`) |
| `HuggingFaceTB/SmolLM2-1.7B` | Llama Pre-Norm | `7.367e-07` | `6.047e-07` | `0.001474` | `0.001223` | **PASS** (`< 1e-4` / `< 1e-2`) |

Every architecture clears the `float32` gate (`< 1e-4`) by more than **100×** (`7.367e-07` to `9.578e-07`) and clears the low-precision `float16` gate (`< 1e-2`) by **4.1×–6.8×** (`0.001474` to `0.002425`). In addition, our offline `float64` unit suite (`tests/test_theorem2_fd.py`, `tests/test_static_stripping.py`, `tests/test_kernels_and_procrustes.py`) verifies central finite-difference agreement `< 1e-8` across $k \in \{1, 2, 3\}$ on both Pre-Norm GQA and Post-Norm+QK-Norm 4-layer causal Transformers (while confirming that unshifted spans fail with `> 5%`—up to `76.4%`—error), verifies exact pure-skip zero leakage ($\|g^\perp\|_2 < 10^{-10}$) for $k \in \{1, 2, 3, 4\}$ at $d = 4096$, and confirms exact $\mathrm{GL}(d)$ invariance at $\beta = 0$ versus $O(d)$ invariance at $\beta = 0.05$.

![Real-GPU Theorem 2 Single-Pass VJP Verification Across Three Transformer Architectures](figures/fig2_theorem2_vjp_verification.png)

*Figure 2 (`paper/figures/fig2_theorem2_vjp_verification.png`): Real-GPU relative $L_2$ error of Theorem 2's single-pass left-shifted predictor-position span-block-detached pullback versus brute-force per-span autograd across Pre-Norm GQA (`Qwen2.5-3B`), Post-Norm + QK-Norm (`OLMo-2-0425-1B`), and Llama Pre-Norm (`SmolLM2-1.7B`) in `float32` and `float16` against pre-registered gates (`1e-4` and `1e-2`).*

### 5.3 Three-Family Cross-Architecture Platonic Alignment & Procrustes Transfer

Using the verified $87\%$-depth Jacobian operators, we evaluated pairwise cross-family geometry across all three pairs on stem-disjoint held-out vocabulary words (`results/manifests/small3_triangle_alignment.json`, SHA-256 `24c00392...`). Table 6 summarizes debiased CKA for J-space (`CKA_J`), static unembedding (`CKA_U`, i.e., $J = I$), and static hidden states (`CKA_H`), together with symmetrized held-out transfer cosine for plain orthogonal Procrustes ($\eta = 1.0$), shrinkage-whitened Procrustes ($\eta \ge 0.1$), static $H$-space Procrustes, and shuffled-word null rotations ($R^{\mathrm{shuf}}$).

| Cross-Family Pair (`87%` Depth) | `CKA_J` (J-Space) | `CKA_U` ($J = I$) | J-over-U Lift ($\Delta$) | `CKA_H` (Static $H$) | Orth. Val $\cos_{\mathrm{sym}}$ ($\eta = 1.0$) | Best Whitened $\eta$ | Whitened Val $\cos_{\mathrm{sym}}$ | Static $H$ Val $\cos_{\mathrm{sym}}$ | Shuffled Null $R^{\mathrm{shuf}}$ $\cos_{\mathrm{sym}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B` $\leftrightarrow$ `OLMo-2-0425-1B` | `0.8158` | `0.7054` | `+0.1104` | `0.8640` | `0.6533` | `0.20` | `0.6923` | `0.6886` | `0.0009` |
| `Qwen2.5-3B` $\leftrightarrow$ `SmolLM2-1.7B` | `0.8510` | `0.6793` | `+0.1718` | `0.8674` | `0.6627` | `0.35` | `0.6817` | `0.6991` | `0.0010` |
| `OLMo-2-0425-1B` $\leftrightarrow$ `SmolLM2-1.7B` | `0.8247` | `0.7249` | `+0.0998` | `0.9016` | `0.6659` | `0.20` | `0.6997` | `0.7036` | `0.0013` |

![Cross-Family Platonic J-Space Alignment and Procrustes Transfer Geometry](figures/fig1_cross_family_geometry.png)

*Figure 1 (`paper/figures/fig1_cross_family_geometry.png`): Three-family cross-architecture debiased CKA (`CKA_J` vs. `CKA_U` vs. `CKA_H`) and stem-disjoint held-out Procrustes transfer cosine (orthogonal $\eta = 1.0$, whitened $\eta \ge 0.1$, static $H$-space, and shuffled null $R^{\mathrm{shuf}}$) at $87\%$ depth.*

**Key Scientific Observations from the Verified Alignment Triangle:**

1. **Strong Cross-Architecture Platonic Convergence Across Normalization Topologies:** Every pair exceeds the Stage-0 Numerical Gate (`CKA_J >= 0.70`) by `+0.1158` to `+0.1510`, spanning Pre-Norm GQA, Post-Norm + QK-Norm, and Llama Pre-Norm families. Pulling static unembeddings backward through only the top $13\%$ of layers lifts cross-family CKA by **`+0.0998` to `+0.1718`** over static unembeddings (`CKA_U`).
2. **Clean Stem-Disjoint Rotational Transfer and Exact Zero Null:** Zero-hyperparameter orthogonal Procrustes ($\eta = 1.0$) transfers held-out word J-lens directions at `0.6533`–`0.6659` cosine (`0.6817`–`0.6997` with shrinkage whitening at $\eta \in \{0.20, 0.35\}$, well above our `0.10` stability floor), while shuffled-word null rotations collapse to `0.0009`–`0.0013`, confirming zero vocabulary leakage.
3. **Why Gate 3 Static $H$-Space Controls Are Essential:** Static hidden-state alignment on isolated words is also high (`CKA_H` `0.8640`–`0.9016`; static $H$ Procrustes cosine `0.6886`–`0.7036`). This empirical finding directly validates our pre-registered Gate 3 requirement that J-space detectors must outperform both $J = I$ and Static $H$-Space Procrustes—rather than merely beating random chance—before claiming a uniquely Jacobian-space detection effect.

### 5.4 Stage-0 600-Doc Frozen Kill-Gate Results (`PENDING_STAGE0_GATE`)

*Status:* Scoring of all three disjoint observer pairs across the `600`-document Stage-0 pilot (`199 dev / 401 frozen gate`) together with all mandatory controls (`K_{U, h_L}`, `J = I`, Static $H$-Space, `R_shuf`, `K_S^{B,pi}`) and late-2026 scalar baselines (`Binoculars`, `Fast-DetectGPT`, `DivEye`, `LAPD`, `IRM`, `Lastde++`, `Local Entropy Fluctuations`, `PPL`, `PHD`) is actively executing on Colab GPUs. Tables 7 and 8 define the exact frozen reporting schema ready for live manifest ingestion without structural edits.

#### Table 7: Frozen Out-of-Sample Gate Leaderboard (`n = 401`, `PENDING_STAGE0_GATE`)

| Method / Control / Baseline | Category | Frozen Dev Sign | Gate AUROC (95% Cluster CI) | TPR@1%FPR | Iso-PPL Resid. AUROC | Nested LRT $p$ | Realized Native / ESL FPR at Dev 1% |
|---|---|---:|---:|---:|---:|---:|---:|
| `ORTHOGAUGE-Fast` ($S_{\mathrm{C3a}}$) | Tier 1 J-Space | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Doc-KS-Lift vs. h_L` ($S_{\mathrm{C3a}}^{(h_L)}$) | Tier 1 Ablation | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `ORTHOGAUGE-Full` ($S_{\mathrm{C1}}$ Orth., $\eta = 1.0$) | Tier 2 J-Space | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `S_C1` Whitened ($\eta \ge 0.1$) | Tier 2 Ablation | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `S_C1` Single-Token ($k_A = k_B = 1$) | Fertility Control | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Local-Gram-CKA` ($S_{\mathrm{C3b}}$) | Rotation-Free Diag. | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Final-Layer Logit-Cov CKA` ($K_{U, h_L}$) | P0-3 Control | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Static Unembedding` ($K_{U, h_\ell}$, $J = I$) | Gate 3 Control | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Static H-Space Procrustes` | Gate 3 Control | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Shuffled Procrustes` ($R^{\mathrm{shuf}}$) | Gate 1 Null | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Word-Shuffled Probe` ($K_S^{B, \pi}$) | Gate 1 Null | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Binoculars` (Late-2026 SOTA) | Dual-Model Scalar | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | — | — | `PENDING_STAGE0_GATE` |
| `Fast-DetectGPT` | Scalar Curvature | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | — | — | `PENDING_STAGE0_GATE` |
| `DivEye` | Surprisal Diversity | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | — | — | `PENDING_STAGE0_GATE` |
| `LAPD / Alignment Imprint` | Preference Discrepancy | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | — | — | `PENDING_STAGE0_GATE` |
| `Perplexity` (NLL) | Zero-Order Baseline | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | — | — | `PENDING_STAGE0_GATE` |

#### Table 8: Stage-0 Kill-Gate Verdict Summary Across Observer Pairs (`PENDING_STAGE0_GATE`)

| Disjoint Pair | Numerical Gate | Tier 1 ($S_{\mathrm{C3a}}$) G1 / G2 / G3 | Tier 2 ($S_{\mathrm{C1}}$) G1 / G2 / G3 | Frozen Direction (H1/H2/H3) | Stage-0 Decision |
|---|:---:|:---:|:---:|:---:|:---:|
| `Qwen2.5-3B` $\leftrightarrow$ `OLMo-2-0425-1B` | **PASS** | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `Qwen2.5-3B` $\leftrightarrow$ `SmolLM2-1.7B` | **PASS** | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |
| `OLMo-2-0425-1B` $\leftrightarrow$ `SmolLM2-1.7B` | **PASS** | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` | `PENDING_STAGE0_GATE` |

### 5.5 Primary 7B Cross-Family Scaling & Multi-Depth Results (`PENDING_7B_PAIR`)

*Status:* Extraction of exact $87\%$-depth (and, conditional on Stage-0 Kill-Gate passage, $53\%$-depth) $J_\ell$ operators and frozen gate evaluation for the primary ungated Apache-2.0 7B triangle (`Qwen/Qwen2.5-7B`, `allenai/OLMo-2-1124-7B`, `mistralai/Mistral-7B-v0.3`) is queued on high-memory GPUs.

| Primary 7B Pair | Depth $\ell$ | `CKA_J` | `CKA_U` | Orth. Val $\cos_{\mathrm{sym}}$ | `fp32` / `bf16` VJP Max Err | Gate AUROC ($S_{\mathrm{C3a}}$ / $S_{\mathrm{C1}}$) | Iso-PPL Resid. AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` $\leftrightarrow$ `OLMo-2-1124-7B` | `87%` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` |
| `OLMo-2-1124-7B` $\leftrightarrow$ `Mistral-7B-v0.3` | `87%` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` |
| `Qwen2.5-7B` $\leftrightarrow$ `Mistral-7B-v0.3` | `87%` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` |
| `Qwen2.5-7B` $\leftrightarrow$ `OLMo-2-1124-7B` | `53%` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` | `PENDING_7B_PAIR` |

---

## 6. Limitations, Ethics & Reproducibility

### 6.1 Methodological Limitations

1. **White-Box Observer Requirement.** While ORTHOGAUGE requires zero access to the *generator* LLM $G$ (and is evaluated strictly on unseen generator families $G \notin \{A, B\}$), it requires white-box forward/backward access to two open-weight observer families $(A, B)$ to extract $J_\ell$ and run Theorem 2 suffix pullbacks.
2. **Sequence Length Cap and Short-Text Floor.** Primary scoring truncates inputs at `max_length = 512` tokens (`1024` ablation) so suffix backward memory stays bounded under `25 GB` VRAM. Consistent with Janga & Zhan (`arXiv:2611.10901v1`), short passages yield fewer synchronized spans and higher covariance variance, requiring explicit length-bucket reporting and abstention below reliability floors.
3. **Current Empirical Scope.** Verified on-disk GPU results currently establish three-family $J_\ell$ extraction, real-GPU Theorem 2 VJP exactness, and cross-family Platonic alignment at the 1B–3B scale (`Qwen2.5-3B`, `OLMo-2-0425-1B`, `SmolLM2-1.7B`), while the Burst A canonicalized spine covers `5,972` documents (including 7 of 8 `RAID` domains prior to full spine expansion). All detection AUROC, ESL fairness, and 7B scaling conclusions remain strictly contingent on the pending out-of-sample Stage-0 Kill-Gate (`PENDING_STAGE0_GATE`) and 7B runs (`PENDING_7B_PAIR`).
4. **Compute Overhead vs. Tier-1 Pivot.** Tier 2 adds a single suffix backward pass ($\approx 1.26\,F_{\mathrm{full}}$ at $87\%$ depth). Our pre-registered `PIVOT_TIER1_ONLY` rule cleanly eliminates backward-pass cost if Tier 1 passes while Tier 2 does not.

### 6.2 Ethics and ESL Fairness Commitment

False accusations of AI generation carry severe academic and professional harm, falling disproportionately on non-native English writers (`arXiv:2304.02819v3`; `arXiv:2608.26710v1`). ORTHOGAUGE is designed as an audit-grade scientific measurement tool rather than a punitive binary gate: any ESL fairness claim is pre-registered to require realized ESL and native-edited FPR $\le 3.0\%$ at a native-calibrated $1\%$ FPR threshold (strictly outperforming scalar baselines), and will be explicitly retracted if realized ESL FPR exceeds pre-registered bounds. Likewise, if Stage 0 triggers `HALT_H2_NULL`, we commit to reporting the verified falsification finding honestly rather than tuning hyperparameters post hoc.

### 6.3 Reproducibility and Automated Verification

- **Pinned Assets & Deterministic Hashing:** Every model checkpoint is pinned by exact HuggingFace commit SHA (`configs/orthogauge_v1.1.yaml`, `src/orthogauge/models.py`), all splits use deterministic SHA-256 group hashing (`seed = 20261204`), and every experimental output writes a companion SHA-256 manifest in `results/manifests/`.
- **Automated Number & Privacy Verification:** `scripts/verify_paper_numbers.py` enforces exact tolerance matching (`<= 0.0005`) between every reported number in this manuscript / `README.md` and `results/manifests/*.json`, verifies GFM/LaTeX rendering hygiene, and fails in default strict mode if any `PENDING_*` placeholder or missing figure link remains. `scripts/audit_privacy.py` scans tracked files and git history to guarantee zero leaked emails, local home paths, or credentials.
- **AI Involvement Disclosure:** Heavy AI agent involvement across design, coding, GPU orchestration, analysis, auditing, and writing—under human author direction, oversight, verification, and release approval—is disclosed in full in the [AI Involvement & Transparency Disclosure](#ai-involvement--transparency-disclosure) section immediately following the Abstract.

---

## 7. References

1. **Murphy, R. & Brostow, G.** (2026). *The Platonic Representation Hypothesis in Jacobian-Space: Language and Vision Models Agree Approximately Up to a Rotation.* [`arXiv:2611.33304v1`](https://arxiv.org/abs/2611.33304).
2. **Huh, M., Cheung, B., Wang, T., & Isola, P.** (2024). *The Platonic Representation Hypothesis.* [`arXiv:2405.07987v5`](https://arxiv.org/abs/2405.07987).
3. **Ostrow, M., Qian, D., Liu, T., & Fiete, I.** (2026). *A Mathematical Theory of the Jacobian Lens.* [`arXiv:2610.31955v3`](https://arxiv.org/abs/2610.31955).
4. **Dimofte, A., Bau, D., Giulianelli, M., & Sarti, G.** (2026). *Model Internals Speak Volumes: J-Lens Loudness Predicts Decodability.* [`arXiv:2611.38349v1`](https://arxiv.org/abs/2611.38349).
5. **Wang, X., Wang, W., Seneviratne, S., Chen, K., Xia, Y., et al.** (2026). *J-Comm: Jacobian-Guided Latent Communication between LLM Agents.* [`arXiv:2610.32871v1`](https://arxiv.org/abs/2610.32871).
6. **Bucciarelli, D., Zhang, C., Salihu, D., Cornia, M., et al.** (2026). *When Text Lies, Patches Don't: Jacobian Lenses for Object Hallucination Detection in Multimodal LLMs.* [`arXiv:2612.04517v1`](https://arxiv.org/abs/2612.04517).
7. **Mitchell, E., Lee, Y., Khazatsky, A., Manning, C. D., & Finn, C.** (2023). *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.* [`arXiv:2301.11305v2`](https://arxiv.org/abs/2301.11305).
8. **Bao, G., Zhao, Y., Teng, Z., Yang, L., & Zhang, Y.** (2023). *Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature.* [`arXiv:2310.05130v3`](https://arxiv.org/abs/2310.05130) (ICLR 2024).
9. **Hans, A., Schwarzschild, A., Cherepanova, V., Kazemi, H., et al.** (2024). *Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text.* [`arXiv:2401.12070v3`](https://arxiv.org/abs/2401.12070) (ICML 2024).
10. **Xu, Y., Wang, Y., Bi, Y., Cao, H., Lin, Z., et al.** (2024). *Training-free LLM-generated Text Detection by Mining Token Probability Sequences* (`Lastde++`). [`arXiv:2410.06072v1`](https://arxiv.org/abs/2410.06072) (ICLR 2025).
11. **Guo, H., Cheng, S., Jin, X., Zhang, Z., et al.** (2024). *BiScope: AI-generated Text Detection by Checking Memorization of Preceding Tokens.* NeurIPS 2024 (OpenReview `Hew2JSDycr`).
12. **Chen, J., Zhu, X., Liu, T., Chen, Y., Chen, X., et al.** (2024). *Imitate Before Detect: Aligning Machine Stylistic Preference for Machine-Revised Text Detection* (`ImBD`). [`arXiv:2412.10432v2`](https://arxiv.org/abs/2412.10432) (AAAI 2025).
13. **Bao, G., Zhao, Y., He, J., & Zhang, Y.** (2024). *Glimpse: Enabling White-Box Methods to Use Proprietary Models for Zero-Shot LLM-Generated Text Detection.* [`arXiv:2412.11506v2`](https://arxiv.org/abs/2412.11506) (ICLR 2025).
14. **Basani, A. R. & Chen, P.-Y.** (2025). *Diversity Boosts AI-Generated Text Detection* (`DivEye`). [`arXiv:2509.18880v3`](https://arxiv.org/abs/2509.18880) (TMLR).
15. **Wu, J., Huang, K., Hu, D., Chen, B., Wu, H., et al.** (2026). *Alignment Imprint: Zero-Shot AI-Generated Text Detection via Provable Preference Discrepancy* (`LAPD`). [`arXiv:2604.16923v2`](https://arxiv.org/abs/2604.16923).
16. **Liu, R., Huang, H., Xiao, X., & Wu, Z.** (2026). *Zero-Shot Detection of LLM-Generated Text via Implicit Reward Model* (`IRM`). [`arXiv:2604.21223v1`](https://arxiv.org/abs/2604.21223).
17. **Wang, X., Rushing, B., Chen, Z., & Zeng, Z.** (2026). *Local Entropy Fluctuations for Black-Box LLM-Generated Text Detection.* [`arXiv:2610.33767v3`](https://arxiv.org/abs/2610.33767).
18. **Tang, Y., Li, J., Wang, Y., Yang, Z., Liu, J., et al.** (2026). *Beyond Fixed-Context Likelihood: Zero-Shot AI-Generated Text Detection via Context Perturbation Discrepancy* (`CPD`). [`arXiv:2611.32778v1`](https://arxiv.org/abs/2611.32778).
19. **Tulchinskii, E., Kuznetsov, K., Kushnareva, L., Cherniavskii, D., et al.** (2023). *Intrinsic Dimension Estimation for Robust Detection of AI-Generated Texts* (`PHD`). [`arXiv:2306.04723v2`](https://arxiv.org/abs/2306.04723) (NeurIPS 2023).
20. **Zhu, X., Ren, Y., Fang, F., Wang, S., Cao, Y., et al.** (2026). *Exons-Detect: Identifying and Amplifying Exonic Tokens via Hidden-State Discrepancy for Robust AI-Generated Text Detection.* [`arXiv:2603.24981v1`](https://arxiv.org/abs/2603.24981).
21. **Liang, L. & Li, X.** (2026). *Steer-to-Detect: Probing Hidden Representations for Detection of LLM-Generated Texts.* [`arXiv:2605.12890v2`](https://arxiv.org/abs/2605.12890).
22. **Smirnov, A.** (2026). *Amplifying, Not Learning: The Price of Out-of-Distribution Generalization in AI-Text Detection.* [`arXiv:2605.21653v2`](https://arxiv.org/abs/2605.21653).
23. **Dugan, L., McDougall, C., Denton, M., Pham, P., Kaeser-Chen, C., et al.** (2026). *Building Auditable AI Text Detectors with Sparse Autoencoders.* [`arXiv:2610.30006v1`](https://arxiv.org/abs/2610.30006).
24. **Krishna, K., Song, Y., Karpinska, M., Wieting, J., & Iyyer, M.** (2023). *Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense* (`DIPPER`). [`arXiv:2303.13408v2`](https://arxiv.org/abs/2303.13408).
25. **Liang, W., Yuksekgonul, M., Mao, Y., Wu, E., & Zou, J.** (2023). *GPT detectors are biased against non-native English writers.* [`arXiv:2304.02819v3`](https://arxiv.org/abs/2304.02819).
26. **Dugan, L., Hwang, A., Trhlik, F., Ludan, J. M., et al.** (2024). *RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors.* [`arXiv:2405.07940v2`](https://arxiv.org/abs/2405.07940) (ACL 2024).
27. **Dingfelder, P. & Riess, C.** (2025). *Sure! Here's a short and concise title for your paper: "Contamination in Generated Text Detection Benchmarks".* [`arXiv:2511.09200v1`](https://arxiv.org/abs/2511.09200).
28. **Park, H., Jeong, G., & Kim, B.** (2026). *Style as a Confound: False Positives in AI Detection of Non-Native Academic Writing.* [`arXiv:2608.26710v1`](https://arxiv.org/abs/2608.26710).
29. **Zhou, J., Wong, K., Wang, J., & Zhou, J.** (2026). *EASE: Entropy-Adaptive Distribution Shaping for Evading AI-generated Text Detectors.* [`arXiv:2610.09976v2`](https://arxiv.org/abs/2610.09976).
30. **Shill, A. C. & Nandi, R. N.** (2026). *Attacking Only Half the Data: Two-Sided Evaluation of AI-Text Detector Robustness.* [`arXiv:2610.18151v1`](https://arxiv.org/abs/2610.18151).
31. **Janga, R. & Zhan, J.** (2026). *How Short Is Too Short? Length-Conditional Calibration and Abstention for Detecting AI-Generated Text.* [`arXiv:2611.10901v1`](https://arxiv.org/abs/2611.10901).
32. **Song, L., Smola, A., Gretton, A., Bedo, J., & Borgwardt, K.** (2012). *Feature Selection via Dependence Maximization.* Journal of Machine Learning Research (JMLR), 13, 1393–1434.
33. **DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L.** (1988). *Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach.* Biometrics, 44(3), 837–845.
