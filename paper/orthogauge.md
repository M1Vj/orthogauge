# ORTHOGAUGE: Zero-Shot Cross-Family Jacobian-Space AI Text Detection via Procrustes-Aligned Tangent Geometry

**Version:** 1.1.0 (Pre-Registered Specification & Complete Stage-0 Three-Family Falsification Report)  
**Primary Theoretical Foundation:** Murphy & Brostow ([`arXiv:2611.33304v1`](https://arxiv.org/abs/2611.33304), 24 Nov 2026)  
**Pre-Registration & Frozen Configuration:** [`PREREGISTRATION.md`](../PREREGISTRATION.md) · [`configs/orthogauge_v1.1.yaml`](../configs/orthogauge_v1.1.yaml)  
**Artifact Status:** All empirical artifacts—including the `5,972`-document canonicalized open-data spine, `600`-document `group_id`-disjoint Stage-0 pilot (`199 dev / 401 gate`), three-family exact `87%`-depth $`J_\ell`$ operators, real-GPU Theorem 2 VJP verification, three-family cross-architecture alignment, complete 3-pair 10,000-resample Stage-0 Kill-Gate evaluation (`HALT_H2_NULL` on 3/3 pairs), and four publication figures (`paper/figures/fig1`–`fig4`)—are verified from SHA-256 on-disk manifests in [`results/manifests/`](../results/manifests/). Full Stages 1–4 spine expansion and 7B observer scaling are intentionally halted under the pre-registered Kill-Gate.

---

## Abstract

Zero-shot statistical detectors for AI-generated text—including `Binoculars`, `Fast-DetectGPT`, `Lastde++`, `DivEye`, `LAPD`, `IRM`, `Local Entropy Fluctuations`, and `CPD`—are restricted to using only zero-order functionals of final-layer token probability sequences. By late 2026, three structural failure regimes have exposed the limits of scalar probability detectors. These include false positives on low-perplexity non-native (ESL) and formally edited prose, sharp degradation on instruction-prompted chat, and decoding-time entropy-shaping attacks (`EASE`) that directly match human surface surprisal statistics.

Extending the Platonic Representation Hypothesis in Jacobian-Space (`arXiv:2611.33304v1`), we develop **ORTHOGAUGE**, a training-free, zero-shot cross-family detection framework that shifts analysis from zero-order token logits to **first-order nonlinear Jacobian-space (`J-space`) tangent geometry**. This is performed across completely disjoint transformer families. ORTHOGAUGE pairs two complementary statistics: (i) **Tier 1 (`ORTHOGAUGE-Fast`, `Doc-KS-Lift`, $`S_{\mathrm{C3a}}`$)**—a forward-only, $`O(d)`$-invariant, word-centered J-space probe covariance kernel lift evaluated against both layer-$`\ell`$ static unembeddings ($`J = I`$) and a mandatory **Final-Layer Logit-Covariance CKA** control ($`K_{U, h_L}`$); and (ii) **Tier 2 (`ORTHOGAUGE-Full`, `Procrustes-ΔJ`, $`S_{\mathrm{C1}}`$)**—a symmetrized, unit-normalized cross-family consensus over **static-stripped** contextual span pullbacks mapped through an isolated-vocabulary orthogonal Procrustes rotation $`R_{A \to B}`$ that never sees AI or human training text.

We prove two foundational results. **Theorem 1 (Tangent Fiber Independence)** proves that if final pre-normalization states are fixed, all zero-order probability detectors are simultaneously forced to $`\mathrm{AUROC} = 0.500`$, while static-stripped contextual pullbacks stay free along a $`d(d-1)`$-dimensional tangent fiber. It also characterizes exact $`\mathrm{GL}(d)`$ versus $`O(d)`$ kernel invariance under isotropic shrinkage. **Theorem 2 (Single-Pass Predictor-Shifted Span-Block-Detached Causal KV Pullback)** proves that partitioning suffix attention by **left-shifted predictor-position spans** $`\tilde{S}_m = \{t_1 - 1, \dots, t_k - 1\}`$ computes exact multi-token span pullbacks for all $`M`$ spans simultaneously in just one suffix backward pass ($`\approx 1.26\,F_{\mathrm{full}}`$ at $`87\%`$ depth). This resolves an off-by-one boundary defect which otherwise causes $`4.2\%`$–$`63.8\%`$ gradient error on multi-token spans ($`4.2\%`$–$`12.2\%`$ on Pre-Norm GQA and $`18.4\%`$–$`63.8\%`$ on Post-Norm + QK-Norm). To prevent skip-connection leakage on multi-token spans, we strip the full rank-revealing static span subspace ($`\dim \le 2k`$), guaranteeing $`\|g^\perp\|_2 = 0`$ identically under pure skip $`J = I`$.

Across three architecturally distinct open transformer families—`Qwen2.5-3B` (Pre-Norm GQA), `OLMo-2-0425-1B` (Post-Norm + QK-Norm), and `SmolLM2-1.7B` (Llama Pre-Norm)—on real NVIDIA Tesla T4 GPUs, our single-pass Theorem 2 pullback matches brute-force per-span autograd to a maximum relative $`L_2`$ error of `7.367e-07`–`9.578e-07` in `float32` (`0.001474`–`0.002425` in `float16`), clearing pre-registered numerical gates by two orders of magnitude. For all three cross-family pairs, $`87\%`$-depth J-space debiased CKA reaches `0.8158`–`0.8510` (`+0.0998` to `+0.1718` above static unembedding `CKA_U` `0.6793`–`0.7249`). Meanwhile, stem-disjoint Procrustes validation gets a cosine similarity of `0.6533`–`0.6659` orthogonal (`0.6817`–`0.6997` whitened), corresponding to `>510×` orthogonal and `>540×` whitened over the shuffled-word null (`0.0009`–`0.0013`).

Evaluating all three disjoint pairs on the frozen out-of-sample `401`-document Stage-0 Kill-Gate (`10,000` cluster-bootstrap resamples, `dev`-locked `H3: Human > AI` sign `-1`) produces a **unanimous 3/3 falsification verdict (`HALT_H2_NULL`)**. Tier 1 (`S_C3a`) fails outright, scoring `0.523`–`0.630` Gate AUROC against `0.596`–`0.637` for the shuffled null, with Iso-PPL spline-residualized scores of `0.376`–`0.550` that are never significant at $`p < 0.01`$. While Tier 2 (`S_C1_orth`) gets Gate AUROC scores of `0.717`–`0.761` (`0.722`–`0.769` whitened), it does not pass Gate 3 on any of the 3/3 pairs, as static hidden-state `H_space_procrustes` matches or beats it (`0.713`–`0.775`, $`\Delta \in [-0.014, +0.004] < +0.03`$, Holm-adjusted DeLong $`p \in [0.818, 1.000]`$). It also fails Gate 2 Iso-PPL residualization on 2/3 pairs (`0.432`, $`p = 0.511`$; `0.560`, $`p = 0.097`$), passing only on `Qwen2.5-3B ↔ SmolLM2-1.7B` at `0.812` ($`p = 8.69 \times 10^{-10}`$). These runs also expose a **mean-cone anisotropy confound** in which even a random shuffled rotation `R_shuf` scores `0.637`–`0.730` under an inverted `+1` sign. Our rotation-free double-centered diagnostic `Local-Gram-CKA` ($`S_{\mathrm{C3b}}`$) cancels out this global cone shift and stands as the **sole** geometric statistic to survive Iso-PPL residualized detection across all 3/3 pairs (`0.792`, $`p = 6.58 \times 10^{-9}`$; `0.790`, $`p = 9.27 \times 10^{-4}`$; `0.814`, $`p = 0.0020`$). Still, its pooled Gate AUROC (`0.566`–`0.620`) is held down by a consistent **regime sign-flip** between clean low-temperature AI (`0.273`–`0.373`, `H1` direction) versus paraphrased (`0.654`–`0.707`) and frontier chat AI (`0.747`–`0.779`, `H3` direction). Under zero-peeking native 1% FPR threshold transfer, all primary ORTHOGAUGE geometric signals (`S_C3a`, `S_C1`, `S_C3b`, `H_space`) achieve `0.0%` realized ESL FPR across all three pairs (well inside the $`\le 3.0\%`$ K5 cap). Sticking to our pre-registration, we halt full Stages 1–4 spine expansion and 7B scaling, reporting the verified falsification alongside these two mechanistic discoveries.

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

Detecting synthetic text without brittle supervised classifiers continues to be a key area to ensure reliable language modeling. Detectors often utilize statistical patterns in next-token conditional log-probabilities $`\{\log p(x_{t+1} \mid x_{\le t})\}_{t=1}^T`$ estimated by one or two language models observing text: conditional curvature (`Fast-DetectGPT`); cross-perplexity (`Binoculars`); surprisal diversity (`DivEye`, `Lastde++`); base-to-instruct model preference difference (`LAPD`, `IRM`); local entropy variation; and context perturbation difference (`CPD`). Although there have been significant improvements, all existing detectors operate as **zero-order functionals** of end-layer token probabilities. By late 2026, three new ways of breaking zero-shot detectors have identified a core identifiability constraint on zero-order statistics:

1. **The Iso-Perplexity ESL and Formal-Prose Trap.** Texts written by ESL authors have less diversity and lower pre-trained large language model perplexity (`arXiv:2304.02819v3`), thereby leading to a high false positive rate. Moreover, recent analysis of 135,389 paired academic papers (`arXiv:2608.26710v1`) shows that native editorial polishing further exacerbates these issues. Furthermore, Smirnov (`arXiv:2605.21653v2`) shows that typicality-oriented detectors incorrectly identify polished formal-native essays as being AI authored up to 99.5% of the time.
2. **Instruction-Prompted Chat Collapse.** Transition from unprompted text continuation to instruction-prompted chat causes severe deterioration of dual-model ratio-based (`Binoculars`) and perturbation-based detectors, as shown by Wang et al. (`arXiv:2610.33767v3`).
3. **Decoding-Time Entropy Shaping and Paraphrase Evasion.** Attack methodologies such as `EASE` (`arXiv:2610.09976v2`) manipulate decoding-time token surprisal and entropy statistics so that they conform to those observed in humans. This neutralizes detectors whose decisions rely solely on final-layer probabilities.

### Moving from Zero-Order Logits to First-Order Cross-Family Jacobian Geometry

Murphy & Brostow (`arXiv:2611.33304v1`) demonstrated that different transformer model families independently trained exhibit strong similarity in both static and **Jacobian-space (`J-space`)**, which is the first order derivative sensitivity structure obtained by back-propagating unembedding layer outputs through decoders. RMSNorm and LayerNorm maintain angle relationships up to scaled orthogonal transformations (`arXiv:2611.33304v1`, Appendix E). The orthogonally transformed Procrustes map $`R_{A \to B}`$ (alternatively, the per-model shrinkage-whitened map $`W_{A \to B}`$) that only uses common words, provides the optimal mapping between the causal sensitivity spaces of two different model families. This achieves $`92\%`$ of the cross-model steering performance of an unrestricted linear mapping and produces a bias-corrected CKA measure of basis-insensitive J-space agreement of $`0.91`$ compared to $`0.58`$ for static unembeddings (`arXiv:2611.33304v1`, Appendix T).

This motivates our central scientific question:

> *When two distinct model families $`(A, B)`$ process a text $`x`$ either written by a human/ESL author or by a third, previously unseen LLM family $`G \notin \{A, B\}`$ (clean, paraphrased, chat/instruction or entropy-shaped), do their **static-stripped, context-dependent nonlinear intermediate-layer Jacobian circuits** differ in their transformation under the single-word-based Procrustes mapping $`R_{A \to B}`$ (and basis-insensitive kernel $`K_S`$) despite matching end-layer perplexity and `Binoculars`, `Fast-DetectGPT`, `DivEye`, and `LAPD` measurements?*

### Disciplined Pre-Registration Pruning of Confounded J-Space Candidates

Before coding and GPU implementation we conducted a thorough examination of possible Jacobian indicators. Four of these were identified and **rejected** as they can be shown to equate to known confounders:

- **Primal-Dual J-Lens Projection ($`v_{x_{t+1}}^\top h_{\ell,t}`$):** From `arXiv:2611.33304v1`, Equation 2 and S2, $`v_{x_{t+1}}^\top h_{\ell,t} = u_{x_{t+1}}^\top J_\ell h_{\ell,t} \approx u_{x_{t+1}}^\top h_{L,t} = \sigma(h_{L,t}) z_{x_{t+1}}`$. This reduces directly to next token logits.
- **Unprojected Cross-Family Pullback Cosine:** As $`J_{\ell \to L}(x) = I + \Delta J_{\ell \to L}(x)`$, unprojected inter-model pullbacks are largely associated with the residual skip identity $`I`$ and fixed word vectors $`v_m`$. Therefore, they are confounded by both word frequency and tokenization fertility.
- **Softmax Log-Probability Gradient Norm ($`\|\nabla_{h_{\ell,t}} \log p(x_{t+1} \mid x_{\le t})\|_2`$):** This is proportional to both $`(1 - p(x_{t+1}))`$ and to J-lens norm (“loudness”). Dimofte et al. (`arXiv:2611.38349v1`) show that loudness correlates with token decodability at each transformer layer and position. Thus we back-propagate **unnormalized** effective output vectors $`u_{x_{t+1}}`$, and compare **unit-normalized** directions ($`\cos`$) while also imposing explicit control over J-lens norm.
- **Second-Order Steering Curvature:** Softmax Hessians simplify to output variance/entropy. RMSNorm spherical curvature simplifies to leading readout logit values.

### Contributions

1. **Zero-Shot Cross-Family Jacobian-Space Detection (`ORTHOGAUGE`):** We develop a novel zero-training detector that combines forward-only `Doc-KS-Lift` ($`S_{\mathrm{C3a}}`$) and static-removed `Procrustes-ΔJ` ($`S_{\mathrm{C1}}`$) with active non-confounding mechanisms including `Final-Layer Logit-Cov CKA` ($`K_{U, h_L}`$), static unembedding ($`J = I`$), static $`H`$-space Procrustes and shuffled-word nulls.
2. **Non-Collapse & Invariance Theory (Theorem 1):** We establish that tangent-fiber independence keeps Tier 2 separate from all zero-order probability detectors even when end-layer model states $`h_{L,t}`$ are equivalent. We precisely define Tier 1 applicability in situations of both fixed realized probability statistics and fixed $`h_{L,t}`$, and mathematically prove precise $`\mathrm{GL}(d)`$ and $`O(d)`$ invariance properties for the word-centered cosine kernel.
3. **Exact Single-Pass Predictor-Shifted Pullback & Full Static Stripping (Theorem 2 & P0-2):** We develop and deploy a bespoke HuggingFace `ALL_ATTENTION_FUNCTIONS` autograd function that uses left-shifted predictor time-slices $`\tilde{S}_m = \{t_1 - 1, \dots, t_k - 1\}`$ to simultaneously calculate all $`M`$ pullbacks for a given span in a single suffix backward propagation ($`\approx 1.26\,F_{\mathrm{full}}`$ at $`87\%`$ depth). We then perform rank-revealing SVD/QR complete static span space removal ($`\dim \le 2k`$) to ensure perfect absence of skip leakage when $`J = I`$.
4. **Pre-Registered Three-Way Falsification & Two Mechanistic Discoveries:** Pre-registration was performed for three hypotheses **H1** (Hyper-Platonic AI Convergence), **H2** (Zero-Order Confounder Mirage/Null) and **H3** (Plato’s Cave Naturalness/Synthetic Divergence). A strengthened Stage-0 Out-of-Sample Kill-Gate was used. Following confirmation of accurate $`J_\ell`$ extraction, real-GPU Theorem 2 VJP accuracy (`< 1e-6` in `float32`) and good cross-model J-space agreement (`CKA_J` `0.8158`–`0.8510`), we ran the locked Stage-0 gate for all three model pairings. There was a **unanimous 3/3 `HALT_H2_NULL` falsification** for global Procrustes-based J-space detection. We identified **mean-cone anisotropy** as the source of shuffled-word null leakage. Further, we discovered a reproducible **3/3 Iso-PPL signal and regime sign-flip** in rotation-free double-centered `Local-Gram-CKA` ($`S_{\mathrm{C3b}}`$) and achieved **`0.0%` ESL FPR** under native 1% calibration transfer.

---

## 2. Related Work

### 2.1 Zero-Shot Statistical and Probability-Sequence AI Text Detection

Initial zero-shot detectors evaluated text surface-level probability curvature using masked fill-in perturbations (`DetectGPT`, Mitchell et al., 2023) or analytically derived conditional probability curvature (`Fast-DetectGPT`, Bao et al., 2023), alongside log-rank and Log-Likelihood Log-Rank Ratio (`LRR`) baselines. Further work has made use of cross-model probability ratios and temporal probability information. `Binoculars` (Hans et al., 2024) divides instruction model perplexity by cross-model base-to-instruction perplexity. `Lastde++` (Xu et al., 2024) analyzes fine-grained time-series probability variation. `BiScope` (Guo et al., 2024) explores a model’s recollection of previous tokens. `ImBD` (Chen et al., 2024) compares model preferences for re-written text. `Glimpse` (Bao et al., 2024) extends white-box statistics to proprietary APIs. And `DivEye` (Basani & Chen, 2025) quantifies surprisal diversity.

Later in 2026, additional zero-shot detection approaches further analyze probability space. `LAPD / Alignment Imprint` (Wu et al., 2026) measures a model’s bias for instruction over base. `IRM` (Liu et al., 2026) measures the variation in latent reward, calculated as $`\log(p_{\mathrm{inst}}/p_{\mathrm{base}})`$. `Local Entropy Fluctuations` (Wang et al., 2026) reveals the breakdown of `Binoculars` on instruction-prompted chat and also monitors local entropy variation. And `CPD` (Tang et al., 2026) evaluates likelihood change due to context perturbation. As with previous methods, all these detectors are still zero-order functions of end-layer token probabilities. However, ORTHOGAUGE analyzes inter-model J-space sensitivity structures.

### 2.2 Mechanistic, Intrinsic-Dimension, and Internal-State Detection

Several studies examine internal model representations rather than relying solely on surface logits. `PHD` (Tulchinskii et al., 2023) approximates the intrinsic dimensionality of token embeddings using persistent homology. Recently, `Exons-Detect` (Zhu et al., 2026) intensifies hidden state level token differences. `Steer-to-Detect` analyzes models’ hidden space via steering (Liang & Li, 2026). Dugan et al. (2026) construct auditable detectors using sparse autoencoders (SAEs). Significantly, Smirnov (2026) shows that feature-based detectors frequently emphasize a singular surface-level "typicality axis" and erroneously classify formal human text as AI-authored in 99.5% of cases. In contrast to supervised analysis and static space geometry (which we control directly via Static $`H`$-Space Procrustes), ORTHOGAUGE is a genuine zero-shot method that specifically analyzes context-sensitive non-linear Jacobian flow, which is orthogonal to static word directions.

### 2.3 ESL Bias, Contamination, Two-Sided Robustness, and Evasion

Currently, there is high interest in evaluating detectors’ handling of confounders and fairness. Liang et al. (2023) observed bias against non-native English authors. Park et al. (2026) analyzed 135,389 paired academic manuscripts and showed that text style and native editorial polishing are confounding factors in AI detection. `RAID` (Dugan et al., 2024) established a unified multi-domain adversarial testing framework for 11 different generators. Furthermore, Dingfelder & Riess (2025, `arXiv:2511.09200v1`) uncovered widespread problems with chat prefixes and formatting within detection datasets. Alongside this they advocated robust text canonicalization. Within adversarial testing, `DIPPER` (Krishna et al., 2023) and entropy engineering during decoding (`EASE`, Zhou et al., 2026) avoid probability-based detectors. Shill & Nandi (2026) developed bi-directional robustness assessment where human text is simultaneously grammatically and LLM edited. And Janga & Zhan (2026) formalized conditional length calibration and short-text abstention. Our methodology incorporates canonicalization (`2511.09200v1`), native-edited ESL auditing, zero-peeking transfer and residualization relative to late-2026 scalar baseline metrics from Stage 0.

### 2.4 Platonic Representations and Jacobian-Space Geometry

Huh et al. (2024) proposed the Platonic Representation Hypothesis (PRH) for static space. Later in 2026, Murphy & Brostow (`arXiv:2611.33304v1`) expanded the PRH to **Jacobian-space**. Further, they demonstrated that causal output-sensitivity operators are typically very similar for many language and vision-language models, apart from an orthogonal rotation. They also proposed shrinkage-whitened inter-model Procrustes transfer and defined a hidden state weighted kernel, $`K_S`$. Concurrent J-space research has formalized working memory geometry (Ostrow et al., 2026); demonstrated that J-lens norm ("loudness") predicts decodability (Dimofte et al., 2026) - thereby justifying our unit-sphere normalization; facilitated J-space steered latent agent communication (`J-Comm`, Wang et al., 2026); and applied J-space analysis to detect multimodal object hallucinations (Bucciarelli et al., 2026). To our knowledge, ORTHOGAUGE is the first framework to integrate inter-model J-space Procrustes analysis with zero-shot AI text detection.

---

## 3. Theoretical Framework & Method

Below are the mathematical constructions that include the four P0 and five P1 adversarial audit fixes locked in [`PREREGISTRATION.md`](../PREREGISTRATION.md) prior to GPU execution.

### 3.1 Effective Readout Folding and Offline Context-Averaged J-Lens

Consider an observer causal transformer $`M`$ with hidden width $`d_M`$, $`L`$ decoder layers, layer-$`\ell`$ intermediate residual stream $`h_{\ell,p} \in \mathbb{R}^{d_M}`$, final pre-normalization hidden state $`h_{L,p'} \in \mathbb{R}^{d_M}`$, and unembedding matrix $`W_U \in \mathbb{R}^{V \times d_M}`$ whose rows are $`w_t^\top`$.

As in `arXiv:2611.33304v1` (App. R, Eqs. S1–S2), let final normalization act as

$$\mathrm{norm}(h_L) = \frac{g \odot P h_L}{\sigma(h_L)} + b,$$

where $`P = I`$ if the model uses RMSNorm (`Qwen2.5`, `OLMo-2`, `Mistral`, `SmolLM2`), and $`P = I - \frac{1}{d_M}\mathbf{1}\mathbf{1}^\top`$ if LayerNorm is used (`Falcon-7B`). The scale vector is $`g \in \mathbb{R}^{d_M}`$ and the bias is $`b \in \mathbb{R}^{d_M}`$. Folding the linear part of normalization into unembedding row $`w_t`$ yields the **effective readout vector**

$$u_t^{(M)} = P\!\left(g \odot w_t\right) \in \mathbb{R}^{d_M}, \qquad z_t = \frac{\big(u_t^{(M)}\big)^\top h_L}{\sigma(h_L)} + w_t^\top b.$$

The offline context-averaged Jacobian operator at depth $`\ell`$ (`arXiv:2611.33304v1`, Eqs. 1–2) is

$$J_\ell^{(M)} = \mathbb{E}_{x, p}\!\left[\sum_{p' \ge p} \frac{\partial h_{L, p'}}{\partial h_{\ell, p}}\right] \in \mathbb{R}^{d_M \times d_M}, \qquad v_t^{(M)} = \big(J_\ell^{(M)}\big)^\top u_t^{(M)}.$$

**Computational Scope and Batched Extraction (P0-4).** Exact $`J_\ell^{(M)}`$ is computed by averaging row-wise vector-Jacobian products over `128` WikiText-103 128-token passages (or `64` passages for auxiliary/smaller sweep checkpoints when appropriate), using `torch.autograd.grad(..., is_grads_batched=True)`. This runs in cotangent chunks of `64` and passage microbatches of `16`. Computations accumulate in `float64` precision before casting to `float32`. However, the computational cost of exact 7B extraction at shallow $`20\%`$ depth exceeds atomic burst limits, running at $`\approx 733`$–$`1{,}466`$ PFLOPs per model. Hence, primary depth evaluation is aligned strictly on $`\ell \in \{53\%, 87\%\}`$ (with $`87\%`$ as the primary Stage-0 depth).

### 3.2 Orthogonal and Shrinkage-Whitened Procrustes Maps (P1-1)

Let $`\mathcal{F}`$ be an isolated anchor vocabulary of shared, lowercase ASCII alphabetic, single-token words ($`\ge 3`$ characters) whose tokenizer prefix markers (`Ġ`/`▁`) are normalized to a canonical leading space. These words are strictly stem-disjoint from a held-out validation word set $`\mathcal{V}_{\mathrm{val}}`$ (`1,000` words) and a probe bank $`\mathcal{P}`$ (`512` words). Zero AI or human evaluation documents are ever used to fit any rotation.

Build $`\mathcal{F}`$-centered J-lens anchor matrices $`\tilde{X}_A \in \mathbb{R}^{|\mathcal{F}| \times d_A}`$ and $`\tilde{Y}_B \in \mathbb{R}^{|\mathcal{F}| \times d_B}`$ whose rows are $`v_w^{(A)\top} - \bar{v}_A^\top`$ and $`v_w^{(B)\top} - \bar{v}_B^\top`$, respectively.

1. **Plain Orthogonal Procrustes Default ($`\eta = 1.0`$, P1-1):** Computing the thin SVD $`U \Sigma V^\top = \tilde{Y}_B^\top \tilde{X}_A`$ produces $`R_{A \to B} = U V^\top \in \mathbb{R}^{d_B \times d_A}`$ and $`R_{B \to A} = R_{A \to B}^\top`$. Plain orthogonal Procrustes has zero hyperparameters and avoids inverting poorly conditioned anchor covariances when $`|\mathcal{F}| / d_B`$ is moderate (such as $`6000/4096 = 1.46`$), preventing amplification of low-variance directions occupied by static-stripped contextual residuals.
2. **Shrinkage-Whitened Procrustes Ablation ($`\eta \ge 0.1`$ floor, P1-1):** Given sample covariances $`S_A = \frac{1}{|\mathcal{F}|}\tilde{X}_A^\top \tilde{X}_A`$, $`S_B = \frac{1}{|\mathcal{F}|}\tilde{Y}_B^\top \tilde{Y}_B`$, and shrunk covariances $`C_A = (1 - \eta) S_A + \eta \frac{\mathrm{tr}(S_A)}{d_A} I`$, $`C_B = (1 - \eta) S_B + \eta \frac{\mathrm{tr}(S_B)}{d_B} I`$ (under the stability floor $`\eta \ge 0.1`$), we compute $`U_w \Sigma_w V_w^\top = (\tilde{Y}_B C_B^{-1/2})^\top (\tilde{X}_A C_A^{-1/2})`$ and define $`R_w = U_w V_w^\top`$:

$$W_{A \to B} = C_B^{1/2} R_w C_A^{-1/2}, \qquad W_{B \to A} = C_A^{1/2} R_w^\top C_B^{-1/2}.$$

The hyperparameter $`\eta \in [0.1, 1.0)`$ is chosen exclusively on stem-disjoint held-out word cosine $`\mathcal{V}_{\mathrm{val}}`$, never on detection labels.
3. **Shuffled-Word Null Rotation ($`R_{A \to B}^{\mathrm{shuf}}`$):** Obtained identically after randomly permuting the rows of $`\tilde{Y}_B`$ before SVD. This keeps the exact matrix spectrum and dimensionality while destroying cross-family lexical alignment.

### 3.3 Minimal Synchronized Spans and Full Static Span Subspace Stripping (P0-2)

Disjoint tokenizers $`\mathcal{T}_A, \mathcal{T}_B`$ break down the same UTF-8 document $`x`$ into tokens differently. Fast-tokenizer UTF-8 character offsets are extracted (normalizing SentencePiece/BPE leading-space gaps so substrings reconstruct $`x[c_{m-1}:c_m]`$ identically) and valid token boundaries are intersected to form minimal synchronized spans $`S_1, \dots, S_M`$. The span $`S_m = x[c_{m-1}:c_m]`$ contains predicted token indices $`(t_1^A, \dots, t_{k_A}^A)`$ and $`(t_1^B, \dots, t_{k_B}^B)`$ in models $`A`$ and $`B`$, respectively. Boundary predictor positions are $`p_m^A = t_1^A - 1`$ and $`p_m^B = t_1^B - 1`$, where both models condition on the identical character prefix $`x_{< c_{m-1}}`$.

Define the unnormalized span readout functional $`\Phi_{S_m}^A = \sum_{j=1}^{k_A} (u_{a_j}^A)^\top h_{L, t_j^A - 1}^A`$ and its **span-boundary Jacobian pullback**:

$$g_{A,m}^{\mathrm{span}}(x) = \nabla_{h_{\ell, p_m^A}^A} \Phi_{S_m}^A = \sum_{j=1}^{k_A} \left(\frac{\partial h_{L, t_j^A - 1}^A}{\partial h_{\ell, p_m^A}^A}\right)^\top u_{a_j}^A \in \mathbb{R}^{d_A}.$$

**Why 2D Static Stripping Fails on Multi-Token Spans (P0-2).** In $`g_{A,m}^{\mathrm{span}}(x)`$, **only the $`j=1`$ term ($`t_1^A - 1 = p_m^A`$) contains the residual skip identity $`I`$**. All $`j \ge 2`$ ($`t_j^A - 1 > p_m^A`$) terms are strictly cross-position attention and contain zero identity matrix $`I`$. If a network is a pure skip network ($`J_{\ell \to L} = I`$), then $`g_{A,m}^{\mathrm{span}} = u_{a_1}^A`$ rather than the summed vector $`\bar{u}_m^A = \sum_{j=1}^{k_A} u_{a_j}^A`$. Projecting orthogonal only to the 2D subspace $`\mathrm{span}(\bar{u}_m^A, \bar{v}_m^A)`$ leaks **$`71.1\%`$** of $`\|u_{a_1}^A\|_2`$ at $`k_A = 2`$ and **$`82.1\%`$** at $`k_A = 3`$ (seeded `float64` verification at $`d = 4096`$, matching the isotropic expectation $`\sqrt{1 - 1/k} = 70.7\%`$ and $`81.6\%`$). Tokenizer-fertility confounds are thus introduced whenever $`k_A \neq k_B`$.

**Exact Rank-Revealing Full Static Subspace Stripping (P0-2 Fix).** Construct the full static span matrix $`B_m^A = [u_{a_1}^A, \dots, u_{a_{k_A}}^A, v_{a_1}^A, \dots, v_{a_{k_A}}^A] \in \mathbb{R}^{d_A \times 2k_A}`$. We compute its rank-revealing thin SVD (equivalent to pivoted QR on full-rank subsets), which stays numerically exact when $`J = I`$ makes $`u_{a_j} = v_{a_j}`$ or when subwords repeat. Singular vectors with $`\sigma_i > 10^{-10}\,\sigma_1`$ are retained to obtain orthonormal columns $`Q_m^A \in \mathbb{R}^{d_A \times r_m}`$ ($`r_m \le 2k_A \ll d_A`$). The projection is then performed in `float64`:

$$g_{A,m}^\perp(x) = g_{A,m}^{\mathrm{span}}(x) - Q_m^A (Q_m^A)^\top g_{A,m}^{\mathrm{span}}(x).$$

**Proposition (Exact Zero Pure-Skip Leakage).** *For every span length $`k_A \ge 1`$, every pure skip network ($`J_{\ell \to L} = I`$), and any repeated or distinct span tokens, $`g_{A,m}^{\mathrm{span}} = u_{a_1}^A \in \mathrm{col}(B_m^A) = \mathrm{col}(Q_m^A)`$. Thus, $`\|g_{A,m}^\perp\|_2 = 0`$ identically.*

### 3.4 The Two-Tier Zero-Shot Detector and Mandatory Controls

#### Tier 1 (`ORTHOGAUGE-Fast`): `Doc-KS-Lift` ($`S_{\mathrm{C3a}}`$, Forward-Only, Zero Tokenizer Alignment)

With a fixed, document-independent probe bank $`\mathcal{P}`$ of $`N = 512`$ shared single-token words, precomputed static unembeddings $`U_A \in \mathbb{R}^{N \times d_A}`$ and $`U_B \in \mathbb{R}^{N \times d_B}`$, and offline J-lens probes $`V_A = U_A J_\ell^{(A)}`$ and $`V_B = U_B J_\ell^{(B)}`$, each observer runs one forward pass to yield layer-$`\ell`$ hidden states $`H_\ell^A(x) \in \mathbb{R}^{T_A \times d_A}`$ and final pre-norm states $`H_L^A(x) \in \mathbb{R}^{T_A \times d_A}`$ (and similarly for $`B`$).

To prevent rank-1 topic collapse while avoiding an $`O(d^3)`$ matrix square root per document, we word-center $`\bar{V}_A = V_A - \mathbf{1}\bar{v}_A^\top`$ and position-center $`H_c^A = H_\ell^A - \mathbf{1}\bar{h}_\ell^{A\top}`$. We then project out the top-1 right singular vector $`e_1`$ of $`H_c^A`$ to obtain $`H_{\perp 1}^A = H_c^A - (H_c^A e_1) e_1^\top`$. Next, we form the shrunk hidden covariance $`\tilde{\Sigma}_h^A(x) = (1 - \beta)\Sigma_{\perp 1}^A + \beta \frac{\mathrm{tr}(\Sigma_{\perp 1}^A)}{d_A} I`$, where $`\Sigma_{\perp 1}^A = \frac{1}{T_A - 1}(H_{\perp 1}^A)^\top H_{\perp 1}^A`$ and $`\beta = 0.05`$. Setting $`Z_A = \bar{V}_A (H_{\perp 1}^A)^\top \in \mathbb{R}^{N \times T_A}`$, we compute the exact Gram matrix in $`O(N T_A d_A + N^2 T_A)`$ time (or $`O(N^2 d_A)`$ for the isotropic shrinkage term):

$$G_S^A(x) = \bar{V}_A \tilde{\Sigma}_h^A(x) \bar{V}_A^\top = \frac{1 - \beta}{T_A - 1} Z_A Z_A^\top + \beta \frac{\mathrm{tr}(\Sigma_{\perp 1}^A)}{d_A} \bar{V}_A \bar{V}_A^\top, \qquad K_S^A(x)[s, t] = \frac{G_S^A(x)_{st}}{\sqrt{G_S^A(x)_{ss}\, G_S^A(x)_{tt}}}.$$

Based on exact unbiased HSIC-based debiased CKA (`dCKA`, Song et al., 2012; `arXiv:2611.33304v1`, Eq. 4), we compute:

1. **Primary `Doc-KS-Lift`:** $`S_{\mathrm{C3a}}(x) = \mathrm{dCKA}\!\big(K_S^A(x), K_S^B(x)\big) - \mathrm{dCKA}\!\big(K_{U, h_\ell}^A(x), K_{U, h_\ell}^B(x)\big)`$. Here, $`K_{U, h_\ell}`$ replaces $`V`$ with static $`U`$ ($`J = I`$) on the identical hidden states $`H_\ell`$.
2. **Mandatory `Final-Layer Logit-Cov CKA` Control (P0-3):** Offline $`v_w^\top h_{\ell,t}(x) = u_w^\top (J_\ell h_{\ell,t}(x)) \approx u_w^\top h_{L,t}(x)`$ linearly approximates final-layer logits. We always log $`K_{U, h_L}^A(x)`$ formed from $`U_A \tilde{\Sigma}_{h_L}^A(x) U_A^\top`$ together with $`\mathrm{dCKA}(K_{U, h_L}^A(x), K_{U, h_L}^B(x))`$, along with the stricter ablated lift $`S_{\mathrm{C3a}}^{(h_L)}(x) = \mathrm{dCKA}(K_S^A, K_S^B) - \mathrm{dCKA}(K_{U, h_L}^A, K_{U, h_L}^B)`$.
3. **Word-Label-Shuffled Probe Null (P1-5):** Permuting probe indices $`\pi`$ in $`B`$ produces $`K_S^{B, \pi}(x) = K_S^B(x)[\pi, \pi]`$. The null score is then $`\mathrm{dCKA}(K_S^A(x), K_S^{B, \pi}(x))`$.

#### Tier 2 (`ORTHOGAUGE-Full`): Symmetrized `Procrustes-ΔJ` ($`S_{\mathrm{C1}}`$, Single Suffix Backward Pass)

Generally, directional cosine $`\cos(W_{A \to B} g_A^\perp, g_B^\perp)`$ is asymmetric for rectangular observer widths $`d_A \neq d_B`$ (such as `Qwen2.5-7B` $`d_A = 3584`$ vs. `OLMo-2-1124-7B` $`d_B = 4096`$). Following P1-1, we symmetrize across both map directions and compare unit-normalized static-stripped pullbacks (eliminating J-lens loudness confounds, `arXiv:2611.38349v1`):

$$S_{\mathrm{C1}}(x) = \frac{1}{2M} \sum_{m=1}^M \left[ \cos\!\Big(W_{A \to B}\, g_{A,m}^\perp(x),\; g_{B,m}^\perp(x)\Big) + \cos\!\Big(g_{A,m}^\perp(x),\; W_{B \to A}\, g_{B,m}^\perp(x)\Big) \right],$$

using plain orthogonal Procrustes ($`W_{A \to B} = R_{A \to B}`$, $`\eta = 1.0`$) as our zero-hyperparameter default, while ablating shrinkage-whitened maps ($`\eta \ge 0.1`$) and strict single-token spans ($`k_A = k_B = 1`$). Combined zero-shot `ORTHOGAUGE-Full` standardizes $`S_{\mathrm{C1}}`$ and $`S_{\mathrm{C3a}}`$ strictly using mean and standard deviation $`(\mu_{\mathrm{hum}}, \sigma_{\mathrm{hum}})`$ estimated on unlabeled human dev texts. In addition, H1/H3 sign orientations are frozen independently on the dev fold.

#### Mechanistic Companion Diagnostics

- **Rotation-Free `Local-Gram-CKA` ($`S_{\mathrm{C3b}}`$):** Within-document $`M \times M`$ cosine kernel $`K_{\mathrm{doc}}^A(x)[m, n] = \cos(\bar{g}_{A,m}^\perp, \bar{g}_{A,n}^\perp)`$ is scored by $`\mathrm{dCKA}(K_{\mathrm{doc}}^A(x), K_{\mathrm{doc}}^B(x))`$. Comparing $`S_{\mathrm{C3b}}`$ against $`S_{\mathrm{C1}}`$ distinguishes local document-specific rotational agreement ($`\exists R(x)`$) from global Platonic agreement ($`R(x) = R_{A \to B}`$).
- **Single-Model `NL-J-Decomp` ($`S_{\mathrm{C2}}`$, P1-1):** Strips the diagonal skip identity $`\Delta g_{\ell,t}(x) = (J_{\ell \to L}^{\mathrm{diag}}(x; t) - I)^\top u_{x_{t+1}}`$, $`\Delta v_{x_{t+1}} = (J_\ell^{\mathrm{ref}} - I)^\top u_{x_{t+1}}`$. It then subtracts explicit operator typicality $`\rho_{\mathrm{op}}(x, t) = \cos\!\big((J_{\ell \to L}^{\mathrm{diag}}(x; t) - I)^\top u_{\mathrm{null}},\; (J_\ell^{\mathrm{ref}} - I)^\top u_{\mathrm{null}}\big)`$ measured on a fixed Rademacher probe $`u_{\mathrm{null}} = \sum_{w \in \mathcal{P}} \epsilon_w \hat{u}_w`$:

$$S_{\mathrm{C2}}(x) = \frac{1}{T - 1}\sum_{t=1}^{T-1}\Big[\cos\!\big(\Delta g_{\ell,t}(x),\; \Delta v_{x_{t+1}}\big) - \rho_{\mathrm{op}}(x, t)\Big].$$

### 3.5 Theorem 1: Tangent Fiber Independence and Kernel Invariance (P0-3)

**Theorem 1 (Zero-Order vs. First-Order Fiber Separation & Exact Kernel Invariance).**  
*Let $`(A, B)`$ be causal transformer observers with widths $`d_A, d_B \ge 4`$ and suppose that the zero-order detector $`D_{\mathrm{scalar}}(x)`$ is a deterministic functional of the sequence of final pre-normalization hidden states $`\{h_{L,t}^A(x), h_{L,t}^B(x)\}_{t=1}^T`$. These hidden states fully determine all token logit scores $`z_t`$ and conditional token prediction probabilities $`p(\cdot \mid x_{\le t})`$. This includes the detectors: `Perplexity`, `Log-Rank`, `LRR`, `Fast-DetectGPT`, `Binoculars`, `Lastde++`, `DivEye`, `LAPD`, `IRM`, `Local Entropy Fluctuations`, and `CPD`.*

1. **(Tier 2 Fiber Freedom under Identical Full Final States):** *Let two documents $`x^{(1)}`$ and $`x^{(2)}`$ yield identical final pre-norm states $`h_{L,t}^A(x^{(1)}) = h_{L,t}^A(x^{(2)})`$ and $`h_{L,t}^B(x^{(1)}) = h_{L,t}^B(x^{(2)})`$ at every position $`t`$. Every zero-order detector is then necessarily at $`\mathrm{AUROC} = 0.500`$. Only $`d`$ scalar equations are induced on the nonlinear suffix map $`F_{\ell \to L}`$ by the value constraint $`F_{\ell \to L}(h_{\ell,t}; x_{<t}) = h_{L,t}`$, so the local Jacobian $`J_{\ell \to L}(x; t) \in \mathbb{R}^{d \times d}`$ takes an unrestricted form within the $`d(d-1)`$-dimensional tangent fiber. Furthermore, the static-stripped direction $`g_m^\perp(x) \in (\mathcal{S}_m)^\perp \subset \mathbb{R}^{d - r_m}`$ (where $`r_m \le 2k`$) is also unrestricted. Specifically, there exist valid attention/SwiGLU suffix states that generate identical final states $`h_{L,t}`$ for both documents $`x^{(1)}`$ and $`x^{(2)}`$, and such that $`S_{\mathrm{C1}}(x^{(2)}) = +1`$ while $`S_{\mathrm{C1}}(x^{(1)}) = 0`$.*
2. **(Tier 1 Scope under Fixed Realized Probabilities vs. Fixed Full Final States):** *If only realized next-token probabilities $`\{p(x_{t+1} \mid x_{\le t})\}_{t=1}^T`$ (for example iso-perplexity ESL vs. AI pairs) are matched, then the off-target $`512 \times 512`$ probe covariance $`V_{\mathcal{P}} \tilde{\Sigma}_{h_\ell}(x) V_{\mathcal{P}}^\top`$ is unrestricted. But given that the full final state $`h_{L,t}`$ is also identically matched, the difference between the intermediate-layer covariance $`V_{\mathcal{P}} \Sigma_{h_\ell} V_{\mathcal{P}}^\top`$ and final-layer logit covariance $`U_{\mathcal{P}} \Sigma_{h_L} U_{\mathcal{P}}^\top`$ stems only from the nonlinear suffix approximation residual $`h_{L,t} - J_\ell h_{\ell,t}`$. Thus, testing Tier 1 against the mandatory `Final-Layer Logit-Cov CKA` control ($`K_{U, h_L}`$) is necessary to distinguish genuine intermediate-layer nonlinear J-space geometry from zero-order off-target logit covariance.*
3. **(Exact $`\mathrm{GL}(d)`$ vs. $`O(d)`$ Kernel Invariance):** *For any invertible change of hidden basis $`h \mapsto M h`$ ($`M \in \mathrm{GL}(d)`$), and its contravariant dual readout $`v \mapsto M^{-\top} v`$, the word-centered cosine kernel $`K_S`$ is **strictly $`\mathrm{GL}(d)`$-invariant** when $`\beta = 0`$ and no top-1 Euclidean PC deflation is performed ($`\bar{V} M^{-1} (M \Sigma_h M^\top) M^{-\top} \bar{V}^\top = \bar{V} \Sigma_h \bar{V}^\top`$). Imposing isotropic shrinkage ($`\beta > 0`$; default value $`\beta = 0.05`$) and/or top-1 Euclidean PC deflation replaces $`M^{-1} I M^{-\top} = (M^\top M)^{-1}`$, therefore reducing exact invariance from $`\mathrm{GL}(d)`$ to the **orthogonal group $`O(d)`$** (since $`Q^\top Q = I`$ for all $`Q \in O(d)`$).*

*Proof Sketch.* Part 1: Since final-layer logits $`z_t = W_U \mathrm{norm}(h_{L,t})`$ are uniquely determined by $`h_{L,t}`$, so too are all functionals thereof. Further, the nonlinear suffix map $`F_{\ell \to L}(h_{\ell,t}; x_{<t})`$ is influenced by prefix key/value pairs through attention weights $`\alpha_{t,s}(x)`$ and SwiGLU derivatives $`\mathrm{SiLU}'(W_1 h)`$, and thus has $`d^2 - d = d(d-1)`$ Jacobian degrees of freedom compatible with any fixed output value $`h_{L,t}`$. Choosing prefix-conditioned nonlinear routing aligned under $`R_{A \to B}`$ in the static-stripped space $`(\mathcal{S}_m)^\perp`$ for document $`x^{(2)}`$ and orthogonally inside $`(\mathcal{S}_m)^\perp`$ for document $`x^{(1)}`$ ensures that $`S_{\mathrm{C1}}(x^{(2)}) = +1`$ and $`S_{\mathrm{C1}}(x^{(1)}) = 0`$ (achievable provided that $`d - r_m \ge 2`$, i.e., $`d \ge 4`$ for $`k=1`$). Part 2: This is an immediate consequence of $`v_w^\top h_{\ell,t} = u_w^\top h_{L,t} - u_w^\top (h_{L,t} - J_\ell h_{\ell,t})`$. Part 3: Simple algebraic substitution of $`H \mapsto H M^\top`$ and $`V \mapsto V M^{-1}`$ in $`G_S`$ reveals that Euclidean inner products and top-1 right singular vectors commute with all $`Q \in O(d)`$, but not with non-orthogonal $`M \in \mathrm{GL}(d)`$. $`\square`$

### 3.6 Theorem 2: Exact Single-Pass Predictor-Shifted Span-Block-Detached Causal KV Pullback (P0-1 & P1-2)

While naively looping over spans to evaluate $`g_{A,m}^{\mathrm{span}}(x)`$ for all $`M`$ spans involves performing $`M`$ (typically $`M \approx 150`$–$`400`$) suffix backward passes per document, differentiating the unmasked sum $`\Phi(x) = \sum_{m=1}^M \Phi_{S_m}`$ permits backward gradient leakage from subsequent spans $`S_{m'}`$ ($`m' > m`$) to prior boundary positions $`p_m`$ by using cached key and value information. Theorem 2 solves this **exactly in one suffix backward pass**.

**Theorem 2 (Exact Single-Pass Left-Shifted Predictor-Position Pullback).**  
*First detach the layer-$`\ell`$ hidden state (`h_l = h_l.detach().requires_grad_(True)`). With disjoint predicted token index spans $`S_m = (t_1, \dots, t_{k_m})`$ ($`t_j \in \{1, \dots, T - 1\}`$), construct the **left-shifted predictor-position partition** (P0-1):*

$$\tilde{S}_m = \{t_1 - 1, \dots, t_{k_m} - 1\} = \{p_m, \dots, p_m + k_m - 1\}, \qquad m = 1, \dots, M,$$

*and assign any uncovered prefix positions along with the unused trailing position $`T - 1`$ to unique isolated singleton blocks. Set $`M_{\mathrm{same}}[t, s] = \mathbb{I}[\mathrm{block}(t) = \mathrm{block}(s)]`$. For each suffix attention layer $`k \in \{\ell + 1, \dots, L\}`$, replace causal attention at query position $`t`$ with the span-block-detached operator:*

$$s_{t, s} = \begin{cases} q_t^\top \mathrm{sg}(k_s) / \sqrt{d_k}, & s \le t \text{ and } M_{\mathrm{same}}[t, s] = 0, \\ q_t^\top k_s / \sqrt{d_k}, & s \le t \text{ and } M_{\mathrm{same}}[t, s] = 1, \end{cases} \qquad o_t = \sum_{s \le t,\, M_{\mathrm{same}}[t, s]=0} \alpha_{t, s}\, \mathrm{sg}(v_s) + \sum_{s \le t,\, M_{\mathrm{same}}[t, s]=1} \alpha_{t, s}\, v_s.$$

*Finally, differentiating the single scalar objective $`\Phi(x) = \sum_{m=1}^M \sum_{j=1}^{k_m} u_{a_{m,j}}^\top h_{L, t_{m,j} - 1}`$ with respect to $`h_\ell`$ results in:*

1. **Bitwise-Identical Forward Pass:** *All suffix layer activations $`h_{k,t}`$ ($`k \in \{\ell + 1, \dots, L\}`$) are bitwise equal to standard causal attention outputs as the $`\mathrm{sg}(\cdot)`$ operation is the identity in the forward pass.*
2. **Exact Within-Span Chain Rule, Zero Cross-Span Leakage:** *For each $`m \in \{1, \dots, M\}`$, $`\left(\nabla_{h_\ell} \Phi(x)\right)_{p_m} = \nabla_{h_{\ell, p_m}} \Phi_{S_m} = g_m^{\mathrm{span}}(x)`$ identically.*
3. **Full Prefix Attention-Routing Jacobian Preserved:** *Since $`q_t`$ is never detached, the derivative $`\partial o_t / \partial q_t`$ maintains $`100\%`$ of the contextual attention-routing derivatives concerning the complete past prefix $`x_{< c_{m-1}}`$.*
4. **Complexity:** *All $`M`$ exact span pullbacks can be obtained in one suffix backward pass. In total this has a compute cost of $`1 + 2(1 - \ell / L) \approx 1.26\,F_{\mathrm{full}}`$ at $`\ell = 87\%`$ depth (and $`1.94\,F_{\mathrm{full}}`$ at $`\ell = 53\%`$).*

*Proof.* Each term in $`\Phi_{S_m}`$ makes reference only to final states $`h_{L, q}`$ at predictor positions $`q \in \tilde{S}_m`$. Given that causal attention forms a directed acyclic graph ($`s \le t`$), and that $`\tilde{S}_m`$ is contiguous, any causal dependency path from $`h_{\ell, p_m}`$ (where $`p_m = \min \tilde{S}_m`$) to $`h_{L, q}`$ ($`q \in \tilde{S}_m`$) necessarily goes via intermediate positions $`r`$ satisfying $`p_m \le r \le q \le \max \tilde{S}_m`$, and thus $`r \in \tilde{S}_m`$. For all edges $`(s, t)`$ on such a dependency path, $`M_{\mathrm{same}}[t, s] = 1`$ so $`\mathrm{sg}`$ is inactive and the within-span chain rule is exact. Conversely, any path from $`h_{\ell, p_m}`$ ($`p_m \in \tilde{S}_m`$) to another span's objective term $`\Phi_{S_{m'}}`$ ($`m' \neq m`$) must either move backward in time (which is prohibited by causality if $`m' < m`$), or cross from $`\tilde{S}_m`$ to $`\tilde{S}_{m'}`$ (where $`m' > m`$) via an attention edge $`(s, t)`$ for which $`s < \min \tilde{S}_{m'}`$ and $`t \in \tilde{S}_{m'}`$, in which case $`M_{\mathrm{same}}[t, s] = 0`$. On all such edges, the $`\mathrm{sg}(k_s)`$ and $`\mathrm{sg}(v_s)`$ operations zero both key and value backward gradients identically, thereby blocking $`100\%`$ of cross-span leakage. Crucially, the derivative $`\partial o_t / \partial q_t`$ is completely intact. $`\square`$

**Why the P0-1 Left-Shift Is Mandatory.** Applying the unshifted token partition $`S_m = \{t_1, \dots, t_k\}`$ causes $`p_m = t_1 - 1 \in S_{m-1}`$, and also forces $`t_2 - 1 = t_1 \in S_m`$. When detachment is applied across $`S_m`$, all within-span terms for $`j \ge 2`$ lose dependency on $`p_m`$. Furthermore, $`u_{a_1}^\top h_{L, t_1 - 1}`$ leaks into $`S_{m-1}`$. Using `float64` finite-difference verification on 4-layer causal Transformers ($`k \in \{1, 2, 3\}`$), unshifted spans exhibit relative $`L_2`$ errors of **$`4.2\%`$–$`63.8\%`$** for multi-token spans ($`4.2\%`$–$`12.2\%`$ on Pre-Norm GQA and $`18.4\%`$–$`63.8\%`$ on Post-Norm + QK-Norm). By contrast, using the left-shifted partition $`\tilde{S}_m`$ reduces the relative error to `< 1e-8` for both Pre-Norm GQA and Post-Norm + QK-Norm architectures.

**Memory-Efficient Custom Autograd Backend (P1-2).** As fused FlashAttention/SDPA is incapable of applying per-pair $`\mathrm{sg}(k_s, v_s)`$, we register `orthogauge_span_detached` in HuggingFace `ALL_ATTENTION_FUNCTIONS`. This runs cleanly after `OLMo-2`'s `q_norm`/`k_norm`/RoPE operations and handles GQA `repeat_kv`. Prefix layers ($`\le \ell`$) use native `scaled_dot_product_attention`. Suffix layers ($`> \ell`$) call a custom `torch.autograd.Function` which stores only $`(q, k, v, A, M_{\mathrm{same}})`$ and performs backward computation via:

$$dA = dO\, v^\top, \quad dV = (A \odot M_{\mathrm{same}})^\top dO, \quad dS = A \odot \big(dA - \textstyle\sum_{s'} A dA\big), \quad dQ = dS\, k \cdot \gamma, \quad dK = (dS \odot M_{\mathrm{same}})^\top q \cdot \gamma,$$

with softmax accumulation in `float32`/`float64` precision and a sequence cap of `max_length = 512` (`1024` ablation).

---

## 4. Experimental Protocol

### 4.1 Verified Open-Data Evaluation Spine and Group-Disjoint Stage-0 Pilot

All benchmark texts are canonically normalized deterministically under K4 (`arXiv:2511.09200v1`) via NFKC Unicode, curly-quote and dash ASCII normalization, and by removing chat preambles (such as `"Sure! Here's..."`), markdown headers and emphasis and by collapsing whitespace. Table 1 shows a summary of the verified Burst A open-data spine (`results/manifests/stage0_burst_a_summary.json`, SHA-256 hash `b3526a10...`, elapsed `1384.61s`).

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
| — Pilot `dev` Fold (Sign & Norm Only) | Strictly `group_id`-disjoint | **199** | Fit $`\mu_{\mathrm{hum}}, \sigma_{\mathrm{hum}}`$ and freeze independent H1/H3 signs |
| — Pilot `gate` Fold (Frozen Evaluation) | Strictly `group_id`-disjoint | **401** | Out-of-sample Kill-Gate evaluation (`0%` `group_id` overlap with `dev`) |
| **Offline J-Lens Context Corpus** | `Salesforce/wikitext` (`wikitext-103-raw-v1`) | **256** | 128-token passages; `0%` overlap with evaluation spine |

*Note:* `199 dev / 401 gate` is achieved via fully-deterministic, mutually-exclusive `group_id` divisions (`assign_group_disjoint_splits`, seed value `20261204`), which keep paired `RAID` `source_id` rows and `DetectRL-X` human/LLM row pairs intact within each division (P1-4).

### 4.2 Observer Families and Verified Shared Single-Token Vocabularies

All observer models are ungated open-weight checkpoints pinned by the precise HuggingFace version commit SHA (`src/orthogauge/models.py`). Table 2 shows the validated shared single-token vocabulary overlaps (intersection counts of `>= 3`-char lowercase ASCII alphabetic leading-space words) directly drawn from the anchored `tokenizer.json` files (`stage0_burst_a_summary.json`).

| Observer Pair / Triangle | Shared Single-Token Words | Role in Experimental Matrix |
|---|---:|---|
| `Qwen2.5-7B` $`\cap`$ `OLMo-2-1124-7B` | **24,047** | Primary strictly-disjoint 7B pair for `RAID` (`0%` overlap with all 11 RAID generators) |
| `Qwen2.5-7B` $`\cap`$ `Mistral-7B-v0.3` | **9,340** | Cross-pair variance & triangle symmetry check |
| `OLMo-2-1124-7B` $`\cap`$ `Mistral-7B-v0.3` | **9,339** | Primary strictly-disjoint 7B pair for `DetectRL-X` & `DeepSeek-R1-Distill` |
| All-3 Primary 7B Intersection | **9,339** | Supports `6,000` anchors + `1,000` stem-disjoint val + `512` probes |
| `SmolLM2-1.7B` $`\cap`$ `Qwen2.5-3B` | **16,806** | Small-scale 3-family verification triangle (with `OLMo-2-0425-1B`) |

### 4.3 Engineering Loader Guards and Split Integrity (P1-3 & P1-4)

Every loader is subject to verified runtime guards, addressing silent data or runtime bugs uncovered during council auditing (`src/orthogauge/data.py`, `src/orthogauge/models.py`):

- **`OLMo-2` `.bin` & Cache Guards:** Only `.bin` weights exist for `OLMo-2-1124-7B-SFT` and `-DPO`. These require `torch >= 2.6` (CVE-2025-32434). `OLMo-2-1124-7B-Instruct` and `OLMo-2-0425-1B-Instruct` require `use_cache = False`. In addition, `Mistral-7B-v0.3` avoids processing duplicate `consolidated.safetensors` files.
- **Streaming `DetectRL-X`:** Multi-hundred-MB single JSON arrays are streamed using `ijson.items(fh, "item")`. Only items with `lang == "english"` and `split == "test"` are selected and, as required, paired `group_id` is maintained. Filtering is done on-the-fly.
- **ESL Corpus Guards:** `W&I+LOCNESS` processes essay-level `wi+locness/json/{A,B,C}.{train,dev}.json` (never sentence-level `.m2`) and cleanly skips `replacement=null` spans ahead of right-to-left character application. `ELLIPSE` can unlock the encrypted test archive password (`ellipse_test`).
- **Hard Group-Disjointness Assertion:** `assert_group_disjoint_splits` produces an `AssertionError` if there is any overlap in either `source_id` or the paired-row `group_id` between the `dev` and `gate` divisions.

### 4.4 Hardened Stage-0 Kill-Gate and H1/H2/H3 Honesty Criteria (P1-5)

We pre-register three mutually exclusive scientific outcomes:

- **H1 (Hyper-Platonic AI Convergence):** Following iso-perplexity residualization, AI text aligns *more strongly* in static-stripped nonlinear J-space ($`S_{\mathrm{C1}}`$) and J-weighted kernel lift ($`S_{\mathrm{C3a}}`$) when compared to human and ESL text, even after controlling for `Final-Layer Logit-Cov CKA` ($`K_{U, h_L}`$).
- **H2 (Fluency / Zero-Order Confound Mirage — Falsifying Null):** Apparent J-space separation disappears when static span subspaces, J-lens loudness norms, late-2026 scalar baselines and $`K_{U, h_L}`$ are accounted for.
- **H3 (Plato's-Cave Naturalness / Synthetic Divergence):** Disjoint families align *more tightly* on natural human text than on synthetic, paraphrased, or chat AI text (negative sign reflects lower J-agreement for AI alongside high $`\log p`$), surviving all confound controls.

The independent sign polarities ($`\pm 1`$ for H1 vs. H3) and human-only standardization settings are fit **exclusively on the `199`-doc `dev` division** and independently tested out-of-sample on the **`401`-doc frozen `gate` division**. The hardened Stage-0 Kill-Gate is detailed in Table 3 (`src/orthogauge/stats.py`).

| Stage-0 Gate | Exact Quantitative Pass Criterion (Frozen Out-of-Sample `gate` Fold) | Confound / Failure Mode Guarded |
|---|---|---|
| **Numerical Gate** | Theorem 2 VJP rel. $`L_2`$ err $`< 10^{-4}`$ (`fp32`) and $`< 10^{-2}`$ (`fp16`/`bf16`), **AND** cross-family 87%-depth `CKA_J` $`\ge 0.70`$ | Exact gradient math & Platonic J-space existence |
| **Gate 1 (Raw & Null, per tier)** | Out-of-sample $`\mathrm{AUROC} \ge 0.72`$, **AND** beats matched null (`R_shuf` for $`S_{\mathrm{C1}}`$; `K_S^{B,pi}` for $`S_{\mathrm{C3a}}`$) by $`\ge +0.15`$ AUROC; for $`S_{\mathrm{C3a}}`$ additionally beats `Final-Layer Logit-Cov CKA` ($`K_{U, h_L}`$) by $`\ge +0.03`$ AUROC | Chance alignment & zero-order off-target logit covariance |
| **Gate 2 (Iso-PPL Independence)** | On out-of-sample iso-perplexity ESL-vs-AI slice, cubic-spline residual $`r_J`$ (against scalar stack `[log p_A, log p_B, Binoculars, Fast-DetectGPT, DivEye, LAPD]`) achieves $`\mathrm{AUROC} \ge 0.58`$ **AND** nested Logistic LRT $`p < 10^{-2}`$ (strict `AND` semantics) | Perplexity / scalar-baseline collinearity |
| **Gate 3 (J-Space Specificity)** | Beats **both** static unembedding ($`J = I`$) **AND** static $`H`$-space Procrustes by $`\ge +0.03`$ AUROC (or $`\ge +3.0`$ pp $`\mathrm{TPR@1\%FPR}`$) | Static activation / skip-connection leakage |
| **Decision Matrix** | `PROCEED_FULL` (T1 & T2 pass) · `PIVOT_TIER1_ONLY` (T1 only passes; skip Stage-3 backward passes) · `PIVOT_TIER2_ONLY` (T2 only passes) · `HALT_H2_NULL` (both fail; halt expansion and report verified null) | Eliminates post-hoc HARKing & sunk-cost continuation |

---

## 5. Empirical Verification & Results

### 5.1 Verified Three-Family Offline $`J_\ell`$ Extraction (`87%` Depth)

We ran exact batched context-averaged $`J_\ell`$ extraction across three completely disjoint transformer architectures—covering Pre-Norm GQA (`Qwen/Qwen2.5-3B`), Post-Norm + QK-Norm (`allenai/OLMo-2-0425-1B`), and Llama-style Pre-Norm (`HuggingFaceTB/SmolLM2-1.7B`)—all on real NVIDIA Tesla T4 GPUs (`results/manifests/j_*_l87_metrics.json`). Every checkpoint is pinned to an exact HuggingFace revision SHA and paired with a SHA-256 artifact manifest, with the live-verified extraction metrics reported in Table 4.

| Observer Model | Architecture / Norm | Pinned Revision SHA (`[:12]`) | Width $`d`$ / Layers $`L`$ | Layer $`\ell`$ (`87%`) | WikiText Passages | Frobenius Norm $`\lVert J_\ell \rVert_F`$ | Extraction Time (s) | Total Wall Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-3B` | Pre-Norm RMSNorm + GQA | `3aab1f1954e9` | `2048` / `36` | `31` | `64` | `55.3986` | `1055.18` | `1251.30` |
| `allenai/OLMo-2-0425-1B` | Post-Norm RMSNorm + QK-Norm | `a1847dff3500` | `2048` / `16` | `13` | `128` | `90.9215` | `965.16` | `1071.29` |
| `HuggingFaceTB/SmolLM2-1.7B` | Llama Pre-Norm RMSNorm | `effd688a1292` | `2048` / `24` | `20` | `128` | `77.2150` | `1169.89` | `1237.55` |

All three runs completed cleanly in a single atomic burst (wall time: `17.9`–`20.9` min on Tesla T4), producing well-conditioned exact $`2048 \times 2048`$ Jacobian operators across distinct normalization topologies.

### 5.2 Real-GPU Theorem 2 Single-Pass VJP Verification (P0-1 & P1-2)

Before computing downstream detection scores, we checked Theorem 2's custom `orthogauge_span_detached` attention backend (`SpanBlockDetachedAttentionFn`) directly against brute-force per-span PyTorch autograd (with zero attention detaching) on real GPU checkpoints across all three architectures (`n_docs_fp32 = 4`, `n_docs_low = 10` in `torch.float16` on Tesla T4). The exact relative $`L_2`$ errors from `results/manifests/j_*_l87_metrics.json` are summarized in Table 5.

| Observer Model | Architecture Family | `float32` Max Rel. $`L_2`$ Err (`n=4`) | `float32` Mean Rel. $`L_2`$ Err (`n=4`) | `float16` Max Rel. $`L_2`$ Err (`n=10`) | `float16` Mean Rel. $`L_2`$ Err (`n=10`) | Numerical Gate Status |
|---|---|---:|---:|---:|---:|:---:|
| `Qwen/Qwen2.5-3B` | Pre-Norm GQA | `8.473e-07` | `7.880e-07` | `0.001777` | `0.001418` | **PASS** (`< 1e-4` / `< 1e-2`) |
| `allenai/OLMo-2-0425-1B` | Post-Norm + QK-Norm | `9.578e-07` | `7.788e-07` | `0.002425` | `0.001710` | **PASS** (`< 1e-4` / `< 1e-2`) |
| `HuggingFaceTB/SmolLM2-1.7B` | Llama Pre-Norm | `7.367e-07` | `6.047e-07` | `0.001474` | `0.001223` | **PASS** (`< 1e-4` / `< 1e-2`) |

Every architecture clears the `float32` gate (`< 1e-4`) by over **100×** (`7.367e-07` to `9.578e-07`) and clears the low-precision `float16` gate (`< 1e-2`) by **4.1×–6.8×** (`0.001474` to `0.002425`). Our offline `float64` unit suite (`tests/test_theorem2_fd.py`, `tests/test_static_stripping.py`, `tests/test_kernels_and_procrustes.py`) also confirms central finite-difference agreement `< 1e-8` across $`k \in \{1, 2, 3\}`$ on both Pre-Norm GQA and Post-Norm+QK-Norm 4-layer causal Transformers (while showing that unshifted spans fail with `> 5%`—up to `63.8%` on Post-Norm + QK-Norm and `12.2%` on Pre-Norm GQA—error). It further verifies exact pure-skip zero leakage ($`\|g^\perp\|_2 < 10^{-10}`$) for $`k \in \{1, 2, 3, 4\}`$ at $`d = 4096`$, and confirms exact $`\mathrm{GL}(d)`$ invariance at $`\beta = 0`$ versus $`O(d)`$ invariance at $`\beta = 0.05`$.

![Real-GPU Theorem 2 Single-Pass VJP Verification Across Three Transformer Architectures](figures/fig2_theorem2_vjp_verification.png)

*Figure 2 (`paper/figures/fig2_theorem2_vjp_verification.png`): Panel A shows real-GPU relative $`L_2`$ error of Theorem 2's single-pass left-shifted predictor-position span-block-detached pullback compared against brute-force per-span autograd across Pre-Norm GQA (`Qwen2.5-3B`), Post-Norm + QK-Norm (`OLMo-2-0425-1B`), and Llama Pre-Norm (`SmolLM2-1.7B`) in both `float32` and `float16`, evaluated against pre-registered gates (`1e-4` and `1e-2`). Panel B reports exact $`87\%`$-depth Jacobian Frobenius norms ($`\|J_\ell\|_F`$) and wall-clock extraction throughput (passages per minute and total minutes) on Tesla T4 GPUs.*

### 5.3 Three-Family Cross-Architecture Platonic Alignment & Procrustes Transfer

Using the verified $`87\%`$-depth Jacobian operators, we assessed pairwise cross-family geometry across all three pairs on stem-disjoint held-out vocabulary words (`results/manifests/small3_triangle_alignment.json`, SHA-256 `24c00392...`). Table 6 summarizes debiased CKA for J-space (`CKA_J`), static unembedding (`CKA_U`, i.e., $`J = I`$), and static hidden states (`CKA_H`), along with symmetrized held-out transfer cosine for plain orthogonal Procrustes ($`\eta = 1.0`$), shrinkage-whitened Procrustes ($`\eta \ge 0.1`$), static $`H`$-space Procrustes, and shuffled-word null rotations ($`R^{\mathrm{shuf}}`$).

| Cross-Family Pair (`87%` Depth) | `CKA_J` (J-Space) | `CKA_U` ($`J = I`$) | J-over-U Lift ($`\Delta`$) | `CKA_H` (Static $`H`$) | Orth. Val $`\cos_{\mathrm{sym}}`$ ($`\eta = 1.0`$) | Best Whitened $`\eta`$ | Whitened Val $`\cos_{\mathrm{sym}}`$ | Static $`H`$ Val $`\cos_{\mathrm{sym}}`$ | Shuffled Null $`R^{\mathrm{shuf}}`$ $`\cos_{\mathrm{sym}}`$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B` $`\leftrightarrow`$ `OLMo-2-0425-1B` | `0.8158` | `0.7054` | `+0.1104` | `0.8640` | `0.6533` | `0.20` | `0.6923` | `0.6886` | `0.0009` |
| `Qwen2.5-3B` $`\leftrightarrow`$ `SmolLM2-1.7B` | `0.8510` | `0.6793` | `+0.1718` | `0.8674` | `0.6627` | `0.35` | `0.6817` | `0.6991` | `0.0010` |
| `OLMo-2-0425-1B` $`\leftrightarrow`$ `SmolLM2-1.7B` | `0.8247` | `0.7249` | `+0.0998` | `0.9016` | `0.6659` | `0.20` | `0.6997` | `0.7036` | `0.0013` |

![Cross-Family Platonic J-Space Alignment and Procrustes Transfer Geometry](figures/fig1_cross_family_geometry.png)

*Figure 1 (`paper/figures/fig1_cross_family_geometry.png`): Three-family cross-architecture debiased CKA (`CKA_J` vs. `CKA_U` vs. `CKA_H`, Panel A) and stem-disjoint held-out Procrustes transfer cosine (orthogonal $`\eta = 1.0`$, whitened $`\eta \ge 0.1`$, and shuffled null $`R^{\mathrm{shuf}}`$, Panel B) at $`87\%`$ depth; static $`H`$-space transfer cosines are reported in Table 6.*

**Key Scientific Observations from the Verified Alignment Triangle:**

1. **Strong Cross-Architecture Platonic Convergence Across Normalization Topologies:** Each pair clears the Stage-0 Numerical Gate (`CKA_J >= 0.70`) by `+0.1158` to `+0.1510`, covering Pre-Norm GQA, Post-Norm + QK-Norm, and Llama Pre-Norm families. Pulling static unembeddings backward through just the top $`13\%`$ of layers raises cross-family CKA by **`+0.0998` to `+0.1718`** over static unembeddings (`CKA_U`).
2. **Clean Stem-Disjoint Rotational Transfer and Exact Zero Null:** Held-out word J-lens directions transfer under zero-hyperparameter orthogonal Procrustes ($`\eta = 1.0`$) at `0.6533`–`0.6659` cosine (`0.6817`–`0.6997` with shrinkage whitening at $`\eta \in \{0.20, 0.35\}`$, well above our `0.10` stability floor). Shuffled-word null rotations drop to `0.0009`–`0.0013`, confirming zero vocabulary leakage.
3. **Why Gate 3 Static $`H`$-Space Controls Are Essential:** Static hidden-state alignment on isolated words is similarly high (`CKA_H` `0.8640`–`0.9016`), and the corresponding static $`H`$ Procrustes cosine reaches `0.6886`–`0.7036`. This observation directly backs our pre-registered Gate 3 requirement: before claiming a uniquely Jacobian-space detection effect, J-space detectors must outperform both $`J = I`$ and Static $`H`$-Space Procrustes, rather than merely beating random chance.

### 5.4 Complete Stage-0 600-Doc Frozen Kill-Gate Results (Unanimous 3/3 `HALT_H2_NULL`)

We carried out complete Stage-0 scoring for all three disjoint cross-family observer pairs (`Qwen2.5-3B ↔ SmolLM2-1.7B`, `Qwen2.5-3B ↔ OLMo-2-0425-1B`, and `OLMo-2-0425-1B ↔ SmolLM2-1.7B`) on the `600`-document `group_id`-disjoint pilot (`199 dev / 401 frozen gate`), plus every mandatory control (`K_{U, h_L}`, `K_{U, h_\ell}`, `H_space_procrustes`, `S_C1_rshuf`, `K_S_shuf_null`, `S_C3a_shuf_null`) and nine single-model/dual-model baselines (`LAPD`, `IRM`, `Binoculars`, `Perplexity`, `Lastde++`, `LEF`, `DivEye`, `Fast-DetectGPT`, `PHD`). We ran `10,000` cluster-bootstrap resampling iterations grouped by `group_id`. Paired DeLong tests with Holm-Bonferroni correction were also computed. Cubic-spline residualization was calculated relative to the 10-feature scalar stack (`PPL`, `Binoculars`, `Fast-DetectGPT`, `DivEye`, `LAPD` from both observers). Nested Logistic LRTs ran on the `130`-document matched Iso-PPL ESL-vs-AI gate slice (`65` ESL human, `65` AI). We also ran zero-peeking native 1% FPR threshold transfer (`results/manifests/stage0_analysis_3family.json`, SHA-256 `6bf7bfd4...`; `results/manifests/stage0_gate_*_verdicts.json`).

![Stage-0 Kill-Gate Leaderboard, Iso-PPL Residualized AUROC, and Nested Logistic LRT Significance Across All Three Cross-Family Pairs](figures/fig3_stage0_killgate_and_isoppl.png)

*Figure 3 (`paper/figures/fig3_stage0_killgate_and_isoppl.png`): Complete Stage-0 frozen gate outcomes (`n = 401`, 10,000 cluster-bootstrap resamples) across all three disjoint pairs. (A) Frozen out-of-sample Gate AUROC together with 95% cluster-bootstrap CIs compared against the Gate 1 `0.72` floor. Static `H_space_procrustes` matches or beats `S_C1_orth` on all 3/3 pairs. With an inverted `+1` sign, shuffled `R_shuf` yields scores from `0.637`–`0.730`. (B–C) On the `130`-document Iso-PPL ESL-vs-AI gate slice after cubic-spline residualization against all 10 scalar baselines, rotation-free double-centered `S_C3b_local_gram` is the sole geometric statistic meeting both Gate 2 floors (`>= 0.58` AUROC and nested LRT `p < 0.01`) across all 3/3 pairs.*

#### Table 7: Stage-0 Kill-Gate Verdict Summary Across All Three Disjoint Pairs

| Disjoint Pair | Numerical Gate | Tier 1 ($`S_{\mathrm{C3a}}`$) G1 / G2 / G3 | Tier 2 ($`S_{\mathrm{C1}}`$) G1 / G2 / G3 | Frozen Dev Sign | Stage-0 Decision |
|---|:---:|:---:|:---:|:---:|:---:|
| `Qwen2.5-3B` $`\leftrightarrow`$ `SmolLM2-1.7B` | **PASS** | `FAIL` / `FAIL` / `PASS` | `PASS` / `PASS` / `FAIL` | `-1` (`H3: Human > AI`) | **`HALT_H2_NULL`** |
| `Qwen2.5-3B` $`\leftrightarrow`$ `OLMo-2-0425-1B` | **PASS** | `FAIL` / `FAIL` / `FAIL` | `FAIL` / `FAIL` / `FAIL` | `-1` (`H3: Human > AI`) | **`HALT_H2_NULL`** |
| `OLMo-2-0425-1B` $`\leftrightarrow`$ `SmolLM2-1.7B` | **PASS** | `FAIL` / `FAIL` / `FAIL` | `PASS` / `FAIL` / `FAIL` | `-1` (`H3: Human > AI`) | **`HALT_H2_NULL`** |

*Note on automated gate evaluation (`src/orthogauge/stats.py`):* On `q3b_smol`, Tier 1 satisfies Gate 3 only through its `TPR at 1% FPR` (`7.0%` vs. `2.0%` `J=I` and `0.0%` `H_space`), while missing Gate 1 (`0.602 < 0.72`, below shuffled null `0.625`) and Gate 2 (`0.376`, $`p = 0.430`$). For Tier 2, `evaluate_stage0_kill_gate` uses Tier 2's own frozen `-1` sign to score the matched null `S_C1_rshuf`. That produces `null_auroc = 0.270`, `0.363`, and `0.345`, giving a mechanical Gate 1 `PASS` on `q3b_smol` and `olmo1b_smol`. Yet when `S_C1_rshuf` is oriented independently on `dev` (`+1` sign), it reaches AUROC scores of `0.730`, `0.637`, and `0.655`. That brings Tier 2's magnitude margin over the shuffled null down to `+0.031`, `+0.080`, and `+0.100` (all `< +0.15`; Table 10). More importantly, Tier 2 misses Gate 3 against static `H_space_procrustes` on **3/3 pairs** and misses Gate 2 on Iso-PPL residualization on **2/3 pairs**, leading to unanimous **`HALT_H2_NULL`**.

#### Table 8: Frozen Out-of-Sample Gate Leaderboard — ORTHOGAUGE Signals, Controls & Nulls (`n = 401`, 10,000 Cluster-Bootstrap Resamples)

| Method | Category | `q3b_smol` Sign / AUROC (95% CI) | `q3b_smol` Iso-PPL Resid ($`p`$) | `q3b_olmo1b` Sign / AUROC (95% CI) | `q3b_olmo1b` Iso-PPL Resid ($`p`$) | `olmo1b_smol` Sign / AUROC (95% CI) | `olmo1b_smol` Iso-PPL Resid ($`p`$) |
|---|---|---|---|---|---|---|---|
| `S_C3a_doc_ks_lift` | Tier 1 | `-1` / `0.602` `[0.547, 0.656]` | `0.376` (`0.4298`) | `-1` / `0.630` `[0.574, 0.684]` | `0.550` (`0.8037`) | `-1` / `0.523` `[0.465, 0.580]` | `0.376` (`0.0283`) |
| `S_C3a_vs_hL` | Tier 1 Abl. | `-1` / `0.459` `[0.404, 0.517]` | `0.447` (`0.9637`) | `+1` / `0.579` `[0.523, 0.634]` | `0.535` (`0.7184`) | `+1` / `0.641` `[0.586, 0.695]` | `0.574` (`0.0839`) |
| `S_C1_orth` | Tier 2 | `-1` / `0.761` `[0.712, 0.808]` | `0.812` (`8.69e-10`) | `-1` / `0.717` `[0.666, 0.766]` | `0.432` (`0.5110`) | `-1` / `0.754` `[0.705, 0.800]` | `0.560` (`0.0970`) |
| `S_C1_whitened` | Tier 2 Abl. | `-1` / `0.758` `[0.709, 0.804]` | `0.809` (`8.76e-10`) | `-1` / `0.722` `[0.671, 0.771]` | `0.439` (`0.8409`) | `-1` / `0.769` `[0.722, 0.815]` | `0.585` (`0.0280`) |
| `S_C1_single_tok` | Fertility Ctrl | `-1` / `0.757` `[0.709, 0.805]` | `0.820` (`8.69e-10`) | `-1` / `0.714` `[0.663, 0.763]` | `0.421` (`0.4490`) | `-1` / `0.743` `[0.694, 0.791]` | `0.558` (`0.1963`) |
| `S_C1_unproj` | Unstripped | `-1` / `0.792` `[0.746, 0.835]` | `0.829` (`9.58e-10`) | `-1` / `0.718` `[0.668, 0.766]` | `0.466` (`0.9965`) | `-1` / `0.751` `[0.703, 0.797]` | `0.613` (`0.3256`) |
| `S_C3b_local_gram` | Rot.-Free Diag. | `-1` / `0.579` `[0.523, 0.636]` | **`0.792` (`6.58e-09`)** | `-1` / `0.566` `[0.508, 0.621]` | **`0.790` (`9.27e-04`)** | `-1` / `0.620` `[0.564, 0.674]` | **`0.814` (`0.0020`)** |
| `K_U_h_L_logit_cov` | P0-3 Control | `-1` / `0.590` `[0.534, 0.645]` | `0.510` (`0.4966`) | `-1` / `0.568` `[0.511, 0.624]` | `0.556` (`0.5957`) | `-1` / `0.611` `[0.555, 0.665]` | `0.490` (`0.4412`) |
| `K_U_h_ell_J_eq_I` | Gate 3 ($`J=I`$) | `-1` / `0.529` `[0.472, 0.585]` | `0.562` (`0.8218`) | `+1` / `0.563` `[0.505, 0.620]` | `0.543` (`0.1074`) | `-1` / `0.552` `[0.497, 0.608]` | `0.524` (`0.2017`) |
| `H_space_procrustes` | Gate 3 ($`H`$) | `-1` / `0.775` `[0.729, 0.821]` | `0.611` (`0.0108`) | `-1` / `0.713` `[0.661, 0.764]` | `0.474` (`0.3820`) | `-1` / `0.761` `[0.711, 0.809]` | `0.549` (`0.0145`) |
| `S_C1_rshuf` | Gate 1 Null | `+1` / `0.730` `[0.681, 0.778]` | `0.558` (`0.0202`) | `+1` / `0.637` `[0.582, 0.690]` | `0.410` (`0.9803`) | `+1` / `0.655` `[0.600, 0.707]` | `0.598` (`0.1572`) |
| `K_S_shuf_null` | Gate 1 Null | `-1` / `0.587` `[0.531, 0.643]` | `0.563` (`0.0139`) | `-1` / `0.659` `[0.605, 0.712]` | `0.663` (`0.0207`) | `-1` / `0.609` `[0.552, 0.664]` | `0.576` (`0.0277`) |
| `S_C3a_shuf_null` | Gate 1 Null | `-1` / `0.625` `[0.571, 0.680]` | `0.554` (`0.0207`) | `-1` / `0.637` `[0.585, 0.690]` | `0.600` (`0.0242`) | `-1` / `0.596` `[0.542, 0.654]` | `0.448` (`0.1626`) |

#### Table 9: Single-Model & Dual-Model Zero-Shot Baselines on Frozen Stage-0 Gate (`n = 401`)

| Baseline Method | `Qwen2.5-3B` AUROC (95% CI) | `Qwen2.5-3B` TPR@1% / Nat / ESL FPR | `OLMo-2-0425-1B` AUROC (95% CI) | `OLMo-2-0425-1B` TPR@1% / Nat / ESL FPR | `SmolLM2-1.7B` AUROC (95% CI) | `SmolLM2-1.7B` TPR@1% / Nat / ESL FPR |
|---|---|---|---|---|---|---|
| `LAPD` (Base vs. Inst) | `0.837` `[0.796, 0.876]` | `2.0%` / `0.8%` / `0.0%` | `0.891` `[0.858, 0.923]` | `20.9%` / `0.0%` / `0.0%` | `0.834` `[0.793, 0.873]` | `3.5%` / `2.3%` / `0.0%` |
| `IRM` (Base vs. Inst) | `0.768` `[0.722, 0.812]` | `2.5%` / `0.8%` / `0.0%` | `0.862` `[0.824, 0.898]` | `18.9%` / `0.0%` / `0.0%` | `0.820` `[0.777, 0.860]` | `6.0%` / `6.0%` / `0.0%` |
| `Binoculars` | `0.633` `[0.577, 0.687]` | `11.4%` / `3.0%` / `0.0%` | `0.857` `[0.819, 0.892]` | `22.4%` / `0.8%` / `0.0%` | `0.703` `[0.650, 0.754]` | `15.9%` / `1.5%` / `0.0%` |
| `Perplexity` (NLL) | `0.714` `[0.664, 0.765]` | `0.5%` / `3.0%` / `0.0%` | `0.664` `[0.609, 0.719]` | `13.4%` / `3.0%` / `0.0%` | `0.705` `[0.652, 0.757]` | `6.0%` / `2.3%` / `0.0%` |
| `Lastde++` | `0.679` `[0.625, 0.732]` | `1.0%` / `4.5%` / `0.0%` | `0.630` `[0.573, 0.686]` | `11.4%` / `3.0%` / `0.0%` | `0.670` `[0.615, 0.725]` | `3.5%` / `5.3%` / `1.5%` |
| `LEF` (Local Entropy) | `0.583` `[0.526, 0.639]` | `1.5%` / `3.0%` / `0.0%` | `0.644` `[0.589, 0.698]` | `3.0%` / `2.3%` / `0.0%` | `0.627` `[0.571, 0.682]` | `5.5%` / `5.3%` / `0.0%` |
| `DivEye` | `0.610` `[0.553, 0.666]` | `2.0%` / `8.3%` / `1.5%` | `0.567` `[0.508, 0.624]` | `9.5%` / `3.0%` / `0.0%` | `0.593` `[0.536, 0.650]` | `3.0%` / `3.0%` / `0.0%` |
| `Fast-DetectGPT` | `0.571` `[0.513, 0.627]` | `15.9%` / `3.8%` / `1.5%` | `0.609` `[0.550, 0.666]` | `29.4%` / `4.5%` / `0.0%` | `0.546` `[0.488, 0.605]` | `17.4%` / `2.3%` / `1.5%` |
| `PHD` (Intrinsic Dim.) | `0.525` `[0.468, 0.582]` | `0.0%` / `1.5%` / `0.0%` | `0.512` `[0.455, 0.569]` | `0.5%` / `2.3%` / `0.0%` | `0.558` `[0.501, 0.616]` | `0.0%` / `0.0%` / `0.0%` |

#### Table 10: Paired DeLong Tests (Holm-Bonferroni Adjusted) & Iso-PPL Nested Logistic LRTs Across All Three Pairs

| Pair | Comparison / Iso-PPL Test | Metric 1 | Metric 2 | Delta / $`\chi^2`$ | DeLong $`z`$ / Iso-PPL CI | Raw $`p`$ | Holm-Adj $`p`$ / Pass |
|---|---|---:|---:|---:|---|---:|---:|
| `q3b_smol` | DeLong: `S_C1_orth` vs. `H_space_procrustes` | `0.761` | `0.775` | `-0.014` | `z = -0.93` | `0.3511` | `1.0000` (G3 FAIL) |
| `q3b_olmo1b` | DeLong: `S_C1_orth` vs. `H_space_procrustes` | `0.717` | `0.713` | `+0.004` | `z = 0.21` | `0.8368` | `1.0000` (G3 FAIL) |
| `olmo1b_smol` | DeLong: `S_C1_orth` vs. `H_space_procrustes` | `0.754` | `0.761` | `-0.006` | `z = -0.41` | `0.6836` | `0.8180` (G3 FAIL) |
| `q3b_smol` | DeLong: `S_C1_orth` vs. `S_C1_rshuf` (indep. `+1`) | `0.761` | `0.730` | `+0.031` | `z = 1.25` | `0.2123` | `1.0000` |
| `q3b_olmo1b` | DeLong: `S_C1_orth` vs. `S_C1_rshuf` (indep. `+1`) | `0.717` | `0.637` | `+0.080` | `z = 2.77` | `0.0055` | `0.0663` |
| `olmo1b_smol` | DeLong: `S_C1_orth` vs. `S_C1_rshuf` (indep. `+1`) | `0.754` | `0.655` | `+0.100` | `z = 2.81` | `0.0050` | `0.0400` |
| `q3b_smol` | DeLong: `S_C1_orth` vs. `K_U_h_ell_J_eq_I` | `0.761` | `0.529` | `+0.232` | `z = 7.85` | `4.13e-15` | `8.25e-14` |
| `q3b_olmo1b` | DeLong: `S_C1_orth` vs. `K_U_h_ell_J_eq_I` | `0.717` | `0.563` | `+0.154` | `z = 3.67` | `2.44e-04` | `0.0037` |
| `olmo1b_smol` | DeLong: `S_C1_orth` vs. `K_U_h_ell_J_eq_I` | `0.754` | `0.552` | `+0.202` | `z = 6.17` | `7.04e-10` | `1.20e-08` |
| `q3b_smol` | Iso-PPL LRT: `S_C3b_local_gram` (raw `0.928`) | `0.792` | — | `33.66` | `[0.712, 0.867]` | `6.58e-09` | **G2 PASS** |
| `q3b_olmo1b` | Iso-PPL LRT: `S_C3b_local_gram` (raw `0.920`) | `0.790` | — | `10.97` | `[0.707, 0.863]` | `9.27e-04` | **G2 PASS** |
| `olmo1b_smol` | Iso-PPL LRT: `S_C3b_local_gram` (raw `0.947`) | `0.814` | — | `9.53` | `[0.737, 0.884]` | `0.0020` | **G2 PASS** |
| `q3b_smol` | Iso-PPL LRT: `S_C1_orth` (raw `0.976`) | `0.812` | — | `37.60` | `[0.736, 0.880]` | `8.69e-10` | G2 PASS |
| `q3b_olmo1b` | Iso-PPL LRT: `S_C1_orth` (raw `0.700`) | `0.432` | — | `0.43` | `[0.334, 0.532]` | `0.5110` | G2 FAIL |
| `olmo1b_smol` | Iso-PPL LRT: `S_C1_orth` (raw `0.833`) | `0.560` | — | `2.75` | `[0.459, 0.658]` | `0.0970` | G2 FAIL |

### 5.5 Mechanistic Discoveries & Zero-Peeking ESL Fairness

Even though unanimous `HALT_H2_NULL` falsification is a negative finding, comparing our `H_space_procrustes` and `S_C1_rshuf` controls against the rotation-free `S_C3b_local_gram` companion diagnostic highlights two concrete geometric mechanisms and confirms a verified fairness property:

1. **Mean-Cone Anisotropy Confound Explains Global Procrustes Failure (`S_C1_rshuf` Sign-Inversion).** Even though shuffled Procrustes validation cosine collapses to `0.0009`–`0.0013` on isolated anchor words (Table 6), applying the identical shuffled rotation `R_shuf` to contextual static-stripped span pullbacks produces `0.637`–`0.730` Gate AUROC with an **inverted `+1` sign** across all three pairs (`0.730` on `q3b_smol`, `0.637` on `q3b_olmo1b`, and `0.655` on `olmo1b_smol`). Contextual pullbacks $`g_{A,m}^\perp(x)`$ and $`g_{B,m}^\perp(x)`$ are drawn toward the main anisotropic corpus cones $`\mu_A, \mu_B`$. Human and AI text differ in how tightly they cluster around those cones. With a random orthogonal map $`R_{\mathrm{shuf}}`$, the scalar projection $`\cos(R_{\mathrm{shuf}} \mu_A, \mu_B)`$ holds a steady non-zero random sign and size. Even with zero lexical alignment, document-level cone concentration therefore acts as a proxy detection marker. That same shared anisotropy is behind `S_C1_orth`'s inability to separate from static hidden-state `H_space_procrustes` ($`\Delta \in [-0.014, +0.004]`$, Holm $`p \ge 0.818`$). To decouple cross-corpus genre shift from within-corpus mean-cone anisotropy in follow-up work, we implemented [`scripts/stage0_within_corpus_diag.py`](../scripts/stage0_within_corpus_diag.py), which evaluates unit-normalized document centering ($`u_m - \bar{u}`$) and dev-estimated orthogonal cone projection ($`g_m - (g_m \cdot \mu)\mu`$). That analysis targets a strictly `group_id`-disjoint `400`-document within-corpus matched slice (`DetectRL-X` + `MAGE`). This follow-up GPU diagnostic is queued separately, so no unexecuted diagnostic numbers are reported here.

2. **Rotation-Free Double-Centered `Local-Gram-CKA` ($`S_{\mathrm{C3b}}`$): 3/3 reproducibility for Residualized Iso-PPL Detection and Reveals a Sign-Inversion.** Unlike `S_C1`, `S_C3b_local_gram` compares double-centered within-document $`M \times M`$ span Gram matrices without any global Procrustes rotation $`R`$. Global mean-cone shift is therefore canceled by construction. Across **all 3/3 disjoint pairs**, `S_C3b_local_gram` is the **sole** geometric statistic passing Iso-PPL spline-residualized detection (`0.792`, $`\chi^2 = 33.66`$, $`p = 6.58 \times 10^{-9}`$ on `q3b_smol`; `0.790`, $`\chi^2 = 10.97`$, $`p = 9.27 \times 10^{-4}`$ on `q3b_olmo1b`; `0.814`, $`\chi^2 = 9.53`$, $`p = 0.0020`$ on `olmo1b_smol`). That beats static `H_space_procrustes` (`0.474`–`0.611`, $`p \ge 0.0108`$) and shuffled null `S_C1_rshuf` (`0.410`–`0.598`, $`p \ge 0.0202`$) by a wide margin. Importantly, Table 11 shows *why* pooled Gate AUROC values for `S_C3b` stay fairly modest (`0.566`–`0.620`). On **all 3/3 pairs**, `S_C3b` shows a sharp **regime sign-flip**: clean low-temperature AI (`0.273`–`0.373` vs. All Human) displays **higher** cross-family Gram agreement under `H1`, whereas paraphrased AI (`0.654`–`0.707`) and frontier instruction-chat AI (`0.747`–`0.779`) display **lower** cross-family Gram agreement under `H3`, reaching `0.822`–`0.891` and `0.927`–`0.944` against ESL essays. Clean greedy or low-temperature generation follows standard high-probability trajectories, so disjoint families share similar local span covariances. However, paraphrasing and frontier chat modify this local cross-family sensitivity structure. Since a single linear sign cannot capture both tails at once, pooling clean and paraphrased/frontier AI cancels out the signal.

3. **Zero-Peeking Native 1% FPR Transfer Achieves `0.0%` ESL FPR Across All Primary Geometric Signals.** Figure 4 and Table 11 report realized Native and ESL FPR when thresholds are calibrated strictly at `1%` FPR on native human `dev` documents (`n = 199`), then transferred without re-tuning to the `401`-document `gate` fold. Every primary ORTHOGAUGE geometric signal (`S_C3a_doc_ks_lift`, `S_C1_orth`, `S_C1_whitened`, `S_C1_single_tok`, `S_C3b_local_gram`, and `H_space_procrustes`) holds **`0.0%` realized ESL FPR** across all three pairs, comfortably clearing the pre-registered $`\le 3.0\%`$ K5 fairness cap. Only the secondary `S_C3a_vs_hL` ablation goes above K5, reaching `4.5%` ESL FPR on `q3b_smol`. By contrast, single-model scalar detectors show elevated Native FPR drift (`DivEye_q3b` `8.3%` Native / `1.5%` ESL; `Lastde_smol` `5.3%` Native / `1.5%` ESL; `FastDetectGPT_q3b` `3.8%` Native / `1.5%` ESL) and collapse below chance when distinguishing paraphrased or frontier chat AI from ESL essays (`Binoculars_q3b`: `0.416` paraphrase / `0.483` frontier vs. ESL; `FastDetectGPT_q3b`: `0.385` / `0.378`; `DivEye_q3b`: `0.318` / `0.444`).

![Native 1% FPR Threshold Transfer and Per-Stratum AI Detection vs. ESL Human Essays](figures/fig4_esl_fpr_and_strata.png)

*Figure 4 (`paper/figures/fig4_esl_fpr_and_strata.png`): Zero-peeking ESL fairness audit and per-stratum breakdown on `Qwen2.5-3B ↔ SmolLM2-1.7B` (`n = 401`). (A) Realized Native and ESL human FPR at the `dev`-calibrated native `1.0%` FPR cutoff against the K5 `3.0%` cap. All primary ORTHOGAUGE geometric signals (`S_C3a`, `S_C1`, `S_C3b`, `H_space`) keep ESL FPR at `0.0%`, while `DivEye` (`8.3%` Native / `1.5%` ESL) and `Fast-DetectGPT` (`3.8%` / `1.5%`) drift above target. (B) Per-stratum AI vs. ESL Human AUROC showing `S_C3b_local_gram`'s sign-flip between clean AI (`0.452`) and paraphrased (`0.858`) / frontier chat (`0.935`) AI. `Binoculars`, `Fast-DetectGPT`, and `DivEye` also collapse sharply on paraphrased and frontier chat AI against ESL essays.*

#### Table 11: Per-Stratum AI Detection AUROC (`Clean`, `Paraphrase`, `Frontier Chat`) & Realized Native / ESL FPR (Native 1% Calibration)

| Pair / Method | Native FPR | ESL FPR | Clean AI vs. All / ESL | Paraphrase AI vs. All / ESL | Frontier Chat vs. All / ESL |
|---|---:|---:|---|---|---|
| `q3b_smol`: `S_C3b_local_gram` | `0.8%` | `0.0%` | `0.295` / `0.452` | `0.695` / `0.858` | `0.747` / `0.935` |
| `q3b_olmo1b`: `S_C3b_local_gram` | `1.5%` | `0.0%` | `0.273` / `0.426` | `0.654` / `0.822` | `0.771` / `0.927` |
| `olmo1b_smol`: `S_C3b_local_gram` | `5.3%` | `0.0%` | `0.373` / `0.569` | `0.707` / `0.891` | `0.779` / `0.944` |
| `q3b_smol`: `S_C1_orth` | `2.3%` | `0.0%` | `0.704` / `0.929` | `0.821` / `0.973` | `0.758` / `0.987` |
| `q3b_olmo1b`: `S_C1_orth` | `0.8%` | `0.0%` | `0.814` / `0.885` | `0.692` / `0.814` | `0.646` / `0.767` |
| `olmo1b_smol`: `S_C1_orth` | `0.0%` | `0.0%` | `0.873` / `0.952` | `0.692` / `0.830` | `0.697` / `0.852` |
| `q3b_smol`: `S_C3a_doc_ks_lift` | `1.5%` | `0.0%` | `0.852` / `0.857` | `0.562` / `0.548` | `0.393` / `0.349` |
| `q3b_olmo1b`: `S_C3a_doc_ks_lift` | `0.8%` | `0.0%` | `0.765` / `0.881` | `0.539` / `0.691` | `0.587` / `0.731` |
| `olmo1b_smol`: `S_C3a_doc_ks_lift` | `2.3%` | `0.0%` | `0.751` / `0.790` | `0.431` / `0.463` | `0.387` / `0.413` |
| `q3b_smol`: `H_space_procrustes` | `1.5%` | `0.0%` | `0.850` / `0.952` | `0.754` / `0.891` | `0.722` / `0.890` |
| `q3b_olmo1b`: `H_space_procrustes` | `0.0%` | `0.0%` | `0.810` / `0.934` | `0.700` / `0.847` | `0.629` / `0.825` |
| `olmo1b_smol`: `H_space_procrustes` | `0.0%` | `0.0%` | `0.807` / `0.908` | `0.767` / `0.876` | `0.708` / `0.886` |
| Baseline: `Binoculars_q3b` | `3.0%` | `0.0%` | `0.945` / `0.966` | `0.452` / `0.416` | `0.502` / `0.483` |
| Baseline: `FastDetectGPT_q3b` | `3.8%` | `1.5%` | `0.941` / `0.954` | `0.391` / `0.385` | `0.381` / `0.378` |
| Baseline: `DivEye_q3b` | `8.3%` | `1.5%` | `0.965` / `0.990` | `0.373` / `0.318` | `0.492` / `0.444` |
| Baseline: `LAPD_q3b` | `0.8%` | `0.0%` | `0.814` / `0.832` | `0.812` / `0.838` | `0.885` / `0.909` |

### 5.6 Pre-Registered 7B Cross-Family Scaling Halt & Replication Protocol

As set out in [`PREREGISTRATION.md`](../PREREGISTRATION.md), full 7B+ cross-family scaling (`Qwen2.5-7B ↔ OLMo-2-1124-7B ↔ Mistral-7B-v0.3`) together with `53%`-depth extraction depended on passing Stage-0 Gate 1–3. Following the unanimous 3/3 `HALT_H2_NULL` outcome and sustained upstream Colab higher-VRAM capacity `503` contention during atomic 7B extraction (despite confirming that batched `mb=8, chunk=32` extraction fits cleanly within `24 GB` L4 VRAM), we stopped further 7B compute spending instead of crossing our pre-registered stopping boundary. No 7B detection metrics are extrapolated or fabricated. To support community replication and future hypothesis-driven testing of rotation-free local Gram statistics at 7B+ scale, ready-to-run, disk-chunked 7B pipelines are released in [`scripts/stage0_burst_c_killgate.py`](../scripts/stage0_burst_c_killgate.py) and [`scripts/stage1_7b_mistral_and_53pct.py`](../scripts/stage1_7b_mistral_and_53pct.py). Verified shared single-token vocabulary intersections are also included (`24,047` for `Qwen2.5-7B ∩ OLMo-2-1124-7B`; `9,339` all-3 intersection; Table 2).

---

## 6. Limitations, Ethics & Reproducibility

### 6.1 Methodological Limitations

1. **White-Box Observer Requirement.** While ORTHOGAUGE does not require any access to the *generator* LLM $`G`$, and is solely evaluated on unseen generator families outside observer families $`A`$ and $`B`$ ($`G \notin \{A, B\}`$), it must have white-box forward/backward access to both open-weight observer families $`(A, B)`$ to calculate $`J_\ell`$ and execute Theorem 2 suffix pullbacks.
2. **Sequence Length Cap and Short-Text Floor.** Main assessment data is clipped at `max_length = 512` tokens (`1024` for ablation studies) to ensure that suffix backward memory stays under `25 GB` VRAM. As with Janga & Zhan (`arXiv:2611.10901v1`), shorter text sections yield fewer synchronized spans and heightened covariance variance. Explicit length-bucket reporting and abstention below reliability floors are therefore necessary.
3. **Scale and Restricted Growth.** Validated GPU assessments were conducted on three architecturally disjoint observer families of 1B–3B parameter size (`Qwen2.5-3B`, `OLMo-2-0425-1B`, `SmolLM2-1.7B`) at `87%` model depth, on the `600`-document Stage-0 pilot (`199 dev / 401 gate`; full canonicalized Burst A spine `5,972` documents). Given that all three observer duos unanimously triggered `HALT_H2_NULL`, full Stages 1–4 9,000-document expansion and 7B+ observer scaling were deliberately halted in accordance with pre-registration. Furthermore, the `S_C3b_local_gram` Iso-PPL replication and clean-vs-paraphrase/frontier regime sign-flip were noted during an exploratory companion diagnostic and must receive dedicated within-corpus confirmation (`scripts/stage0_within_corpus_diag.py`) prior to any deployment claims.
4. **Compute Overhead vs. Exploratory Rotation-Free Diagnostics.** Both Tier 2 and `S_C3b_local_gram` involve one suffix backward pass ($`\approx 1.26\,F_{\mathrm{full}}`$ at $`87\%`$ depth). Although forward-only Tier 1 (`S_C3a`) failed Stage 0, further research into double-centered or two-tailed local Gram detectors should specifically assess whether a rotation-free backward pass is computationally merited compared to robust dual-model base-vs-instruct baselines (`LAPD`, `IRM`).

### 6.2 Ethics, ESL Fairness & Pre-Registration Integrity

False accusations of AI generation can cause significant academic and professional harm. Non-native English writers are especially vulnerable to such accusations (`arXiv:2304.02819v3`; `arXiv:2608.26710v1`). Rather than functioning as a punitive binary detector, ORTHOGAUGE is provided as an audit-grade scientific measurement and falsification study. All primary ORTHOGAUGE geometric signals (`S_C3a_doc_ks_lift`, `S_C1_orth`, `S_C3b_local_gram` and `H_space_procrustes`) conformed to our pre-registered K5 cap and attained a `0.0%` realized ESL FPR at 1% native calibration for all three pairs. By contrast, the secondary `S_C3a_vs_hL` ablation exceeded K5 (`4.5%` on `q3b_smol`). Crucially, having received unanimous 3/3 `HALT_H2_NULL` results from Stage 0, we adhered openly to our pre-registered stopping rule without manually tuning thresholds, switching hypotheses or cherry-picking the one pair for which `S_C1_orth` passed Gate 2.

### 6.3 Reproducibility and Automated Verification

- **Pinned Assets & Deterministic Hashing:** Models are locked to exact HuggingFace commit SHAs (`configs/orthogauge_v1.1.yaml`, `src/orthogauge/models.py`). Splits are also hashed deterministically via SHA-256 group hashing (`seed = 20261204`). For every experiment, a companion SHA-256 manifest is generated and stored in the `results/manifests/` folder.
- **Automated Number & Privacy Verification:** `scripts/verify_paper_numbers.py` runs in strict mode with zero unresolved placeholders. It verifies that all numerical data in this manuscript and in `README.md` agrees (within exact tolerance `<= 0.0005`) with that in `results/manifests/*.json`. This confirms GFM/LaTeX rendering hygiene and also verifies the four embedded figures. `scripts/audit_privacy.py` reviews tracked files and git history to confirm that no emails, local home paths or credentials have been exposed.
- **AI Involvement Disclosure:** Heavy AI agent participation occurred across design, coding, GPU orchestration, analysis, auditing, and writing. Such involvement has been under human author direction, oversight, verification and release approval. Further details are provided within the [AI Involvement & Transparency Disclosure](#ai-involvement--transparency-disclosure) section immediately following the Abstract.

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
