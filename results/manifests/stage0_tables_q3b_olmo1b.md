# ORTHOGAUGE Stage-0 Statistical Synthesis Tables

- Bootstrap resamples: `10000` (cluster-grouped by `group_id`)
- Source parquets: `stage0_3family_scores_600.parquet`

## Pair: Qwen2.5-3B vs OLMo-2-1B (`q3b_olmo1b`)

Dev docs: `199`, Frozen Gate docs: `401`, Iso-PPL ESL-vs-AI Gate docs: `130`.

### Table 1: Frozen Gate Leaderboard (95 pct Cluster-Bootstrap CI)

| Method | Category | Dev Sign | Gate AUROC | 95 pct CI | TPR at 1 pct FPR (pct) | pAUROC (0 to 0.01) | Iso-PPL AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S_C3a_doc_ks_lift` | ORTHOGAUGE Tier 1 | -1 | 0.630 | [0.574, 0.684] | 1.5 | 0.007 | 0.669 |
| `S_C3a_vs_hL` | ORTHOGAUGE Tier 1 | +1 | 0.579 | [0.523, 0.634] | 7.0 | 0.042 | 0.538 |
| `S_C1_orth` | ORTHOGAUGE Tier 2 | -1 | 0.717 | [0.666, 0.766] | 0.5 | 0.002 | 0.700 |
| `S_C1_whitened` | ORTHOGAUGE Tier 2 | -1 | 0.722 | [0.671, 0.771] | 1.0 | 0.005 | 0.714 |
| `S_C1_single_tok` | ORTHOGAUGE Tier 2 | -1 | 0.714 | [0.663, 0.763] | 0.5 | 0.005 | 0.688 |
| `S_C1_unproj` | ORTHOGAUGE Ablation | -1 | 0.718 | [0.668, 0.766] | 9.5 | 0.062 | 0.644 |
| `S_C3b_local_gram` | ORTHOGAUGE Tier 2 | -1 | 0.566 | [0.508, 0.621] | 0.0 | 0.000 | 0.920 |
| `K_S_raw_cka` | ORTHOGAUGE Raw | -1 | 0.543 | [0.486, 0.599] | 0.5 | 0.002 | 0.573 |
| `K_U_h_L_logit_cov` | Control | -1 | 0.568 | [0.511, 0.624] | 6.5 | 0.062 | 0.578 |
| `K_U_h_ell_J_eq_I` | Control | +1 | 0.563 | [0.505, 0.620] | 1.5 | 0.007 | 0.588 |
| `H_space_procrustes` | Control | -1 | 0.713 | [0.661, 0.764] | 0.5 | 0.002 | 0.802 |
| `S_C1_rshuf` | Null | +1 | 0.637 | [0.582, 0.690] | 5.5 | 0.055 | 0.504 |
| `K_S_shuf_null` | Null | -1 | 0.659 | [0.605, 0.712] | 4.5 | 0.032 | 0.757 |
| `S_C3a_shuf_null` | Null | -1 | 0.637 | [0.585, 0.690] | 3.5 | 0.030 | 0.767 |
| `Binoculars_q3b` | SOTA Baseline | +1 | 0.633 | [0.577, 0.687] | 11.4 | 0.077 | 0.401 |
| `Binoculars_olmo1b` | SOTA Baseline | +1 | 0.857 | [0.819, 0.892] | 22.4 | 0.209 | 0.837 |
| `FastDetectGPT_q3b` | SOTA Baseline | +1 | 0.571 | [0.513, 0.627] | 15.9 | 0.159 | 0.340 |
| `FastDetectGPT_olmo1b` | SOTA Baseline | +1 | 0.609 | [0.550, 0.666] | 29.4 | 0.269 | 0.347 |
| `DivEye_q3b` | SOTA Baseline | +1 | 0.610 | [0.553, 0.666] | 2.0 | 0.017 | 0.254 |
| `DivEye_olmo1b` | SOTA Baseline | +1 | 0.567 | [0.508, 0.624] | 9.5 | 0.085 | 0.228 |
| `LAPD_q3b` | SOTA Baseline | +1 | 0.837 | [0.796, 0.876] | 2.0 | 0.012 | 0.862 |
| `LAPD_olmo1b` | SOTA Baseline | +1 | 0.891 | [0.858, 0.923] | 20.9 | 0.112 | 0.941 |
| `IRM_q3b` | SOTA Baseline | +1 | 0.768 | [0.722, 0.812] | 2.5 | 0.012 | 0.758 |
| `IRM_olmo1b` | SOTA Baseline | +1 | 0.862 | [0.824, 0.898] | 18.9 | 0.097 | 0.867 |
| `Lastde_q3b` | SOTA Baseline | +1 | 0.679 | [0.625, 0.732] | 1.0 | 0.010 | 0.423 |
| `Lastde_olmo1b` | SOTA Baseline | +1 | 0.630 | [0.573, 0.686] | 11.4 | 0.104 | 0.355 |
| `LEF_q3b` | SOTA Baseline | -1 | 0.583 | [0.526, 0.639] | 1.5 | 0.012 | 0.978 |
| `LEF_olmo1b` | SOTA Baseline | -1 | 0.644 | [0.589, 0.698] | 3.0 | 0.017 | 0.980 |
| `PPL_q3b` | Baseline | +1 | 0.714 | [0.664, 0.765] | 0.5 | 0.002 | 0.550 |
| `PPL_olmo1b` | Baseline | +1 | 0.664 | [0.609, 0.719] | 13.4 | 0.112 | 0.449 |
| `JNorm_q3b` | Control | +1 | 0.640 | [0.584, 0.694] | 0.5 | 0.002 | 0.631 |
| `JNorm_olmo1b` | Control | +1 | 0.732 | [0.682, 0.779] | 4.5 | 0.025 | 0.747 |
| `PHD_q3b` | Geometric Baseline | +1 | 0.525 | [0.468, 0.582] | 0.0 | 0.000 | 0.893 |
| `PHD_olmo1b` | Geometric Baseline | +1 | 0.512 | [0.455, 0.569] | 0.5 | 0.005 | 0.807 |

### Table 2: Paired DeLong Tests (Holm-Bonferroni Adjusted)

| Signal | Comparator | AUROC 1 | AUROC 2 | Delta AUROC | DeLong z | Raw p | Holm-Adj p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S_C3a_doc_ks_lift` | `S_C3a_shuf_null` | 0.630 | 0.637 | -0.007 | -0.18 | 0.8560 | 1.0000 |
| `S_C3a_doc_ks_lift` | `K_S_shuf_null` | 0.630 | 0.659 | -0.029 | -0.81 | 0.4204 | 1.0000 |
| `S_C3a_doc_ks_lift` | `K_U_h_L_logit_cov` | 0.630 | 0.568 | +0.062 | 2.11 | 0.0348 | 0.3136 |
| `S_C3a_doc_ks_lift` | `K_U_h_ell_J_eq_I` | 0.630 | 0.563 | +0.068 | 1.47 | 0.1425 | 0.8550 |
| `S_C3a_doc_ks_lift` | `H_space_procrustes` | 0.630 | 0.713 | -0.083 | -2.35 | 0.0187 | 0.2059 |
| `S_C1_orth` | `S_C1_rshuf` | 0.717 | 0.637 | +0.080 | 2.77 | 0.0055 | 0.0663 |
| `S_C1_orth` | `K_U_h_L_logit_cov` | 0.717 | 0.568 | +0.149 | 5.04 | 4.68e-07 | 7.95e-06 |
| `S_C1_orth` | `K_U_h_ell_J_eq_I` | 0.717 | 0.563 | +0.154 | 3.67 | 0.0002 | 0.0037 |
| `S_C1_orth` | `H_space_procrustes` | 0.717 | 0.713 | +0.004 | 0.21 | 0.8368 | 1.0000 |
| `S_C1_whitened` | `S_C1_orth` | 0.722 | 0.717 | +0.005 | 1.91 | 0.0558 | 0.4462 |
| `S_C3a_doc_ks_lift` | `Binoculars_q3b` | 0.630 | 0.633 | -0.003 | -0.08 | 0.9381 | 1.0000 |
| `S_C3a_doc_ks_lift` | `Binoculars_olmo1b` | 0.630 | 0.857 | -0.226 | -7.90 | 2.73e-15 | 5.46e-14 |
| `S_C3a_doc_ks_lift` | `FastDetectGPT_q3b` | 0.630 | 0.571 | +0.059 | 1.67 | 0.0958 | 0.6707 |
| `S_C3a_doc_ks_lift` | `DivEye_q3b` | 0.630 | 0.610 | +0.021 | 0.61 | 0.5408 | 1.0000 |
| `S_C3a_doc_ks_lift` | `LAPD_q3b` | 0.630 | 0.837 | -0.207 | -6.19 | 5.87e-10 | 1.12e-08 |
| `S_C1_orth` | `Binoculars_q3b` | 0.717 | 0.633 | +0.084 | 2.33 | 0.0197 | 0.2059 |
| `S_C1_orth` | `Binoculars_olmo1b` | 0.717 | 0.857 | -0.140 | -5.33 | 9.56e-08 | 1.72e-06 |
| `S_C1_orth` | `FastDetectGPT_q3b` | 0.717 | 0.571 | +0.146 | 3.99 | 6.62e-05 | 0.0011 |
| `S_C1_orth` | `DivEye_q3b` | 0.717 | 0.610 | +0.107 | 3.34 | 0.0008 | 0.0107 |
| `S_C1_orth` | `LAPD_q3b` | 0.717 | 0.837 | -0.120 | -3.49 | 0.0005 | 0.0068 |

### Table 3: Cubic-Spline Residualization and Nested Logistic LRT

| Method | Full-Gate Resid AUROC (95 pct CI) | Full-Gate LRT chi2 | Full-Gate LRT p | Iso-PPL Raw AUROC | Iso-PPL Resid AUROC (95 pct CI) | Iso-PPL LRT chi2 | Iso-PPL LRT p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `S_C3a_doc_ks_lift` | 0.520 [0.463, 0.576] | 0.97 | 0.3246 | 0.669 | 0.550 [0.450, 0.650] | 0.06 | 0.8037 |
| `S_C3a_vs_hL` | 0.505 [0.449, 0.562] | 0.53 | 0.4686 | 0.538 | 0.535 [0.434, 0.637] | 0.13 | 0.7184 |
| `S_C1_orth` | 0.475 [0.419, 0.532] | 3.66 | 0.0558 | 0.700 | 0.432 [0.334, 0.532] | 0.43 | 0.5110 |
| `S_C1_whitened` | 0.463 [0.406, 0.519] | 3.90 | 0.0482 | 0.714 | 0.439 [0.338, 0.540] | 0.04 | 0.8409 |
| `S_C1_single_tok` | 0.472 [0.417, 0.528] | 3.51 | 0.0609 | 0.688 | 0.421 [0.323, 0.523] | 0.57 | 0.4490 |
| `S_C1_unproj` | 0.491 [0.434, 0.547] | 7.35 | 0.0067 | 0.644 | 0.466 [0.367, 0.566] | 0.00 | 0.9965 |
| `S_C3b_local_gram` | 0.568 [0.511, 0.625] | 2.55 | 0.1106 | 0.920 | 0.790 [0.707, 0.863] | 10.97 | 0.0009 |
| `K_U_h_L_logit_cov` | 0.466 [0.409, 0.523] | 2.47 | 0.1157 | 0.578 | 0.556 [0.452, 0.652] | 0.28 | 0.5957 |
| `K_U_h_ell_J_eq_I` | 0.581 [0.525, 0.638] | 6.86 | 0.0088 | 0.588 | 0.543 [0.442, 0.644] | 2.59 | 0.1074 |
| `H_space_procrustes` | 0.486 [0.429, 0.542] | 0.74 | 0.3887 | 0.802 | 0.474 [0.373, 0.574] | 0.76 | 0.3820 |
| `S_C1_rshuf` | 0.481 [0.424, 0.538] | 1.52 | 0.2183 | 0.504 | 0.410 [0.312, 0.509] | 0.00 | 0.9803 |
| `K_S_shuf_null` | 0.586 [0.529, 0.642] | 8.19 | 0.0042 | 0.757 | 0.663 [0.570, 0.754] | 5.35 | 0.0207 |
| `S_C3a_shuf_null` | 0.544 [0.487, 0.601] | 7.83 | 0.0051 | 0.767 | 0.600 [0.500, 0.696] | 5.08 | 0.0242 |

### Table 4: Native 1 pct FPR Threshold Transfer (ESL Fairness) and Per-Stratum AI AUROC

| Method | Native FPR (pct) | ESL FPR (pct) | K5 ESL Cap (le 3 pct) | Clean AI vs All | Clean AI vs ESL | Paraphrase AI vs All | Paraphrase AI vs ESL | Frontier Chat vs All | Frontier Chat vs ESL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `S_C3a_doc_ks_lift` | 0.8 | 0.0 | PASS | 0.765 | 0.881 | 0.539 | 0.691 | 0.587 | 0.731 |
| `S_C3a_vs_hL` | 0.8 | 0.0 | PASS | 0.620 | 0.620 | 0.618 | 0.617 | 0.499 | 0.499 |
| `S_C1_orth` | 0.8 | 0.0 | PASS | 0.814 | 0.885 | 0.692 | 0.814 | 0.646 | 0.767 |
| `S_C1_whitened` | 0.8 | 0.0 | PASS | 0.828 | 0.904 | 0.691 | 0.827 | 0.648 | 0.785 |
| `S_C1_single_tok` | 0.8 | 0.0 | PASS | 0.814 | 0.881 | 0.690 | 0.808 | 0.638 | 0.754 |
| `S_C1_unproj` | 3.0 | 0.0 | PASS | 0.914 | 0.970 | 0.626 | 0.744 | 0.614 | 0.742 |
| `S_C3b_local_gram` | 1.5 | 0.0 | PASS | 0.273 | 0.426 | 0.654 | 0.822 | 0.771 | 0.927 |
| `K_S_raw_cka` | 3.8 | 0.0 | PASS | 0.744 | 0.857 | 0.495 | 0.653 | 0.391 | 0.533 |
| `K_U_h_L_logit_cov` | 3.0 | 0.0 | PASS | 0.739 | 0.836 | 0.571 | 0.710 | 0.395 | 0.529 |
| `K_U_h_ell_J_eq_I` | 0.0 | 1.5 | PASS | 0.354 | 0.290 | 0.551 | 0.460 | 0.784 | 0.743 |
| `H_space_procrustes` | 0.0 | 0.0 | PASS | 0.810 | 0.934 | 0.700 | 0.847 | 0.629 | 0.825 |
| `S_C1_rshuf` | 0.0 | 0.0 | PASS | 0.766 | 0.760 | 0.547 | 0.539 | 0.597 | 0.586 |
| `K_S_shuf_null` | 0.8 | 0.0 | PASS | 0.726 | 0.812 | 0.608 | 0.715 | 0.643 | 0.743 |
| `S_C3a_shuf_null` | 0.8 | 0.0 | PASS | 0.669 | 0.777 | 0.637 | 0.739 | 0.606 | 0.724 |
| `Binoculars_q3b` | 3.0 | 0.0 | PASS | 0.945 | 0.966 | 0.452 | 0.416 | 0.502 | 0.483 |
| `Binoculars_olmo1b` | 0.8 | 0.0 | PASS | 0.983 | 0.998 | 0.780 | 0.886 | 0.807 | 0.889 |
| `FastDetectGPT_q3b` | 3.8 | 1.5 | PASS | 0.941 | 0.954 | 0.391 | 0.385 | 0.381 | 0.378 |
| `FastDetectGPT_olmo1b` | 4.5 | 0.0 | PASS | 0.986 | 0.993 | 0.402 | 0.406 | 0.439 | 0.450 |
| `DivEye_q3b` | 8.3 | 1.5 | PASS | 0.965 | 0.990 | 0.373 | 0.318 | 0.492 | 0.444 |
| `DivEye_olmo1b` | 3.0 | 0.0 | PASS | 0.971 | 0.977 | 0.345 | 0.290 | 0.385 | 0.305 |
| `LAPD_q3b` | 0.8 | 0.0 | PASS | 0.814 | 0.832 | 0.812 | 0.838 | 0.885 | 0.909 |
| `LAPD_olmo1b` | 0.0 | 0.0 | PASS | 0.846 | 0.914 | 0.890 | 0.957 | 0.938 | 0.976 |
| `IRM_q3b` | 0.8 | 0.0 | PASS | 0.847 | 0.900 | 0.628 | 0.667 | 0.830 | 0.879 |
| `IRM_olmo1b` | 0.0 | 0.0 | PASS | 0.841 | 0.879 | 0.843 | 0.886 | 0.903 | 0.930 |
| `Lastde_q3b` | 4.5 | 0.0 | PASS | 0.967 | 0.995 | 0.455 | 0.471 | 0.614 | 0.652 |
| `Lastde_olmo1b` | 3.0 | 0.0 | PASS | 0.977 | 0.990 | 0.400 | 0.395 | 0.512 | 0.514 |
| `LEF_q3b` | 3.0 | 0.0 | PASS | 0.242 | 0.378 | 0.791 | 0.958 | 0.716 | 0.959 |
| `LEF_olmo1b` | 2.3 | 0.0 | PASS | 0.342 | 0.575 | 0.818 | 0.987 | 0.772 | 0.986 |
| `PPL_q3b` | 3.0 | 0.0 | PASS | 0.962 | 0.995 | 0.519 | 0.589 | 0.662 | 0.740 |
| `PPL_olmo1b` | 3.0 | 0.0 | PASS | 0.975 | 0.992 | 0.447 | 0.479 | 0.571 | 0.617 |
| `JNorm_q3b` | 0.8 | 0.0 | PASS | 0.636 | 0.670 | 0.696 | 0.757 | 0.587 | 0.658 |
| `JNorm_olmo1b` | 0.0 | 0.0 | PASS | 0.750 | 0.806 | 0.719 | 0.789 | 0.728 | 0.808 |
| `PHD_q3b` | 1.5 | 0.0 | PASS | 0.184 | 0.346 | 0.620 | 0.803 | 0.772 | 0.958 |
| `PHD_olmo1b` | 2.3 | 0.0 | PASS | 0.204 | 0.303 | 0.590 | 0.706 | 0.744 | 0.876 |
