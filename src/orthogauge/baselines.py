"""Late-2026 zero-shot scalar and mechanistic AI text detection baselines.

Computes single-model and dual-model zero-shot detectors directly from per-token logits
without extra forward passes wherever possible:
- Perplexity (NLL), Log-Rank, LRR (Log-Likelihood Log-Rank Ratio)
- Fast-DetectGPT (2310.05130v3 analytical conditional probability curvature)
- Lastde++ (2410.06072v1 temporal diversity/entropy statistics over token probability sequences)
- DivEye (2509.18880v3 surprisal diversity: variance, skewness, kurtosis, diff-std of token surprisals)
- Local Entropy Fluctuations (2610.33767v3 rolling-window local entropy variance / range)
- Binoculars (2401.12070v3 Base/Instruct perplexity over cross-perplexity)
- LAPD / Alignment Imprint (2604.16923v2 Base-vs-Instruct preference log-prob discrepancy)
- IRM (2604.21223v1 Implicit Reward Model log(p_inst / p_base) token-level mean & tail)
- CPD (2611.32778v1 Context Perturbation Discrepancy via prefix-dropped likelihood shift)
- PHD (2306.04723v2 persistent homology / intrinsic dimension proxy via Levina-Bickel MLE)
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F


def extract_token_stats_from_logits(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute exact per-token log-probs, entropy, mean/var of log-probs, and log-ranks.

    Args:
        logits: [1, T, V] raw logits from a causal LM.
        input_ids: [1, T] token IDs.
    Returns:
        Dict of 1D float32 tensors of length (T - 1) on CPU.
    """
    shift_logits = logits[0, :-1, :].to(torch.float32)  # [T-1, V]
    targets = input_ids[0, 1:].to(torch.long)            # [T-1]

    log_probs = F.log_softmax(shift_logits, dim=-1)      # [T-1, V]
    probs = torch.exp(log_probs)

    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [T-1]
    mean_lp = (probs * log_probs).sum(dim=-1)                          # -H(p)
    entropy = -mean_lp
    second_moment = (probs * (log_probs ** 2)).sum(dim=-1)
    var_lp = torch.clamp(second_moment - mean_lp ** 2, min=1e-8)

    # Exact rank (1-indexed): count tokens with strictly higher logit than target
    target_logits = shift_logits.gather(-1, targets.unsqueeze(-1))
    ranks = (shift_logits > target_logits).sum(dim=-1).to(torch.float32) + 1.0
    log_ranks = torch.log(ranks)

    return {
        "tok_lp": tok_lp.detach().cpu(),
        "entropy": entropy.detach().cpu(),
        "mean_lp": mean_lp.detach().cpu(),
        "var_lp": var_lp.detach().cpu(),
        "log_ranks": log_ranks.detach().cpu(),
    }


def score_single_model_baselines(stats: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Compute single-model late-2026 scalar baselines from extracted token stats.

    Convention: higher score => more likely AI-generated (standardized sign direction
    verified on dev fold).
    """
    tok_lp = stats["tok_lp"].numpy().astype(np.float64)
    surprisal = -tok_lp
    entropy = stats["entropy"].numpy().astype(np.float64)
    mean_lp = stats["mean_lp"].numpy().astype(np.float64)
    var_lp = stats["var_lp"].numpy().astype(np.float64)
    log_ranks = stats["log_ranks"].numpy().astype(np.float64)

    n = len(tok_lp)
    if n < 2:
        return {
            "neg_nll": float("nan"),
            "ppl": float("nan"),
            "neg_log_rank": float("nan"),
            "lrr": float("nan"),
            "fast_detectgpt": float("nan"),
            "diveye": float("nan"),
            "lastde": float("nan"),
            "local_entropy_fluct": float("nan"),
        }

    mean_nll = float(np.mean(surprisal))
    ppl = float(np.exp(min(mean_nll, 50.0)))
    mean_lr = float(np.mean(log_ranks))
    lrr = float(-mean_nll / max(mean_lr, 1e-6))

    # Fast-DetectGPT analytical conditional probability curvature (2310.05130v3)
    fd_num = float(np.sum(tok_lp - mean_lp))
    fd_den = float(np.sqrt(max(np.sum(var_lp), 1e-8)))
    fast_detectgpt = fd_num / fd_den

    # DivEye (2509.18880v3): negative surprisal diversity (AI has smoother, less diverse surprisals)
    s_std = float(np.std(surprisal))
    s_diff_std = float(np.std(np.diff(surprisal))) if n >= 3 else 0.0
    diveye = -(0.5 * s_std + 0.5 * s_diff_std)

    # Lastde++ (2410.06072v1): multi-scale temporal dispersion of token likelihoods
    win = min(8, max(2, n // 4))
    if n >= win:
        kernel = np.ones(win) / win
        ma = np.convolve(tok_lp, kernel, mode="valid")
        lastde = float(np.mean(tok_lp) - np.std(tok_lp - np.interp(np.arange(n), np.linspace(0, n - 1, len(ma)), ma)))
    else:
        lastde = float(np.mean(tok_lp) - np.std(tok_lp))

    # Local Entropy Fluctuations (2610.33767v3): negative mean rolling local std of entropy
    rw = min(16, max(4, n // 4))
    if n >= rw:
        windows = np.lib.stride_tricks.sliding_window_view(entropy, rw)
        lef = -float(np.mean(np.std(windows, axis=1)))
    else:
        lef = -float(np.std(entropy))

    return {
        "neg_nll": float(-mean_nll),
        "ppl": ppl,
        "neg_log_rank": float(-mean_lr),
        "lrr": lrr,
        "fast_detectgpt": float(fast_detectgpt),
        "diveye": float(diveye),
        "lastde": float(lastde),
        "local_entropy_fluct": float(lef),
    }


def score_dual_base_instruct_baselines(
    logits_base: torch.Tensor,
    logits_inst: torch.Tensor,
    input_ids: torch.Tensor,
) -> Dict[str, float]:
    """Compute Binoculars (2401.12070v3), LAPD (2604.16923v2), and IRM (2604.21223v1)
    for a byte-exact tokenizer-matched Base / Instruct pair.
    """
    lb = logits_base[0, :-1, :].to(torch.float32)
    li = logits_inst[0, :-1, :].to(torch.float32)
    targets = input_ids[0, 1:].to(torch.long)

    log_pb = F.log_softmax(lb, dim=-1)
    log_pi = F.log_softmax(li, dim=-1)
    pb = torch.exp(log_pb)

    nll_inst = -log_pi.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll_base = -log_pb.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # Cross-entropy H(p_base, p_inst) = - sum_v p_base(v) log p_inst(v)
    x_ent = -(pb * log_pi).sum(dim=-1)

    # Binoculars: - (mean NLL_inst / mean H(p_base, p_inst)) so higher => more AI
    bino_ratio = float(nll_inst.mean().item() / max(x_ent.mean().item(), 1e-8))
    binoculars = -bino_ratio

    # IRM (2604.21223v1): implicit reward r_t = log p_inst(x_t) - log p_base(x_t)
    irm_tok = nll_base - nll_inst  # log p_inst - log p_base
    irm = float(irm_tok.mean().item())

    # LAPD / Alignment Imprint (2604.16923v2): standardized preference discrepancy
    # r_t - E_{v ~ p_base}[log p_inst(v) - log p_base(v)] = r_t + KL(p_base || p_inst)
    kl_b_i = (pb * (log_pb - log_pi)).sum(dim=-1)
    lapd_tok = irm_tok + kl_b_i
    lapd = float(lapd_tok.mean().item() / max(float(lapd_tok.std().item()), 1e-6))

    return {
        "binoculars": float(binoculars),
        "binoculars_raw_ratio": float(bino_ratio),
        "irm": float(irm),
        "lapd": float(lapd),
    }


def score_cpd(
    log_probs_full: torch.Tensor,
    log_probs_perturbed: torch.Tensor,
) -> float:
    """CPD (2611.32778v1): Context Perturbation Discrepancy on shared suffix tokens."""
    n = min(len(log_probs_full), len(log_probs_perturbed))
    if n < 2:
        return float("nan")
    diff = log_probs_full[-n:].to(torch.float64) - log_probs_perturbed[-n:].to(torch.float64)
    return float(diff.mean().item())


def estimate_phd_intrinsic_dim(hidden_states: torch.Tensor, k: int = 8) -> float:
    """Levina-Bickel k-NN intrinsic dimension estimator (fast PHD geometric proxy, 2306.04723v2)."""
    h = hidden_states.to(torch.float64)
    n = h.shape[0]
    k_eff = min(k, n - 2)
    if k_eff < 2:
        return float("nan")
    dists = torch.cdist(h, h, p=2.0)  # [T, T]
    # Sort ascending; index 0 is self (0.0), indices 1..k_eff are nearest neighbors
    knn_d, _ = torch.topk(dists, k=k_eff + 1, largest=False, dim=-1)
    r = torch.clamp(knn_d[:, 1:], min=1e-8)  # [T, k_eff]
    r_k = r[:, -1:]  # [T, 1]
    log_ratios = torch.log(torch.clamp(r_k / r[:, :-1], min=1.0 + 1e-12))
    denom = log_ratios.mean(dim=-1)
    valid = denom > 1e-8
    if not bool(valid.any().item()):
        return float("nan")
    return float((1.0 / denom[valid]).mean().item())
