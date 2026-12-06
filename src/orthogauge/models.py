"""Pinned model registry, loader guards (P1-3), and effective readout folding (App. R Eqs. S1-S2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo_id: str
    revision: str
    d_model: int
    num_layers: int
    norm_type: str  # "rmsnorm" or "layernorm"
    layer_53: int
    layer_87: int
    weights_format: str = "safetensors"  # "safetensors" or "bin"
    force_use_cache_false: bool = False
    ignore_patterns: Tuple[str, ...] = ()
    dtype: torch.dtype = torch.bfloat16


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen25_7b": ModelSpec(
        key="qwen25_7b",
        repo_id="Qwen/Qwen2.5-7B",
        revision="d149729398750b98c0af14eb82c78cfe92750796",
        d_model=3584,
        num_layers=28,
        norm_type="rmsnorm",
        layer_53=15,
        layer_87=24,
    ),
    "qwen25_7b_inst": ModelSpec(
        key="qwen25_7b_inst",
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        d_model=3584,
        num_layers=28,
        norm_type="rmsnorm",
        layer_53=15,
        layer_87=24,
    ),
    "olmo2_7b": ModelSpec(
        key="olmo2_7b",
        repo_id="allenai/OLMo-2-1124-7B",
        revision="7df9a82518afdecae4e8c026b27adccc8c1f0032",
        d_model=4096,
        num_layers=32,
        norm_type="rmsnorm",
        layer_53=17,
        layer_87=28,
    ),
    "olmo2_7b_inst": ModelSpec(
        key="olmo2_7b_inst",
        repo_id="allenai/OLMo-2-1124-7B-Instruct",
        revision="470b1fba1ae01581f270116362ee4aa1b97f4c84",
        d_model=4096,
        num_layers=32,
        norm_type="rmsnorm",
        layer_53=17,
        layer_87=28,
        force_use_cache_false=True,
    ),
    "olmo2_7b_sft": ModelSpec(
        key="olmo2_7b_sft",
        repo_id="allenai/OLMo-2-1124-7B-SFT",
        revision="1de02c0175118a9de5854aec80a1f970e701e928",
        d_model=4096,
        num_layers=32,
        norm_type="rmsnorm",
        layer_53=17,
        layer_87=28,
        weights_format="bin",
    ),
    "olmo2_7b_dpo": ModelSpec(
        key="olmo2_7b_dpo",
        repo_id="allenai/OLMo-2-1124-7B-DPO",
        revision="e34ea60adff2e575f4fe7569eaffd1b28509b6fd",
        d_model=4096,
        num_layers=32,
        norm_type="rmsnorm",
        layer_53=17,
        layer_87=28,
        weights_format="bin",
    ),
    "mistral_7b": ModelSpec(
        key="mistral_7b",
        repo_id="mistralai/Mistral-7B-v0.3",
        revision="caa1feb0e54d415e2df31207e5f4e273e33509b1",
        d_model=4096,
        num_layers=32,
        norm_type="rmsnorm",
        layer_53=17,
        layer_87=28,
        ignore_patterns=("consolidated.safetensors",),
    ),
    "mistral_7b_inst": ModelSpec(
        key="mistral_7b_inst",
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        revision="c170c708c41dac9275d15a8fff4eca08d52bab71",
        d_model=4096,
        num_layers=32,
        norm_type="rmsnorm",
        layer_53=17,
        layer_87=28,
        ignore_patterns=("consolidated.safetensors",),
    ),
    "falcon_7b": ModelSpec(
        key="falcon_7b",
        repo_id="tiiuae/falcon-7b",
        revision="ec89142b67d748a1865ea4451372db8313ada0d8",
        d_model=4544,
        num_layers=32,
        norm_type="layernorm",
        layer_53=17,
        layer_87=28,
    ),
    "falcon_7b_inst": ModelSpec(
        key="falcon_7b_inst",
        repo_id="tiiuae/falcon-7b-instruct",
        revision="8782b5c5d8c9290412416618f36a133653e85285",
        d_model=4544,
        num_layers=32,
        norm_type="layernorm",
        layer_53=17,
        layer_87=28,
    ),
    "smollm2_1p7b": ModelSpec(
        key="smollm2_1p7b",
        repo_id="HuggingFaceTB/SmolLM2-1.7B",
        revision="effd688a12921b4cc83e3312b6feb579f70f9c71",
        d_model=2048,
        num_layers=24,
        norm_type="rmsnorm",
        layer_53=12,
        layer_87=20,
    ),
    "smollm2_1p7b_inst": ModelSpec(
        key="smollm2_1p7b_inst",
        repo_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        revision="31b70e2e869a7173562077fd711b654946d38674",
        d_model=2048,
        num_layers=24,
        norm_type="rmsnorm",
        layer_53=12,
        layer_87=20,
    ),
    "qwen25_3b": ModelSpec(
        key="qwen25_3b",
        repo_id="Qwen/Qwen2.5-3B",
        revision="3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
        d_model=2048,
        num_layers=36,
        norm_type="rmsnorm",
        layer_53=19,
        layer_87=31,
    ),
    "qwen25_3b_inst": ModelSpec(
        key="qwen25_3b_inst",
        repo_id="Qwen/Qwen2.5-3B-Instruct",
        revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
        d_model=2048,
        num_layers=36,
        norm_type="rmsnorm",
        layer_53=19,
        layer_87=31,
    ),
    "olmo2_1b": ModelSpec(
        key="olmo2_1b",
        repo_id="allenai/OLMo-2-0425-1B",
        revision="a1847dff35000b4271fa70afc5db10fd29fedbdf",
        d_model=2048,
        num_layers=16,
        norm_type="rmsnorm",
        layer_53=8,
        layer_87=13,
    ),
    "olmo2_1b_inst": ModelSpec(
        key="olmo2_1b_inst",
        repo_id="allenai/OLMo-2-0425-1B-Instruct",
        revision="48d788eca847d4d7548f375ad03d3c9312f6139e",
        d_model=2048,
        num_layers=16,
        norm_type="rmsnorm",
        layer_53=8,
        layer_87=13,
        force_use_cache_false=True,
    ),
    "deepseek_r1_distill_qwen7b": ModelSpec(
        key="deepseek_r1_distill_qwen7b",
        repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        revision="916b56a44061fd5cd7d6a8fb632557ed4f724f60",
        d_model=3584,
        num_layers=28,
        norm_type="rmsnorm",
        layer_53=15,
        layer_87=24,
    ),
}


def check_torch_version_for_bin_weights(spec: ModelSpec) -> None:
    """Enforce P1-3 guard: OLMo-2-SFT/DPO host only .bin weights requiring torch>=2.6."""
    if spec.weights_format != "bin":
        return
    parts = torch.__version__.split("+")[0].split(".")
    major, minor = int(parts[0]), int(parts[1])
    if (major, minor) < (2, 6):
        raise RuntimeError(
            f"Model {spec.repo_id} uses .bin weights and requires torch>=2.6 "
            f"(CVE-2025-32434 check), found torch=={torch.__version__}"
        )


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the transformer decoder block list for Qwen2, OLMo2, Mistral, Llama, or Falcon."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(f"Unsupported model architecture for decoder layers: {type(model)}")


def get_final_norm(model: nn.Module) -> nn.Module:
    """Return the final normalization module applied before lm_head."""
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f
    if hasattr(model, "norm"):
        return model.norm
    raise AttributeError(f"Unsupported model architecture for final norm: {type(model)}")


def get_lm_head_weight(model: nn.Module) -> torch.Tensor:
    """Return unembedding matrix W_U of shape [vocab_size, d_model]."""
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    if hasattr(model, "get_output_embeddings"):
        emb = model.get_output_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight
    raise AttributeError(f"Cannot locate lm_head weight on {type(model)}")


def compute_effective_readout_vectors(
    w_u: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_type: str = "rmsnorm",
    token_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fold final normalization into unembedding rows: u_t = P(g * w_t) (App. R Eqs. S1-S2).

    Args:
        w_u: Unembedding matrix [V, d] (or already sliced [K, d]).
        norm_weight: Final norm scale vector g of shape [d].
        norm_type: "rmsnorm" (P = I) or "layernorm" (P = I - (1/d) 1 1^T).
        token_ids: Optional 1D tensor of token IDs to slice before folding.
    Returns:
        Effective readout vectors U of shape [K, d] in float32 (or float64 if input is float64).
    """
    compute_dtype = torch.float64 if w_u.dtype == torch.float64 else torch.float32
    rows = w_u[token_ids] if token_ids is not None else w_u
    rows = rows.to(dtype=compute_dtype)
    g = norm_weight.to(device=rows.device, dtype=compute_dtype)
    u = rows * g.unsqueeze(0)
    nt = norm_type.lower()
    if nt == "layernorm":
        u = u - u.mean(dim=-1, keepdim=True)
    elif nt != "rmsnorm":
        raise ValueError(f"Unknown norm_type={norm_type!r}; expected 'rmsnorm' or 'layernorm'")
    return u


def load_observer_model(
    spec_key: str,
    *,
    device: str | torch.device = "cuda",
    attn_implementation: Optional[str] = None,
    cache_dir: Optional[str] = None,
    dtype_override: Optional[torch.dtype] = None,
) -> Tuple[Any, Any, ModelSpec]:
    """Load a pinned observer model and fast tokenizer with all P1-3 loader guards."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODEL_REGISTRY[spec_key]
    check_torch_version_for_bin_weights(spec)

    local_path: str = spec.repo_id
    load_kwargs: dict[str, Any] = {
        "revision": spec.revision,
        "torch_dtype": dtype_override if dtype_override is not None else spec.dtype,
        "low_cpu_mem_usage": True,
    }
    if cache_dir is not None:
        load_kwargs["cache_dir"] = cache_dir
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation

    if spec.ignore_patterns:
        local_path = snapshot_download(
            repo_id=spec.repo_id,
            revision=spec.revision,
            ignore_patterns=list(spec.ignore_patterns),
            cache_dir=cache_dir,
        )
        load_kwargs.pop("revision", None)

    tokenizer = AutoTokenizer.from_pretrained(
        local_path,
        revision=None if spec.ignore_patterns else spec.revision,
        use_fast=True,
        cache_dir=cache_dir,
    )
    model = AutoModelForCausalLM.from_pretrained(local_path, **load_kwargs)
    if spec.force_use_cache_false and hasattr(model, "config"):
        model.config.use_cache = False
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    return model, tokenizer, spec
