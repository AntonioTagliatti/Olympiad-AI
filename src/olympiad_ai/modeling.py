"""Model, tokenizer, quantization and LoRA helpers shared by all GPU stages.

Heavy imports (torch / transformers / peft) are done inside functions so the
pure-Python parts of the package can be imported and tested without them.
"""

from __future__ import annotations

import inspect
import logging
import random
from typing import Any

log = logging.getLogger(__name__)


def set_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inference_dtype():
    import torch

    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def load_tokenizer(name_or_path: str, padding_side: str = "right", fallback: str | None = None):
    """Load a tokenizer, falling back to ``fallback`` (usually the base model id)
    and to the slow tokenizer if the fast one fails. Ensures a pad token."""
    from transformers import AutoTokenizer

    errors = []
    for candidate in [c for c in (name_or_path, fallback) if c]:
        for use_fast in (True, False):
            try:
                tok = AutoTokenizer.from_pretrained(candidate, use_fast=use_fast, trust_remote_code=True)
                break
            except Exception as err:  # noqa: BLE001 - report all attempts below
                errors.append(f"{candidate} (fast={use_fast}): {err}")
        else:
            continue
        break
    else:
        raise ValueError("Could not load a tokenizer:\n" + "\n".join(errors))

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


# ---------------------------------------------------------------------------
# Quantization / LoRA
# ---------------------------------------------------------------------------
def bnb_config(quant: dict):
    """BitsAndBytes 4-bit (QLoRA) config, or ``None`` if ``quant.enabled`` is false."""
    if not quant or not quant.get("enabled", True):
        return None
    import torch
    from transformers import BitsAndBytesConfig

    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    name = quant.get("bnb_4bit_compute_dtype", "bfloat16")
    if name not in dtypes:
        raise ValueError(f"Unsupported compute dtype: {name}")
    return BitsAndBytesConfig(
        load_in_4bit=quant.get("load_in_4bit", True),
        bnb_4bit_quant_type=quant.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=quant.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=dtypes[name],
    )


def lora_config(lora: dict):
    from peft import LoraConfig

    return LoraConfig(
        r=lora["r"],
        lora_alpha=lora["lora_alpha"],
        lora_dropout=lora["lora_dropout"],
        bias=lora.get("bias", "none"),
        task_type=lora.get("task_type", "CAUSAL_LM"),
        target_modules=lora["target_modules"],
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _from_pretrained(path: str, **kwargs):
    """``AutoModelForCausalLM.from_pretrained`` that tolerates transformers
    versions that still expect ``torch_dtype`` instead of ``dtype``, and
    retries once with ``ignore_mismatched_sizes`` for checkpoints whose
    embedding matrix was resized during SFT."""
    from transformers import AutoModelForCausalLM

    def load(kw):
        try:
            return AutoModelForCausalLM.from_pretrained(path, **kw)
        except TypeError as err:
            if "dtype" in kw and "unexpected keyword" in str(err).lower():
                kw = dict(kw)
                kw["torch_dtype"] = kw.pop("dtype")
                return AutoModelForCausalLM.from_pretrained(path, **kw)
            raise

    try:
        return load(kwargs)
    except RuntimeError as err:
        if "mismatched" not in str(err).lower():
            raise
        log.warning("Shape mismatch loading %s; retrying with ignore_mismatched_sizes=True", path)
        return load({**kwargs, "ignore_mismatched_sizes": True})


def load_model_for_training(path: str, quant: dict):
    """Load a causal LM for SFT/GRPO: optional 4-bit quantization + k-bit prep."""
    import torch

    qcfg = bnb_config(quant)
    kwargs: dict[str, Any] = {"trust_remote_code": True, "device_map": "auto", "attn_implementation": "sdpa"}
    if qcfg is not None:
        kwargs["quantization_config"] = qcfg
    kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model = _from_pretrained(path, **kwargs)
    if qcfg is not None:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    return model


def load_model_for_inference(path: str, tokenizer_fallback: str | None = None, padding_side: str = "left"):
    """Load ``(tokenizer, model)`` for generation.

    Works for full checkpoints, Hugging Face ids, and LoRA adapter folders
    (loaded with ``AutoPeftModelForCausalLM`` when peft is installed).
    """
    tok = load_tokenizer(path, padding_side=padding_side, fallback=tokenizer_fallback)
    kwargs = {"device_map": "auto", "dtype": inference_dtype(), "trust_remote_code": True}

    model = None
    try:
        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(path, **kwargs)
    except Exception as err:  # noqa: BLE001 - not an adapter folder, or peft missing
        log.info("Not loaded as a PEFT adapter (%s); using AutoModelForCausalLM", type(err).__name__)
    if model is None:
        model = _from_pretrained(path, **kwargs)

    rows = model.get_input_embeddings().weight.shape[0]
    if rows != len(tok):
        log.warning("Resizing token embeddings %d -> %d to match tokenizer", rows, len(tok))
        model.resize_token_embeddings(len(tok))
    model.eval()
    return tok, model


def align_pad_token(model, tok) -> None:
    """Keep pad ids consistent and resize embeddings only when needed."""
    model.config.pad_token_id = tok.pad_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tok.pad_token_id
    if model.get_input_embeddings().weight.shape[0] != len(tok):
        model.resize_token_embeddings(len(tok))


# ---------------------------------------------------------------------------
# Version-tolerant TRL config construction
# ---------------------------------------------------------------------------
def build_trl_config(config_cls, kwargs: dict, aliases: dict[str, str] | None = None):
    """Instantiate a TRL ``*Config`` keeping only arguments the installed
    version accepts. ``aliases`` maps new names to legacy ones
    (e.g. ``{"max_length": "max_seq_length"}``) and is applied when the new
    name is unknown."""
    valid = set(inspect.signature(config_cls.__init__).parameters)
    kwargs = dict(kwargs)
    for new, old in (aliases or {}).items():
        if new in kwargs and new not in valid and old in valid:
            kwargs[old] = kwargs.pop(new)
    accepted = {k: v for k, v in kwargs.items() if k in valid}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        log.warning("%s: ignoring arguments unsupported by this TRL version: %s", config_cls.__name__, dropped)
    return config_cls(**accepted)
