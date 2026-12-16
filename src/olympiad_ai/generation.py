"""Batched generation helpers used by evaluation, mining and solving."""

from __future__ import annotations


def generate(
    model,
    tok,
    prompt: str,
    n: int = 1,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    greedy: bool = False,
) -> list[str]:
    """Return ``n`` completions for ``prompt`` (completion text only, prompt removed).

    All ``n`` samples come from a single ``generate`` call with
    ``num_return_sequences=n``.
    """
    import torch

    enc = tok(prompt, return_tensors="pt").to(model.device)
    prompt_len = enc["input_ids"].shape[1]
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    if greedy:
        kwargs.update(do_sample=False, num_return_sequences=1)
    else:
        kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, num_return_sequences=n)

    with torch.inference_mode():
        out = model.generate(**enc, **kwargs)
    return [tok.decode(seq[prompt_len:], skip_special_tokens=True) for seq in out]
