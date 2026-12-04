"""Real model state as native bytes: the KV cache from running real text, and the bf16 weights.

The state is never synthetic, tiled or re-encoded: x is the concatenation of the tensors' own bytes
(padded with zeros to a multiple of 16 bytes).
"""

import urllib.request

import numpy as np
import torch

TEXT_FALLBACK_URL = "https://www.gutenberg.org/cache/epub/2701/pg2701.txt"  # Moby Dick, public domain


def real_text() -> tuple[str, str]:
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset")
        return "".join(pq.read_table(p, columns=["text"]).column("text").to_pylist()), "wikitext-2-raw-v1 train"
    except Exception as e:  # fall back to a public-domain book
        with urllib.request.urlopen(TEXT_FALLBACK_URL, timeout=60) as r:
            return r.read().decode("utf-8", "ignore"), f"Project Gutenberg #2701 (wikitext failed: {e})"


def load_model(name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa")
    return tok, model.to(device).eval()


def token_batches(tok, n_seqs: int, seq_len: int) -> tuple[torch.Tensor, str]:
    text, source = real_text()
    need = n_seqs * seq_len
    ids = tok(text[: need * 8], return_tensors="pt").input_ids[0]  # ~4 chars/token; tokenize only what we need
    if ids.numel() < need:
        ids = tok(text, return_tensors="pt").input_ids[0]
    if ids.numel() < need:
        raise RuntimeError(f"text has {ids.numel()} tokens, need {need}")
    return ids[:need].reshape(n_seqs, seq_len), source


def _layers(cache):
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return list(cache)


PAD = 64  # state is padded with zeros to a whole number of lines (lines are at most 64 bytes)


def _pad16(flat: torch.Tensor) -> torch.Tensor:
    pad = (-flat.numel()) % PAD
    return torch.cat([flat, flat.new_zeros(pad)]) if pad else flat


@torch.no_grad()
def kv_bytes(model, ids: torch.Tensor, micro_batch: int) -> torch.Tensor:
    """Run the text through the model; return the KV cache's native bytes as one flat uint8 tensor on the
    model's device. Layout: for each micro-batch, for each layer: K then V. Recompute calls this again."""
    dev = next(model.parameters()).device
    parts = []
    for i in range(0, ids.shape[0], micro_batch):
        out = model.model(input_ids=ids[i : i + micro_batch].to(dev), use_cache=True)
        for k, v in _layers(out.past_key_values):
            parts += [k.contiguous().view(torch.uint8).reshape(-1), v.contiguous().view(torch.uint8).reshape(-1)]
        del out
    return _pad16(torch.cat(parts))


def kv_info(model, ids, source) -> dict:
    cfg = model.config
    k_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    return dict(
        tokens=int(ids.numel()),
        sequences=int(ids.shape[0]),
        seq_len=int(ids.shape[1]),
        text_source=source,
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads,
        dtype=k_dtype,
    )


@torch.no_grad()
def weight_bytes(model, max_bytes: int | None = None) -> tuple[np.ndarray, dict]:
    """All parameters' native bytes (tied weights once), in named_parameters order. One allocation."""
    params = list(model.named_parameters())
    total = sum(p.numel() * p.element_size() for _, p in params)
    used = min(total, max_bytes) if max_bytes else total
    flat = np.zeros(used + (-used) % PAD, np.uint8)
    dtypes, off = set(), 0
    for _, p in params:
        if off >= used:
            break
        b = p.detach().contiguous().view(torch.uint8).reshape(-1).cpu().numpy()
        k = min(b.size, used - off)
        flat[off : off + k] = b[:k]
        off += k
        dtypes.add(str(p.dtype).replace("torch.", ""))
    truncated = used < total
    n_params = sum(p.numel() for p in model.parameters())
    return flat, dict(dtype=",".join(sorted(dtypes)), n_params=int(n_params), truncated_prefix=truncated)
