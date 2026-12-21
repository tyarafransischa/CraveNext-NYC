from __future__ import annotations
import os
import re
import threading
from pathlib import Path
from typing import List, Optional

_LOCK = threading.Lock()
_LOADED = False
_MODEL = None
_TOK = None
_TRIE = None
_EOS = None
_DEVICE = "cpu"


def is_available() -> bool:
    if os.getenv("ENABLE_LIVE_LLM", "1") == "0":
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_loaded(adapter_dir: Path, fnb_ids: List[int]) -> bool:
    global _LOADED, _MODEL, _TOK, _TRIE, _EOS, _DEVICE
    if _LOADED:
        return True
    with _LOCK:
        if _LOADED:
            return True
        if not is_available() or not (adapter_dir / "adapter_config.json").exists():
            return False

        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        if _DEVICE == "cpu":
            torch.set_num_threads(max(4, os.cpu_count() or 4))
        dtype = torch.float16 if _DEVICE == "cuda" else torch.float32
        base_name = "Qwen/Qwen2.5-0.5B-Instruct"

        _TOK = AutoTokenizer.from_pretrained(base_name)
        base = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype).to(_DEVICE)
        _MODEL = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload().eval()

        _EOS = _TOK.eos_token_id
        trie: dict[tuple[int, ...], set[int]] = {}
        for pid in fnb_ids:
            seq = _TOK(f" {pid}.", add_special_tokens=False)["input_ids"] + [_EOS]
            for k in range(len(seq)):
                trie.setdefault(tuple(seq[:k]), set()).add(seq[k])
        _TRIE = {k: sorted(v) for k, v in trie.items()}
        _LOADED = True
        return True


def predict_top5(
    prompt: str,
    adapter_dir: Path,
    fnb_ids: List[int],
    exclude_pid: Optional[int] = None,
) -> Optional[List[int]]:
    if not ensure_loaded(adapter_dir, fnb_ids):
        return None
    import torch

    beams = 6 if exclude_pid is not None else 5
    with torch.no_grad():
        ids = _TOK(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][:, -280:].to(_DEVICE)
        plen = ids.shape[1]
        mask = torch.ones_like(ids)
        pad = _TOK.pad_token_id if _TOK.pad_token_id is not None else _EOS
        allow = lambda _b, inp: _TRIE.get(tuple(inp[plen:].tolist()), [_EOS])
        out = _MODEL.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=6,
            num_beams=beams,
            num_return_sequences=beams,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad,
            prefix_allowed_tokens_fn=allow,
        )
    preds: List[int] = []
    for o in out:
        m = re.search(r"\d+", _TOK.decode(o[plen:], skip_special_tokens=True))
        if m:
            pid = int(m.group())
            if pid != exclude_pid and pid not in preds:
                preds.append(pid)
    return preds[:5]
