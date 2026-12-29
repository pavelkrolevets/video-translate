"""Util module."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[pipeline] {msg}", flush=True)

def model_dir_missing_files(d: Path) -> list[str]:
    """Required files absent from a HuggingFace model snapshot, [] when complete.

    Completeness means config.json, a full weight set (a single
    model.safetensors / pytorch_model.bin, or every shard an index
    references) and a usable tokenizer (tokenizer_config.json plus a fast
    tokenizer.json, a SentencePiece tokenizer.model, or a
    vocab.json + merges.txt pair). Checking weights alone calls a snapshot
    "complete" when only the tokenizer files were still downloading - e.g.
    Hy-MT3-7B without tokenizer.json makes AutoTokenizer fall back to a slow
    tokenizer with vocab_file=None and crash deep inside transformers, after
    the pipeline has already spent the ASR and calibration stages.
    """
    d = Path(d)
    if not d.is_dir():
        return ["<directory>"]
    missing: list[str] = []
    if not (d / "config.json").is_file():
        missing.append("config.json")
    if not (d / "tokenizer_config.json").is_file():
        missing.append("tokenizer_config.json")
    if (d / "tokenizer.json").is_file() or (d / "tokenizer.model").is_file() \
            or ((d / "vocab.json").is_file() and (d / "merges.txt").is_file()):
        pass
    else:
        missing.append("tokenizer files (tokenizer.json, tokenizer.model, or vocab.json + merges.txt)")
    if (d / "model.safetensors").is_file() or (d / "pytorch_model.bin").is_file():
        pass
    else:
        index_path = d / "model.safetensors.index.json"
        if not index_path.is_file():
            missing.append("model.safetensors (or model.safetensors.index.json)")
        else:
            try:
                weight_map = json.load(open(index_path, encoding="utf-8")).get("weight_map", {})
                shards = {v for v in weight_map.values() if isinstance(v, str)}
            except (json.JSONDecodeError, OSError):
                shards = set()
            if not shards:
                missing.append("model.safetensors.index.json (no shards listed)")
            else:
                missing.extend(sorted(s for s in shards if not (d / s).is_file()))
    return missing


def run_cmd(cmd: list, verbose: bool = True) -> None:
    """Run a command, printing it and raising on non-zero exit."""
    log("$ " + " ".join(str(c) for c in cmd), verbose)
    subprocess.run(cmd, check=True)

