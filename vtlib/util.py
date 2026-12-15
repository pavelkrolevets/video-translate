"""Util module."""

from __future__ import annotations

import subprocess


def log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(f"[pipeline] {msg}", flush=True)

def run_cmd(cmd: list, verbose: bool = True) -> None:
    """Run a command, printing it and raising on non-zero exit."""
    log("$ " + " ".join(str(c) for c in cmd), verbose)
    subprocess.run(cmd, check=True)

