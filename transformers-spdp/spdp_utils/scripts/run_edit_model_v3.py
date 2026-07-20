#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strict SPDP v3 metadata builder.

This wrapper reuses `run_edit_model.py` while enforcing:
- format=spdp
- spdp_kernel=v3
- default target repo suffix: -spdp-v3
"""

import argparse
import os
import sys

try:
    from . import run_edit_model as base_edit
except ImportError:  # pragma: no cover - fallback only for direct script execution
    if __package__:
        raise
    import run_edit_model as base_edit  # type: ignore[no-redef]


def _append_suffix(name: str, suffix: str) -> str:
    return name if name.endswith(suffix) else f"{name}{suffix}"


def _default_target_repo_v3(repo: str) -> str:
    normalized = repo.rstrip("/")
    if not normalized:
        raise ValueError("Empty --repo value is not allowed.")

    # HF id style: org/name
    if normalized.count("/") == 1 and not normalized.startswith(("/", ".")):
        org, name = normalized.split("/", 1)
        return f"{org}/{_append_suffix(name, '-spdp-v3')}"

    # Local path or bare name fallback
    name = os.path.basename(normalized) or "model"
    return _append_suffix(name, "-spdp-v3")


def _strip_flag_with_value(argv: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == flag:
            if i + 1 >= len(argv):
                raise ValueError(f"{flag} requires a value.")
            i += 2
            continue
        if token.startswith(f"{flag}="):
            i += 1
            continue
        out.append(token)
        i += 1
    return out


def _build_forward_argv(raw_argv: list[str]) -> list[str]:
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--repo", default="meta-llama/Llama-2-7B-hf")
    probe.add_argument("--target_repo", default=None)
    probe.add_argument("--format", default=None)
    probe.add_argument("--spdp-kernel", default=None)
    known, _ = probe.parse_known_args(raw_argv)

    if known.format is not None and str(known.format).lower() != "spdp":
        raise ValueError("run_edit_model_v3 only supports --format spdp.")
    if known.spdp_kernel is not None and str(known.spdp_kernel).lower() != "v3":
        raise ValueError("run_edit_model_v3 only supports --spdp-kernel v3.")

    forwarded = list(raw_argv)
    forwarded = _strip_flag_with_value(forwarded, "--format")
    forwarded = _strip_flag_with_value(forwarded, "--spdp-kernel")

    # Enforce strict v3 knobs at the end (last-value wins).
    forwarded.extend(["--format", "spdp", "--spdp-kernel", "v3"])

    if known.target_repo is None:
        forwarded.extend(["--target_repo", _default_target_repo_v3(known.repo)])

    return forwarded


def main() -> None:
    raw_argv = sys.argv[1:]
    try:
        forwarded_argv = _build_forward_argv(raw_argv)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], *forwarded_argv]
        base_edit.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
