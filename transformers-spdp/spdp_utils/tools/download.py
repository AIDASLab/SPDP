# -*- coding: utf-8 -*-
"""
Utilities to download a HF model repo (including sharded safetensors).
"""

import os
from typing import Optional, List
from huggingface_hub import snapshot_download


def download_hf_repo(
    repo_id: str,
    local_dir: str,
    token: Optional[str] = None,
    allow_patterns: Optional[List[str]] = None,
    ignore_patterns: Optional[List[str]] = None,
) -> str:
    """
    Download a Hugging Face repo snapshot (weights, index, config, etc.).

    Parameters
    ----------
    repo_id : str
        e.g., "meta-llama/Llama-3.1-8B-Instruct"
    local_dir : str
        Target directory for the snapshot
    token : Optional[str]
        HF token. If None, it uses env var HUGGING_FACE_HUB_TOKEN or cache auth.
    allow_patterns : Optional[List[str]]
        File name patterns to include.
    ignore_patterns : Optional[List[str]]
        File name patterns to exclude.

    Returns
    -------
    str
        The absolute path to the downloaded snapshot directory.
    """
    os.makedirs(local_dir, exist_ok=True)

    path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        token=token,
        allow_patterns=None,   # pass-through
        ignore_patterns=ignore_patterns,
    )
    return path
