#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Upload a (custom but Transformers-compatible) model folder to Hugging Face Hub.

Usage:
  python hf_upload_model.py \
    --model-dir $SPDP_HOME/wanda/out/llama2_7b/unstructured/wanda0.5 \
    --repo-id quaternior/llama-2-7b-hf-v1 \
    --private \
    --branch main \
    --commit-message "initial upload" \
    --add-readme \
    --readme-title "initial model" \
    --readme-desc "initial model"

  python hf_upload_model.py \
    --model-dir $SPDP_HOME/transformers-spdp/spdp_utils/llama2_out/Llama-2-7B-hf-spdp \
    --repo-id quaternior/llama-2-7b-hf-v2 \
    --private \
    --branch main \
    --commit-message "initial upload" \
    --add-readme \
    --readme-title "initial model" \
    --readme-desc "initial model"
    
Notes:
- Assumes you are already logged in (HfFolder.save_token or huggingface-cli login).
- Uses HfApi.upload_folder() (no local git required).
- Will create the repo if it does not exist.
- Default repo_type is "model".
"""

import argparse
import os
from pathlib import Path
from typing import List, Optional

from huggingface_hub import HfApi#, HfHubHTTPError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload a model folder to Hugging Face Hub (API).")
    parser.add_argument("--model-dir", type=str, required=True, help="Path to local model directory.")
    parser.add_argument("--repo-id", type=str, required=True, help="Target repo id (e.g., username/my-model).")
    parser.add_argument("--repo-type", type=str, default="model", choices=["model", "dataset", "space"],
                        help="Repository type on HF Hub. Default: model.")
    parser.add_argument("--private", action="store_true", help="Create repo as private (default: public).")
    parser.add_argument("--branch", type=str, default="main", help="Target branch (revision) to commit into.")
    parser.add_argument("--commit-message", type=str, default="upload via API",
                        help="Commit message for the upload.")
    parser.add_argument("--allow-patterns", nargs="*", default=None,
                        help="Only upload files matching these glob patterns.")
    parser.add_argument("--ignore-patterns", nargs="*", default=None,
                        help="Do not upload files matching these glob patterns (e.g., __pycache__ *.pt.old).")
    parser.add_argument("--path-in-repo", type=str, default="",
                        help="Upload under this subfolder in the repo (default: repo root).")
    parser.add_argument("--add-readme", action="store_true",
                        help="If set, generate a minimal README.md when missing.")
    parser.add_argument("--readme-title", type=str, default="Model Card",
                        help="Title used when generating README.md.")
    parser.add_argument("--readme-desc", type=str, default="",
                        help="Description used when generating README.md.")
    parser.add_argument("--use-hf-transfer", action="store_true",
                        help="Enable hf_transfer acceleration (set HF_HUB_ENABLE_HF_TRANSFER=1).")
    return parser.parse_args()


def enable_hf_transfer(flag: bool) -> None:
    # Enable faster uploads via hf_transfer if requested.
    if flag:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"


def assert_directory(path: Path) -> None:
    # Validate model directory existence.
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist or is not a directory: {path}")


def default_ignore_patterns() -> List[str]:
    # Reasonable defaults to keep repo clean.
    return [
        ".git", ".git/**",
        "**/__pycache__/**",
        "**/.ipynb_checkpoints/**",
        "**/*.tmp", "**/*.temp", "**/*.bak",
        "**/*.log",
    ]


def maybe_write_readme(model_dir: Path, title: str, desc: str) -> None:
    # Write a minimal README if missing and user asked for it.
    readme_path = model_dir / "README.md"
    if readme_path.exists():
        return
    lines = [
        f"# {title}\n",
        "\n",
        desc + "\n" if desc else "",
        "\n",
        "## Usage\n",
        "```python\n",
        "from transformers import AutoModel, AutoTokenizer\n",
        f'model = AutoModel.from_pretrained("{os.environ.get("HF_REPO_ID_EXAMPLE","<username>/<repo>")}")\n',
        f'tokenizer = AutoTokenizer.from_pretrained("{os.environ.get("HF_REPO_ID_EXAMPLE","<username>/<repo>")}")\n',
        "```\n",
        "\n",
        "## Notes\n",
        "- This is a custom model packaged to be Transformers-compatible.\n",
        "- If custom classes are required, ensure `config.json` has proper `architectures` / `auto_map` entries.\n",
    ]
    readme_path.write_text("".join(lines), encoding="utf-8")


def ensure_repo(api: HfApi, repo_id: str, repo_type: str, private: bool) -> None:
    # Create repo if missing (idempotent via exist_ok).
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)


def upload_folder(
    api: HfApi,
    model_dir: Path,
    repo_id: str,
    repo_type: str,
    branch: str,
    commit_message: str,
    path_in_repo: str,
    allow_patterns: Optional[List[str]],
    ignore_patterns: Optional[List[str]],
) -> None:
    # Merge default ignore patterns with user-provided ones.
    ig = (ignore_patterns or []) + default_ignore_patterns()

    # Perform the upload commit.
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        revision=branch,
        path_in_repo=path_in_repo.strip("/"),
        allow_patterns=allow_patterns,
        ignore_patterns=ig,
        commit_message=commit_message,
    )


def sanity_warnings(model_dir: Path) -> None:
    # Lightweight checks for common HF-compatible files.
    expected = [
        "config.json",
        # Weight file names vary; just warn if none is found.
        # "pytorch_model.bin",
        # Tokenizer files are optional if using sentencepiece or external tokenizer.
    ]
    missing = [f for f in expected if not (model_dir / f).exists()]
    if missing:
        print(f"[WARN] Missing expected files: {missing}")
    # Warn if folder is empty.
    if not any(model_dir.iterdir()):
        print("[WARN] Model directory is empty.")


def main() -> None:
    args = parse_args()
    enable_hf_transfer(args.use_hf_transfer)

    model_dir = Path(args.model_dir).expanduser().resolve()
    assert_directory(model_dir)
    sanity_warnings(model_dir)

    if args.add_readme:
        maybe_write_readme(model_dir, title=args.readme_title, desc=args.readme_desc)

    api = HfApi()

    # Create repo if doesn't exist.
    # try:
    ensure_repo(api, repo_id=args.repo_id, repo_type=args.repo_type, private=args.private)
    print(f"[INFO] Repo ready: {args.repo_id} (type={args.repo_type}, private={args.private})")
    # except HfHubHTTPError as e:
    #     # Surface typical permission errors cleanly.
    #     raise RuntimeError(f"Failed to create or access repo '{args.repo_id}': {e}") from e

    # Upload folder contents.
    # try:
    upload_folder(
        api=api,
        model_dir=model_dir,
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        branch=args.branch,
        commit_message=args.commit_message,
        path_in_repo=args.path_in_repo,
        allow_patterns=args.allow_patterns,
        ignore_patterns=args.ignore_patterns,
    )
    print(f"[SUCCESS] Uploaded '{model_dir}' to '{args.repo_id}' (branch: {args.branch}).")
    # except HfHubHTTPError as e:
    #     raise RuntimeError(f"Upload failed: {e}") from e


if __name__ == "__main__":
    main()
