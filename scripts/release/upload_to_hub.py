"""Upload a release bundle to Hugging Face Hub (allowlisted types only).

Creates the repo if needed, uploads the folder, and creates a Hub tag
matching the Git release tag. HF_TOKEN is read from the environment.
Only allowlisted file types are releasable: safetensors weights plus
config, card, and text metadata.
"""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

_ALLOWED_SUFFIXES = frozenset({".safetensors", ".json", ".md", ".txt", ".yaml"})
_ALLOWED_NAMES = frozenset({"LICENSE", "NOTICE"})


def find_disallowed_files(folder: Path) -> list[Path]:
    """Return bundle files whose type is not on the release allowlist.

    Args:
        folder: Release bundle directory.

    Returns:
        Paths of disallowed files, sorted; empty when compliant.
    """
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() not in _ALLOWED_SUFFIXES
        and path.name not in _ALLOWED_NAMES
    )


def upload_release(
    folder: Path, repo_id: str, tag: str, token: str, repo_type: str = "model"
) -> None:
    """Upload the bundle and create the matching Hub tag.

    Args:
        folder: Release bundle directory (safetensors, config, card).
        repo_id: Hub repository, e.g. multivoice/multivoice-flow-tg.
        tag: Release tag matching the Git tag (model-vX.Y.Z).
        token: Hub write token.
        repo_type: model, dataset, or space.

    Raises:
        ValueError: If the bundle contains files outside the allowlist.
    """
    disallowed = find_disallowed_files(folder)
    if disallowed:
        names = ", ".join(str(path) for path in disallowed)
        raise ValueError(f"files not allowed in releases: {names}")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type=repo_type, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type=repo_type)
    api.create_tag(repo_id, tag=tag, repo_type=repo_type, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Upload a release bundle from the command line."""
    parser = argparse.ArgumentParser(description="Upload MultiVoice weights to Hugging Face Hub")
    parser.add_argument("--folder", type=Path, default=Path("dist/model"))
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repo-type", default="model", choices=["model", "dataset", "space"])
    args = parser.parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.stderr.write("HF_TOKEN is not set\n")
        return 1
    try:
        upload_release(args.folder, args.repo_id, args.tag, token, repo_type=args.repo_type)
    except ValueError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(f"uploaded {args.folder} to {args.repo_id} (tag {args.tag})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
