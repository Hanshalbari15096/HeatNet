#!/usr/bin/env python3
"""Upload HeatNet dataset, checkpoints, reports, and Dataset Card to Hugging Face."""

from pathlib import Path
from huggingface_hub import HfApi

REPO_ID = "Hanshal15096/heatnet-cht-2d"
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def main() -> None:
    api = HfApi()
    user = api.whoami()["name"]
    print(f"Authenticated as: {user}")

    api.create_repo(repo_id=REPO_ID, repo_type="dataset", exist_ok=True)

    # Dataset Card -> README.md
    api.upload_file(
        path_or_fileobj=str(ART / "HF_DATASET_CARD.md"),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Add HeatNet 2D CHT dataset card",
    )

    # Config
    api.upload_file(
        path_or_fileobj=str(ROOT / "configs" / "default.yaml"),
        path_in_repo="configs/default.yaml",
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Add configs/default.yaml",
    )

    # Core dataset files (excludes raw_openfoam/)
    for rel in [
        "dataset/graphs/graphs.h5",
        "dataset/manifest.csv",
        "dataset/splits.json",
        "dataset/scaler.json",
    ]:
        print(f"Uploading {rel} ...")
        api.upload_file(
            path_or_fileobj=str(ART / rel),
            path_in_repo=rel,
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message=f"Upload {rel}",
        )

    # Checkpoints, reports, and screening results
    for folder in ["checkpoints", "reports", "screening"]:
        print(f"Uploading folder {folder}/ ...")
        api.upload_folder(
            folder_path=str(ART / folder),
            path_in_repo=folder,
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message=f"Upload {folder}/",
        )

    print(f"Done! https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
