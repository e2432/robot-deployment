"""Fetch only the pinned public Hugging Face files, or verify them offline."""
import argparse
import hashlib
import os
from pathlib import Path

DEFAULT_ROOT = Path(os.getenv("INSTANCE_MODEL_HOME", "models"))
MODELS = {
    "grounding_dino": (
        "IDEA-Research/grounding-dino-base",
        "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
        {
            "config.json": "eda416dae6f49419ff831b1c190ec430a060b19aae688dbaf2425a075b650608",
            "preprocessor_config.json": "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
            "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            "tokenizer_config.json": "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
            "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            "pytorch_model.bin": "4b51daf2969525a12df8f074b1f6084a69cd2796a565396ea1f4dfb7e5431aaa",
        },
    ),
    "sam": (
        "facebook/sam-vit-base",
        "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f",
        {
            "config.json": "5ebd0d8643b486f3a716bf17c2a15531eb818b2b96ff0c6c5dcc88fa015161af",
            "preprocessor_config.json": "225545a743c654e3c495ec6f545a0eaba57c8ba3fbbd8483b3cb1c0fc58db517",
            "model.safetensors": "892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579",
        },
    ),
}


def prepare(root: Path, check_only: bool):
    for folder, (repo, revision, files) in MODELS.items():
        directory = root / folder
        print(f"{repo}@{revision} -> {directory.resolve()}", flush=True)
        for name, expected in files.items():
            path = directory / name
            if not path.is_file():
                if check_only:
                    raise FileNotFoundError(path)
                from huggingface_hub import hf_hub_download

                hf_hub_download(repo_id=repo, filename=name, revision=revision,
                                local_dir=directory, token=False)
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch: {path}. Use an empty model directory "
                                 "or move the mismatched file aside before retrying.")
            print(f"OK {name} {path.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--check", action="store_true", help="Only verify local files")
    args = parser.parse_args()
    prepare(args.models, args.check)
