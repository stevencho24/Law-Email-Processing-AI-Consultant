"""Explicit download of public tokenizer files only; never reads email data."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download


def main():
    target = Path(__file__).resolve().parent / "models/tokenizer"
    repo = "Qwen/Qwen3.5-9B"
    version = target / "tokenizer_version.json"
    revision = json.loads(version.read_text())["revision"] if version.exists() else HfApi().model_info(repo).sha
    snapshot_download(repo, revision=revision, local_dir=target,
                      allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                                      "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"])
    version.write_text(json.dumps({"repo": repo, "revision": revision}, indent=2) + "\n")
    print(f"Local tokenizer ready: {revision}")


if __name__ == "__main__":
    main()
