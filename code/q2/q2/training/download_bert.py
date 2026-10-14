"""Download the exact frozen BERT asset used by Q2 into a local directory.

The downloader bypasses machine-wide proxy environment variables because the
current proxy closes Hugging Face TLS connections. Existing completed files are
kept; partial downloads use a `.part` suffix and are resumed on the next run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
BASE = "https://huggingface.co/google-bert/bert-base-uncased/resolve/main/"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default=BASE)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for name in FILES:
        destination = args.output / name
        if destination.exists() and destination.stat().st_size > 0:
            print("keep", name, destination.stat().st_size, flush=True)
            continue
        temporary = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/" + name,
            headers={"User-Agent": "q2-research/1.0"},
        )
        print("download", name, flush=True)
        with opener.open(request, timeout=120) as response, temporary.open("wb") as stream:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                stream.write(block)
                print("  bytes", stream.tell(), flush=True)
        temporary.replace(destination)
        print("saved", name, destination.stat().st_size, sha256(destination), flush=True)
    manifest = {
        "model": "google-bert/bert-base-uncased",
        "source": args.base_url,
        "files": {
            name: {"bytes": (args.output / name).stat().st_size, "sha256": sha256(args.output / name)}
            for name in FILES
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
