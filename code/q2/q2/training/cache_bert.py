"""Precompute clean frozen-BERT sequences from Attachment 2 text_bert."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import DataLoader, TensorDataset

from q2.core.data import AlignedDataBundle
from q2.models.mtp_prmf import BertTextEncoder


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def id_hash(ids: np.ndarray) -> str:
    message = "\n".join(map(str, ids)).encode("utf-8")
    return hashlib.sha256(message).hexdigest()


def main() -> None:
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = AlignedDataBundle.from_pickle(args.data)
    device = torch.device(args.device)
    encoder = BertTextEncoder(args.bert, freeze=True).to(device).eval()
    manifest = {"bert": str(args.bert), "dtype": "float16", "splits": {}}
    for split_name, split in bundle.splits.items():
        destination = args.output / (split_name + ".npy")
        output = open_memmap(
            destination,
            mode="w+",
            dtype=np.float16,
            shape=(len(split), 50, encoder.output_dim),
        )
        tensors = TensorDataset(
            torch.from_numpy(split.text_bert[:, 0]).long(),
            torch.from_numpy(split.text_bert[:, 1]).long(),
            torch.from_numpy(split.text_bert[:, 2]).long(),
        )
        loader = DataLoader(tensors, batch_size=args.batch_size, shuffle=False, num_workers=0)
        cursor = 0
        with torch.no_grad():
            for input_ids, attention_mask, token_type_ids in loader:
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    features = encoder(
                        input_ids.to(device),
                        attention_mask.to(device),
                        token_type_ids.to(device),
                    )
                count = len(input_ids)
                output[cursor : cursor + count] = features.cpu().numpy().astype(np.float16)
                cursor += count
        output.flush()
        manifest["splits"][split_name] = {
            "samples": len(split),
            "shape": list(output.shape),
            "bytes": destination.stat().st_size,
            "id_sha256": id_hash(split.ids),
        }
        print(split_name, manifest["splits"][split_name], flush=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
