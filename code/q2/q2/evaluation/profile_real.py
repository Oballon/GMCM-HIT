"""One-batch GPU profile with the real frozen BERT encoder and real data."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from q2.core.data import AlignedDataBundle, AlignedMultimodalDataset, FeatureNormalizer
from q2.core.masking import BlockMaskConfig, BlockMaskSampler
from q2.models.mtp_prmf import ModelConfig, build_model
from q2.core.objective import JointObjective


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--bert", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the requested profile")
    bundle = AlignedDataBundle.from_pickle(args.data)
    normalizer = FeatureNormalizer.load(args.normalizer)
    dataset = AlignedMultimodalDataset(
        bundle["train"],
        normalizer,
        BlockMaskSampler(BlockMaskConfig(clean_probability=0.0)),
        dynamic_training=True,
    )
    loader = DataLoader(Subset(dataset, range(args.batch_size)), batch_size=args.batch_size)
    batch = next(iter(loader))
    device = torch.device("cuda")
    batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    model = build_model(args.bert, ModelConfig()).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4
    )
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast():
        output = model(batch, compute_clean_targets=True)
        loss = JointObjective()(output, batch)["loss"]
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    print("loss", float(loss))
    print("total_parameters", sum(parameter.numel() for parameter in model.parameters()))
    print("trainable_parameters", sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
    print("peak_allocated_mb", torch.cuda.max_memory_allocated() / 2**20)
    print("peak_reserved_mb", torch.cuda.max_memory_reserved() / 2**20)


if __name__ == "__main__":
    main()
