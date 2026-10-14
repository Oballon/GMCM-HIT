"""Dump per-sample validation predictions for every trained checkpoint.

This is the single input every plan-section-12 table and figure needs.  It
exists because ``task_metrics`` keeps only scalar summaries, so confusion
matrices, regression scatter plots and error attribution (items 10 and 11) are
impossible from ``history.json`` alone.

For each ``best.pt`` under ``--runs`` it writes ``<output>/<run>.npz`` holding:

    sample_id                    (N,)    str   stable sample identifiers
    raw_text                     (N,)    str   transcript, for error cards
    probabilities                (N, 3)  f32   CLEAN validation pass
    regression_prediction        (N,)    f32
    classification_label         (N,)    i64
    regression_label             (N,)    f32
    content_len                  (N,)    i64   content positions
    native_missing               (N, 3)  i64   natively unobservable content positions
    masked_probabilities         (M, N, 3) f32 bank-member passes
    masked_regression            (M, N)  f32
    masked_artificial_missing    (M, N, 3) i64  artificial missing positions per member
    meta                         ()      str   JSON: params, latency, epoch, selection

Passes are run under ``torch.no_grad`` with the model in eval mode, mirroring
``Trainer.evaluate``.  Nothing is retrained and the competition PKL is read-only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from q2.core.checkpoint import load_compact_model_state
from q2.core.data import (
    AlignedDataBundle,
    AlignedMultimodalDataset,
    FeatureNormalizer,
    load_text_feature_cache,
)
from q2.core.mask_bank import load_mask_bank
from q2.models.registry import build_model_from_checkpoint
from q2.training.trainer import move_batch


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", required=True)
    parser.add_argument("--bert-cache", type=Path, default=None)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=None, help="Optional mask bank for masked passes")
    # 两个目录都是本脚本自己产出的落盘位置，随包不含，按需自建或用参数覆盖。
    parser.add_argument("--runs", type=Path, default=Path("runs"),
                        help="训练输出目录（与 train_core.py --output 一致）")
    parser.add_argument("--output", type=Path, default=Path("predictions"))
    parser.add_argument("--only", nargs="*", default=None, help="Restrict to these run directory names")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def collect(model, loader, device) -> Dict[str, np.ndarray]:
    """One pass; returns probabilities plus the diagnostics section 12 needs."""

    model.eval()
    ids: List[str] = []
    raws: List[str] = []
    probs, regs, cls, reg = [], [], [], []
    content_lens, native_missing, artificial_missing = [], [], []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        output = model(batch, compute_clean_targets=False)
        ids.extend(map(str, batch["sample_id"]))
        raws.extend(map(str, batch.get("raw_text", [""] * len(batch["sample_id"]))))
        probs.append(torch.softmax(output["classification_logits"], dim=-1).float().cpu().numpy())
        regs.append(output["regression_prediction"].float().cpu().numpy())
        cls.append(batch["classification_label"].cpu().numpy())
        reg.append(batch["regression_label"].float().cpu().numpy())
        content = batch["content_mask"]
        content_lens.append(content.sum(dim=-1).cpu().numpy())
        original = batch["original_observed_mask"]
        native_missing.append(((~original) & content.unsqueeze(1)).sum(dim=-1).cpu().numpy())
        artificial_missing.append(batch["artificial_missing_mask"].sum(dim=-1).cpu().numpy())
    return {
        "sample_id": np.asarray(ids, dtype=str),
        "raw_text": np.asarray(raws, dtype=str),
        "probabilities": np.concatenate(probs).astype(np.float32),
        "regression_prediction": np.concatenate(regs).astype(np.float32),
        "classification_label": np.concatenate(cls).astype(np.int64),
        "regression_label": np.concatenate(reg).astype(np.float32),
        "content_len": np.concatenate(content_lens).astype(np.int64),
        "native_missing": np.concatenate(native_missing).astype(np.int64),
        "artificial_missing": np.concatenate(artificial_missing).astype(np.int64),
    }


def main() -> None:
    args = arguments()
    device = torch.device(args.device)
    bundle = AlignedDataBundle.from_pickle(args.data)
    normalizer = FeatureNormalizer.load(args.normalizer)
    cache = load_text_feature_cache(args.bert_cache, bundle) if args.bert_cache else {}
    bank = load_mask_bank(args.bank) if args.bank else None
    args.output.mkdir(parents=True, exist_ok=True)

    loader_options = dict(batch_size=args.batch_size, shuffle=False, num_workers=0)

    def valid(**kwargs) -> AlignedMultimodalDataset:
        return AlignedMultimodalDataset(bundle["valid"], normalizer, **kwargs)

    clean_loader = DataLoader(valid(clean_text_features=cache.get("valid")), **loader_options)
    clean_loader_nocache = DataLoader(valid(), **loader_options)
    bank_loaders = []
    bank_loaders_nocache = []
    if bank is not None:
        bank_loaders = [
            DataLoader(
                valid(
                    keep_bank=bank.keep,
                    bank_index=member,
                    clean_text_features=cache.get("valid"),
                ),
                **loader_options,
            )
            for member in range(bank.repeats)
        ]
        bank_loaders_nocache = [
            DataLoader(valid(keep_bank=bank.keep, bank_index=member), **loader_options)
            for member in range(bank.repeats)
        ]

    written = []
    for checkpoint_path in sorted(Path(args.runs).glob("*/best.pt")):
        run = checkpoint_path.parent.name
        if args.only and run not in args.only:
            continue
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = build_model_from_checkpoint(checkpoint, args.bert)
            load_compact_model_state(model, checkpoint)
        except Exception as error:  # noqa: BLE001 - report and continue
            print("SKIP %s: %s" % (run, error))
            continue

        model.to(device)
        # Report both counts: the frozen BERT base (~110M) is shared, excluded
        # from the compact checkpoint, and absent entirely from the audio/vision
        # only models, so a single "params" column would not be comparable.
        params_total = int(sum(p.numel() for p in model.parameters()))
        params_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        started = time.perf_counter()
        lora_active = int((checkpoint.get("model_config") or {}).get("lora_rank", 0)) > 0
        clean = collect(model, clean_loader_nocache if lora_active else clean_loader, device)
        latency_clean = time.perf_counter() - started

        masked_probs, masked_regs, masked_artificial = [], [], []
        latency_masked = float("nan")
        if bank_loaders:
            started = time.perf_counter()
            for loader in (bank_loaders_nocache if lora_active else bank_loaders):
                member = collect(model, loader, device)
                masked_probs.append(member["probabilities"])
                masked_regs.append(member["regression_prediction"])
                masked_artificial.append(member["artificial_missing"])
            latency_masked = (time.perf_counter() - started) / len(bank_loaders)

        trainer_config = checkpoint.get("trainer_config") or {}
        meta = {
            "run": run,
            "model_type": str(checkpoint.get("model_type", "prmf")),
            "selected_epoch": int(checkpoint.get("epoch", -1)),
            "stored_selection_quality": float(checkpoint.get("selection_quality", float("nan"))),
            "train_selection_mode": str(trainer_config.get("selection_mode", "joint")),
            "params_total": params_total,
            "params_trainable": params_trainable,
            "params_frozen": params_total - params_trainable,
            "latency_clean_s": latency_clean,
            "latency_masked_s": latency_masked,
            "bank_repeats": int(bank.repeats) if bank is not None else 0,
            "device": str(device),
        }
        payload = {
            "sample_id": clean["sample_id"],
            "raw_text": clean["raw_text"],
            "probabilities": clean["probabilities"],
            "regression_prediction": clean["regression_prediction"],
            "classification_label": clean["classification_label"],
            "regression_label": clean["regression_label"],
            "content_len": clean["content_len"],
            "native_missing": clean["native_missing"],
            "meta": np.asarray(json.dumps(meta, ensure_ascii=False)),
        }
        if masked_probs:
            payload["masked_probabilities"] = np.stack(masked_probs).astype(np.float32)
            payload["masked_regression"] = np.stack(masked_regs).astype(np.float32)
            payload["masked_artificial_missing"] = np.stack(masked_artificial).astype(np.int64)

        out_path = args.output / (run + ".npz")
        np.savez_compressed(out_path, **payload)
        written.append(run)
        print(
            "%-46s trainable=%9d total=%10d  clean %.2fs  masked %.2fs  -> %s"
            % (run, params_trainable, params_total, latency_clean, latency_masked, out_path.name)
        )

    print("wrote %d dumps to %s" % (len(written), args.output))


if __name__ == "__main__":
    main()
