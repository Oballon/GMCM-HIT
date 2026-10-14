"""Train P-RMF-Block, MTP-P-RMF, or a structural ablation.

This command deliberately has no test-set evaluation. Use a separate final
evaluation command only after the validation configuration has been locked.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from q2.core.data import (
    AlignedDataBundle,
    AlignedMultimodalDataset,
    FeatureNormalizer,
    load_text_feature_cache,
)
from q2.core.masking import (
    BlockMaskConfig,
    BlockMaskSampler,
    IIDMaskConfig,
    IIDMaskSampler,
)
from q2.core.mask_bank import load_mask_bank
from q2.models.mtp_prmf import ModelConfig, build_model
from q2.core.objective import JointObjective, LossConfig
from q2.training.trainer import Trainer, TrainerConfig, seed_everything


#: Training variants.  ``model`` holds :class:`ModelConfig` overrides and
#: ``loss`` holds :class:`LossConfig` overrides, so a variant may differ from
#: the full model in either place.  The plan's structural ablations (section 7)
#: map onto these entries as:
#:
#:   A0  P-RMF-Block, the starting point  -> prmf_block  (also baseline B5)
#:   A1  drop the reliability gate, hard-swap in the proxy -> no_gate
#:   A2  drop ``L_local``                 -> no_local_loss
#:   A3  proxy may only see the same instant -> same_time_proxy
#:   A4  drop the global proxy            -> no_global_proxy
#:   A5  the full model                   -> mtp_prmf
#:
#: ``no_local_loss`` keeps ``use_local_proxy=True`` on purpose.  The proxy
#: branch is still built and still fills missing positions; only its auxiliary
#: supervision is switched off.  That is what lets A2 isolate the *loss* rather
#: than the *module*, which is the question the ablation is meant to answer.
VARIANTS = {
    "prmf_block": dict(model=dict(use_local_proxy=False), loss=dict(local_proxy=0.0)),
    "prmf_iid": dict(model=dict(use_local_proxy=False), loss=dict(local_proxy=0.0)),
    "mtp_prmf": dict(model=dict(use_local_proxy=True, learned_gate=True), loss={}),
    "no_gate": dict(model=dict(use_local_proxy=True, learned_gate=False), loss={}),
    "no_local_loss": dict(model=dict(use_local_proxy=True, learned_gate=True), loss=dict(local_proxy=0.0)),
    "same_time_proxy": dict(model=dict(use_local_proxy=True, proxy_same_time_only=True), loss={}),
    "no_global_proxy": dict(model=dict(use_local_proxy=True, use_global_proxy=False), loss={}),
    # Progressive build-up ladder (plan Experiment 1, A0-A4) and the C1 gate.
    # Each row adds exactly one module on top of the previous, ending at the
    # full model (A5 = ``mtp_prmf``), so the per-step gain isolates one module:
    #   bare            A0  projection -> simple pooling -> head
    #   temporal_only   A1  + independent temporal encoder
    #   local_proxy_only A2 + local proxy (gate hard-swap)
    #   local_proxy_gate A3 + learned reliability gate
    #   global_nounc    A4  + global proxy fusion, equal modality weights
    #   fixed_gate      C1  full model with a fixed 0.5 gate blend
    "bare": dict(model=dict(use_temporal=False, use_local_proxy=False, use_global_fusion=False), loss={}),
    "temporal_only": dict(model=dict(use_local_proxy=False, use_global_fusion=False), loss={}),
    "local_proxy_only": dict(model=dict(use_local_proxy=True, learned_gate=False, use_global_fusion=False), loss={}),
    "local_proxy_gate": dict(model=dict(use_local_proxy=True, learned_gate=True, use_global_fusion=False), loss={}),
    "global_nounc": dict(model=dict(use_uncertainty=False), loss={}),
    "fixed_gate": dict(model=dict(use_local_proxy=True, fixed_gate_alpha=0.5), loss={}),
    # Evidence-driven V2: the original gate only attenuated observed features
    # and could not choose how to repair a missing position. Preserve observed
    # inputs, gate only missing repairs, and optimize proxies end-to-end for the
    # two sentiment tasks rather than feature reconstruction.
    "mtp_prmf_v2": dict(
        model=dict(
            use_local_proxy=True,
            learned_gate=True,
            gate_missing_only=True,
            use_uncertainty=False,
        ),
        loss=dict(local_proxy=0.0, global_proxy=0.0),
    ),
    # V3: drop the position-level proxy/gate and the uncertainty weighting
    # (all non-positive in the build-up ladder), keep the independent temporal
    # encoders, and fuse the three modality summaries with a learned per-sample
    # modality gate. LoRA (r=8, q/v) adapts the frozen BERT text encoder.
    "mtp_prmf_v3": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss={},
    ),
    # V3.1: identical V3 network, mild sqrt-inverse-frequency class weights and
    # a classification-regression consistency term (regression as a stopped
    # soft teacher). No structural, mask, optimizer or schedule changes.
    "mtp_prmf_v31": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.15,
            consistency_temperature=0.10,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    # Single-factor controls for the V3.1 objective matrix: weights only, and
    # consistency only.
    "mtp_prmf_v3_wce": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.0,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    "mtp_prmf_v3_consistency": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.0, 1.0, 1.0),
            consistency=0.15,
            consistency_temperature=0.10,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    # B-layer structural single-factor ablations of V3.1: the objective stays
    # exactly V3.1's; only one structural component is removed at a time.
    "mtp_prmf_v31_nolora": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=0,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.15,
            consistency_temperature=0.10,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    "mtp_prmf_v31_nogate": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=False,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.15,
            consistency_temperature=0.10,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    # V3.1 with the independent temporal Transformer replaced by the identity
    # mapping: isolates the temporal encoder's contribution inside the final
    # configuration (LoRA + modality gate + V3.1 objective kept).
    "mtp_prmf_v31_notemporal": dict(
        model=dict(
            use_temporal=False,
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.15,
            consistency_temperature=0.10,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    # Consistency-coefficient sweep (V3.1 objective, lambda_con in {0.05, 0.10}
    # vs the adopted 0.15): checks whether the current setting over-constrains
    # the classification head, with special attention to Neutral.
    "mtp_prmf_v31_con005": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.05,
            consistency_temperature=0.10,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    "mtp_prmf_v31_con010": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.10,
            consistency_temperature=0.10,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    # Sensitivity: consistency temperature sweep (tau in {0.05, 0.20} vs the
    # adopted 0.10), everything else identical to V3.1.
    "mtp_prmf_v31_tau005": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.15,
            consistency_temperature=0.05,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
    "mtp_prmf_v31_tau020": dict(
        model=dict(
            use_local_proxy=False,
            use_global_fusion=False,
            use_modality_gate=True,
            use_uncertainty=False,
            lora_rank=8,
        ),
        loss=dict(
            class_weights=(1.03790848, 1.17229711, 0.78979442),
            consistency=0.15,
            consistency_temperature=0.20,
            local_proxy=0.0,
            global_proxy=0.0,
        ),
    ),
}


def build_mask_samplers(variant: str, seed: int):
    """Build the training sampler and the shared block-mask validator.

    P-RMF-IID differs from P-RMF-Block only in its training corruption. Every
    model is selected on the same deterministic block-missing validation set so
    their masked metrics and checkpoints are directly comparable.
    """

    if variant == "prmf_iid":
        training_sampler = IIDMaskSampler(
            IIDMaskConfig(base_seed=seed, zero_probability=0.5, rate_low=0.0, rate_high=1.0)
        )
    else:
        training_sampler = BlockMaskSampler(
            BlockMaskConfig(base_seed=seed, clean_probability=0.25)
        )
    validation_sampler = BlockMaskSampler(
        BlockMaskConfig(base_seed=9191, clean_probability=0.0)
    )
    return training_sampler, validation_sampler


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", required=True, help="Local BERT model directory")
    parser.add_argument("--bert-cache", type=Path)
    parser.add_argument(
        "--mask-bank",
        type=Path,
        default=Path("valid_mask_bank.npz"),
        help="Pre-generated strict local-missing validation bank",
    )
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="mtp_prmf")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Use 128/64 samples and two epochs")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    seed_everything(args.seed)
    bundle = AlignedDataBundle.from_pickle(args.data)
    cache = load_text_feature_cache(args.bert_cache, bundle) if args.bert_cache else {}
    normalizer_path = args.output.parent / "normalizer.npz"
    if normalizer_path.exists():
        normalizer = FeatureNormalizer.load(normalizer_path)
    else:
        normalizer = FeatureNormalizer.fit(bundle["train"])
        normalizer_path.parent.mkdir(parents=True, exist_ok=True)
        normalizer.save(normalizer_path)

    training_sampler, _ = build_mask_samplers(args.variant, args.seed)
    bank = load_mask_bank(args.mask_bank)
    valid_ids = tuple(str(sample_id) for sample_id in bundle["valid"].ids)
    if valid_ids != tuple(bank.sample_ids):
        raise ValueError("mask bank sample ids do not match the validation split")
    train_dataset = AlignedMultimodalDataset(
        bundle["train"], normalizer, training_sampler, dynamic_training=True,
        clean_text_features=cache.get("train"),
    )
    clean_valid = AlignedMultimodalDataset(
        bundle["valid"], normalizer, clean_text_features=cache.get("valid")
    )
    bank_valid = [
        AlignedMultimodalDataset(
            bundle["valid"],
            normalizer,
            clean_text_features=cache.get("valid"),
            keep_bank=bank.keep,
            bank_index=member,
        )
        for member in range(bank.repeats)
    ]
    fixed_masked_valid = bank_valid[0]
    if args.smoke:
        train_dataset = torch.utils.data.Subset(train_dataset, range(128))
        clean_valid = torch.utils.data.Subset(clean_valid, range(64))
        bank_valid = [torch.utils.data.Subset(dataset, range(64)) for dataset in bank_valid]
        fixed_masked_valid = bank_valid[0]

    loader_options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    clean_loader = DataLoader(clean_valid, shuffle=False, **loader_options)
    masked_loader = DataLoader(fixed_masked_valid, shuffle=False, **loader_options)
    bank_loaders = [DataLoader(dataset, shuffle=False, **loader_options) for dataset in bank_valid]

    variant = VARIANTS[args.variant]
    model_config = replace(ModelConfig(), **variant["model"])
    model = build_model(args.bert, model_config)
    loss_config = replace(LossConfig(), **variant["loss"])
    objective = JointObjective(loss_config)
    trainer_config = TrainerConfig(
        seed=args.seed,
        epochs=2 if args.smoke else args.epochs,
        selection_mode="bank",
    )
    run_dir = args.output / (args.variant + "_seed%d" % args.seed)
    trainer = Trainer(model, objective, torch.device(args.device), trainer_config)
    trainer.fit(
        train_loader,
        clean_loader,
        masked_loader,
        run_dir / "best.pt",
        run_dir / "history.json",
        bank_valid_loaders=bank_loaders,
    )


if __name__ == "__main__":
    main()
