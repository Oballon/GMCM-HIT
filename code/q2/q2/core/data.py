"""Aligned Attachment 2 loader and mask-aware PyTorch Dataset."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .masking import BlockMaskSampler, MaskScenario


PAD_ID = 0
UNK_ID = 100
CLS_ID = 101
SEP_ID = 102


def content_mask_from_bert(text_bert: np.ndarray) -> np.ndarray:
    """Exclude BERT special tokens and padding from the 50 aligned positions."""

    text_bert = np.asarray(text_bert)
    if text_bert.shape[-2:] != (3, 50):
        raise ValueError("text_bert must end with shape (3, 50)")
    ids = text_bert[..., 0, :].astype(np.int64, copy=False)
    attention = text_bert[..., 1, :] == 1
    return attention & (ids != CLS_ID) & (ids != SEP_ID) & (ids != PAD_ID)


def original_observed_mask(text_bert: np.ndarray, audio: np.ndarray, vision: np.ndarray) -> np.ndarray:
    """Return original observability in text/audio/vision order."""

    content = content_mask_from_bert(text_bert)
    ids = np.asarray(text_bert)[0].astype(np.int64, copy=False)
    text_observed = content & (ids != UNK_ID)
    audio_observed = content & np.any(np.asarray(audio) != 0, axis=-1)
    vision_observed = content & np.any(np.asarray(vision) != 0, axis=-1)
    return np.stack((text_observed, audio_observed, vision_observed), axis=0)


@dataclass
class SplitArrays:
    ids: np.ndarray
    raw_text: np.ndarray
    text_bert: np.ndarray
    audio: np.ndarray
    vision: np.ndarray
    classification_labels: np.ndarray
    regression_labels: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)


class AlignedDataBundle:
    """The required fields from aligned_50.pkl, excluding unused text embeddings."""

    def __init__(self, splits: Mapping[str, SplitArrays], source: Path) -> None:
        self.splits = dict(splits)
        self.source = Path(source)

    @classmethod
    def from_pickle(cls, path: Path) -> "AlignedDataBundle":
        path = Path(path)
        with path.open("rb") as stream:
            raw = pickle.load(stream)
        splits: Dict[str, SplitArrays] = {}
        required = {
            "id",
            "raw_text",
            "text_bert",
            "audio",
            "vision",
            "classification_labels",
            "regression_labels",
        }
        for split_name in ("train", "valid", "test"):
            split = raw[split_name]
            missing = required - set(split)
            if missing:
                raise KeyError("%s is missing keys: %s" % (split_name, sorted(missing)))
            text_bert = np.asarray(split["text_bert"])
            if np.any(text_bert != text_bert.astype(np.int64)):
                raise ValueError("text_bert contains non-integer values in %s" % split_name)
            arrays = SplitArrays(
                ids=np.asarray(split["id"], dtype=object),
                raw_text=np.asarray(split["raw_text"], dtype=object),
                text_bert=text_bert.astype(np.int64, copy=False),
                audio=np.asarray(split["audio"], dtype=np.float32),
                vision=np.asarray(split["vision"], dtype=np.float32),
                classification_labels=np.asarray(split["classification_labels"], dtype=np.int64).reshape(-1),
                regression_labels=np.asarray(split["regression_labels"], dtype=np.float32).reshape(-1),
            )
            cls._validate_split(split_name, arrays)
            splits[split_name] = arrays
        return cls(splits, path)

    @staticmethod
    def _validate_split(name: str, split: SplitArrays) -> None:
        n = len(split)
        shapes = {
            "text_bert": split.text_bert.shape,
            "audio": split.audio.shape,
            "vision": split.vision.shape,
        }
        expected = {
            "text_bert": (n, 3, 50),
            "audio": (n, 50, 74),
            "vision": (n, 50, 35),
        }
        if shapes != expected:
            raise ValueError("unexpected shapes in %s: %r" % (name, shapes))
        for field in (split.raw_text, split.classification_labels, split.regression_labels):
            if len(field) != n:
                raise ValueError("inconsistent sample count in %s" % name)
        if not np.isin(split.classification_labels, [0, 1, 2]).all():
            raise ValueError("classification labels must be 0, 1, 2")
        if not np.isfinite(split.audio).all() or not np.isfinite(split.vision).all():
            raise ValueError("non-finite feature values in %s" % name)

    def __getitem__(self, split: str) -> SplitArrays:
        return self.splits[split]


@dataclass
class FeatureNormalizer:
    audio_mean: np.ndarray
    audio_std: np.ndarray
    vision_mean: np.ndarray
    vision_std: np.ndarray

    @staticmethod
    def _fit_modality(values: np.ndarray, observed: np.ndarray) -> tuple:
        weights = observed[..., None].astype(np.float64)
        count = float(weights.sum())
        if count == 0:
            raise ValueError("cannot fit normalizer without observed values")
        x = values.astype(np.float64, copy=False)
        mean = (x * weights).sum(axis=(0, 1)) / count
        variance = (((x - mean) ** 2) * weights).sum(axis=(0, 1)) / count
        std = np.sqrt(np.maximum(variance, 1e-12))
        std[std < 1e-6] = 1.0
        return mean.astype(np.float32), std.astype(np.float32)

    @classmethod
    def fit(cls, train: SplitArrays) -> "FeatureNormalizer":
        content = content_mask_from_bert(train.text_bert)
        audio_observed = content & np.any(train.audio != 0, axis=-1)
        vision_observed = content & np.any(train.vision != 0, axis=-1)
        audio_mean, audio_std = cls._fit_modality(train.audio, audio_observed)
        vision_mean, vision_std = cls._fit_modality(train.vision, vision_observed)
        return cls(audio_mean, audio_std, vision_mean, vision_std)

    def transform(self, values: np.ndarray, modality: str, observed: np.ndarray) -> np.ndarray:
        if modality == "audio":
            mean, std = self.audio_mean, self.audio_std
        elif modality == "vision":
            mean, std = self.vision_mean, self.vision_std
        else:
            raise ValueError("modality must be audio or vision")
        transformed = (np.asarray(values, dtype=np.float32) - mean) / std
        transformed[~np.asarray(observed, dtype=bool)] = 0.0
        return transformed.astype(np.float32, copy=False)

    def save(self, path: Path) -> None:
        np.savez(
            Path(path),
            audio_mean=self.audio_mean,
            audio_std=self.audio_std,
            vision_mean=self.vision_mean,
            vision_std=self.vision_std,
        )

    @classmethod
    def load(cls, path: Path) -> "FeatureNormalizer":
        with np.load(Path(path)) as values:
            return cls(*(values[name] for name in ("audio_mean", "audio_std", "vision_mean", "vision_std")))


class AlignedMultimodalDataset(Dataset):
    """PyTorch dataset with clean targets and in-memory contiguous corruption."""

    def __init__(
        self,
        arrays: SplitArrays,
        normalizer: FeatureNormalizer,
        sampler: Optional[BlockMaskSampler] = None,
        scenario: Optional[MaskScenario] = None,
        repeat: int = 0,
        dynamic_training: bool = False,
        clean_text_features: Optional[np.ndarray] = None,
        keep_bank: Optional[np.ndarray] = None,
        bank_index: int = 0,
    ) -> None:
        if dynamic_training and scenario is not None:
            raise ValueError("dynamic_training and an explicit scenario are mutually exclusive")
        if keep_bank is not None and sampler is not None:
            raise ValueError("keep_bank and sampler are mutually exclusive")
        self.arrays = arrays
        self.normalizer = normalizer
        self.sampler = sampler
        self.scenario = scenario
        self.repeat = int(repeat)
        self.dynamic_training = bool(dynamic_training)
        if clean_text_features is not None:
            if clean_text_features.shape[:2] != (len(arrays), 50):
                raise ValueError("clean_text_features must have shape (N, 50, D)")
        self.clean_text_features = clean_text_features
        if keep_bank is not None:
            keep_bank = np.asarray(keep_bank)
            if keep_bank.ndim != 4 or keep_bank.shape[1] != len(arrays):
                raise ValueError("keep_bank must have shape (repeats, N, 3, T)")
            if not 0 <= bank_index < keep_bank.shape[0]:
                raise IndexError(
                    "bank_index %d out of range (%d members)" % (bank_index, keep_bank.shape[0])
                )
        self.keep_bank = keep_bank
        self.bank_index = int(bank_index)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.arrays)

    def _keep_mask(
        self,
        sample_id: str,
        content: np.ndarray,
        original_observed: np.ndarray,
    ) -> tuple:
        if self.sampler is None:
            keep = np.ones_like(original_observed, dtype=bool)
            return keep, {"scenario": "clean"}
        if self.dynamic_training:
            return self.sampler.sample_training(sample_id, self.epoch, content, original_observed)
        if self.scenario is None:
            keep = np.ones_like(original_observed, dtype=bool)
            return keep, {"scenario": "clean"}
        return self.sampler.sample_scenario(
            sample_id,
            content,
            original_observed,
            self.scenario,
            repeat=self.repeat,
        )

    def __getitem__(self, index: int) -> MutableMapping[str, object]:
        sample_id = str(self.arrays.ids[index])
        clean_bert = self.arrays.text_bert[index].copy()
        content = content_mask_from_bert(clean_bert)
        original = original_observed_mask(
            clean_bert,
            self.arrays.audio[index],
            self.arrays.vision[index],
        )
        if self.keep_bank is not None:
            # Fixed bank member: the saved mask is authoritative, not resampled.
            keep = np.array(self.keep_bank[self.bank_index, index], dtype=bool)
            if keep.shape != original.shape:
                raise ValueError(
                    "mask bank member shape %r does not match original_observed %r"
                    % (keep.shape, original.shape)
                )
            # Re-assert the invariants so a hand-edited bank cannot corrupt
            # padding or natively absent positions.
            keep[~np.broadcast_to(content, keep.shape)] = True
            keep[~original] = True
            mask_metadata = BlockMaskSampler.describe(keep, content, original, "mask_bank")
        else:
            keep, mask_metadata = self._keep_mask(sample_id, content, original)
        final_observed = original & keep
        artificial_missing = original & ~keep

        clean_audio = self.normalizer.transform(self.arrays.audio[index], "audio", original[1])
        clean_vision = self.normalizer.transform(self.arrays.vision[index], "vision", original[2])
        damaged_bert = clean_bert.copy()
        damaged_audio = clean_audio.copy()
        damaged_vision = clean_vision.copy()
        damaged_bert[0, artificial_missing[0]] = UNK_ID
        damaged_audio[artificial_missing[1]] = 0.0
        damaged_vision[artificial_missing[2]] = 0.0

        requested_names = set(mask_metadata.get("requested_modalities", []))
        requested_modalities = np.asarray(
            [name in requested_names for name in ("text", "audio", "vision")], dtype=bool
        )

        result = {
            "sample_id": sample_id,
            "raw_text": str(self.arrays.raw_text[index]),
            "input_ids": torch.from_numpy(damaged_bert[0]).long(),
            "attention_mask": torch.from_numpy(damaged_bert[1]).long(),
            "token_type_ids": torch.from_numpy(damaged_bert[2]).long(),
            "clean_input_ids": torch.from_numpy(clean_bert[0]).long(),
            "audio": torch.from_numpy(damaged_audio),
            "vision": torch.from_numpy(damaged_vision),
            "clean_audio": torch.from_numpy(clean_audio),
            "clean_vision": torch.from_numpy(clean_vision),
            "content_mask": torch.from_numpy(content),
            "original_observed_mask": torch.from_numpy(original),
            "augmentation_keep_mask": torch.from_numpy(keep),
            "observed_mask": torch.from_numpy(final_observed),
            "artificial_missing_mask": torch.from_numpy(artificial_missing),
            "classification_label": torch.tensor(self.arrays.classification_labels[index], dtype=torch.long),
            "regression_label": torch.tensor(self.arrays.regression_labels[index], dtype=torch.float32),
            # Fixed-shape diagnostics remain safe for default DataLoader collation.
            "mask_scenario": str(mask_metadata.get("scenario", "clean")),
            "mask_requested_modalities": torch.from_numpy(requested_modalities),
            "mask_requested_rate": torch.tensor(mask_metadata.get("requested_rate", 0.0), dtype=torch.float32),
            "mask_requested_segments": torch.tensor(mask_metadata.get("requested_segments", 0), dtype=torch.long),
            "mask_synchronous": torch.tensor(mask_metadata.get("synchronous", True), dtype=torch.bool),
            "mask_realized_rate": torch.tensor(
                mask_metadata.get("realized_missing_rate", [0.0, 0.0, 0.0]), dtype=torch.float32
            ),
        }
        if self.clean_text_features is not None:
            # Copy the memmap slice so PyTorch owns a writable buffer.
            result["clean_text_features"] = torch.from_numpy(
                np.array(self.clean_text_features[index], dtype=np.float16, copy=True)
            )
        return result


def load_text_feature_cache(directory: Path, bundle: AlignedDataBundle) -> Dict[str, np.ndarray]:
    """Memory-map and validate frozen BERT features for all Attachment 2 splits."""

    directory = Path(directory)
    caches: Dict[str, np.ndarray] = {}
    for split_name, arrays in bundle.splits.items():
        path = directory / (split_name + ".npy")
        if not path.exists():
            raise FileNotFoundError(path)
        values = np.load(path, mmap_mode="r")
        if values.shape[0] != len(arrays) or values.shape[1] != 50:
            raise ValueError("cache shape does not match %s: %r" % (split_name, values.shape))
        caches[split_name] = values
    return caches


class Attachment3AlignedDataset(Dataset):
    """Read the 30 aligned missing-modality samples without restoring content."""

    def __init__(self, directory: Path, normalizer: FeatureNormalizer) -> None:
        self.directory = Path(directory)
        self.normalizer = normalizer
        self.samples: List[Dict[str, object]] = []
        files = sorted(self.directory.glob("*.pkl"))
        if not files:
            raise FileNotFoundError("no Attachment 3 PKL files found in %s" % self.directory)
        for path in files:
            with path.open("rb") as stream:
                outer = pickle.load(stream)
            sample = outer["test"] if "test" in outer else outer
            bert = np.asarray(sample["text_bert"])[0]
            audio = np.asarray(sample["audio"])[0]
            vision = np.asarray(sample["vision"])[0]
            if bert.shape != (3, 50) or audio.shape != (50, 74) or vision.shape != (50, 35):
                raise ValueError("unexpected Attachment 3 shape in %s" % path)
            if np.any(bert != bert.astype(np.int64)):
                raise ValueError("non-integer text_bert values in %s" % path)
            self.samples.append(
                {
                    "sample_id": path.stem.split("_")[-1],
                    "text_bert": bert.astype(np.int64),
                    "audio": audio.astype(np.float32),
                    "vision": vision.astype(np.float32),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> MutableMapping[str, object]:
        sample = self.samples[index]
        bert = np.asarray(sample["text_bert"]).copy()
        content = content_mask_from_bert(bert)
        original = original_observed_mask(bert, sample["audio"], sample["vision"])
        audio = self.normalizer.transform(sample["audio"], "audio", original[1])
        vision = self.normalizer.transform(sample["vision"], "vision", original[2])
        keep = np.ones_like(original, dtype=bool)
        missing = np.zeros_like(original, dtype=bool)
        return {
            "sample_id": str(sample["sample_id"]),
            "input_ids": torch.from_numpy(bert[0]).long(),
            "attention_mask": torch.from_numpy(bert[1]).long(),
            "token_type_ids": torch.from_numpy(bert[2]).long(),
            "clean_input_ids": torch.from_numpy(bert[0]).long(),
            "audio": torch.from_numpy(audio),
            "vision": torch.from_numpy(vision),
            "clean_audio": torch.from_numpy(audio),
            "clean_vision": torch.from_numpy(vision),
            "content_mask": torch.from_numpy(content),
            "original_observed_mask": torch.from_numpy(original),
            "augmentation_keep_mask": torch.from_numpy(keep),
            "observed_mask": torch.from_numpy(original),
            "artificial_missing_mask": torch.from_numpy(missing),
            "mask_scenario": "attachment3_native_missing",
            "mask_requested_modalities": torch.zeros(3, dtype=torch.bool),
            "mask_requested_rate": torch.tensor(0.0),
            "mask_requested_segments": torch.tensor(0),
            "mask_synchronous": torch.tensor(True),
            "mask_realized_rate": torch.zeros(3),
        }
