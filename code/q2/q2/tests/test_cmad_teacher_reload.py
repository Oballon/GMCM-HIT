"""Pin the teacher/student checkpoint key contract for B6 reload.

Guards three integration bugs found during full training:
1. TeacherWrapper must declare frozen prefixes so teacher checkpoints stay compact.
2. CmadLocalStudent must exclude BOTH bert registrations (bert_wrapper.bert and _inner_bert).
3. Reloading a TeacherWrapper-saved checkpoint into a bare CmadTeacher strips the "teacher." prefix.
"""

from __future__ import annotations

import torch
from torch import nn

from q2.checkpoint import compact_model_state
from q2.cmad_local.config import CmadConfig
from q2.cmad_local.teacher_model import CmadTeacher
from q2.cmad_local.wrapper import CmadLocalStudent
from q2.cmad_local.train_teacher import TeacherWrapper


class TinyBert(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.embeddings = nn.Sequential(nn.Linear(hidden, hidden))

    def forward(self, *args, **kwargs):
        ids = args[0] if args else kwargs["input_ids"]
        return torch.zeros(ids.shape[0], ids.shape[1], 16)


class RecordingTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = make_config()
        self.received_text_features = "unset"

    def forward(self, **kwargs):
        self.received_text_features = kwargs["text_features"]
        batch = kwargs["input_ids"].shape[0]
        return {
            "classification_logits": torch.zeros(batch, 3),
            "regression_prediction": torch.zeros(batch),
        }


def make_config() -> CmadConfig:
    return CmadConfig(d_l=32, num_heads=4, te_layers=1, depth=1, num_latents=4, latent_dim=32,
                      dropout_prob=0.1, TEXT_DIM=16, ACOUSTIC_DIM=74, VISUAL_DIM=35,
                      max_seq_length=50, freeze_bert=True)


def test_teacher_wrapper_excludes_bert_from_compact():
    teacher = CmadTeacher(make_config(), bert=TinyBert())
    wrapped = TeacherWrapper(teacher)
    state, prefixes = compact_model_state(wrapped)
    assert set(prefixes) == {"teacher.bert_wrapper.bert.", "teacher._inner_bert."}
    assert not any(k.startswith("teacher.bert_wrapper.bert.") or k.startswith("teacher._inner_bert.")
                   for k in state)
    assert any(k.startswith("teacher.perceiver_l.") for k in state)


def test_student_wrapper_excludes_both_bert_registrations():
    wrapper = CmadLocalStudent(make_config(), "dummy-bert-path", bert=TinyBert())
    state, prefixes = compact_model_state(wrapper)
    assert "student.bert_wrapper.bert." in prefixes
    assert "student._inner_bert." in prefixes
    assert not any(k.startswith("student.bert_wrapper.bert.") or k.startswith("student._inner_bert.")
                   for k in state)


def strip_teacher_prefix(checkpoint: dict) -> dict:
    """Mirror of the fix in train_student.load_teacher."""
    state = {key[len("teacher."):]: value for key, value in checkpoint["model_state"].items()}
    prefixes = tuple(key[len("teacher."):] for key in checkpoint.get("excluded_state_prefixes", ()))
    return state, prefixes


def test_teacher_checkpoint_reload_roundtrip():
    teacher = CmadTeacher(make_config(), bert=TinyBert())
    wrapped = TeacherWrapper(teacher)
    state, prefixes = compact_model_state(wrapped)
    checkpoint = {"model_state": state, "excluded_state_prefixes": prefixes}

    stripped, stripped_prefixes = strip_teacher_prefix(checkpoint)
    fresh = CmadTeacher(make_config(), bert=TinyBert())
    missing, unexpected = fresh.load_state_dict(stripped, strict=False)
    invalid = [name for name in missing if not any(name.startswith(p) for p in stripped_prefixes)]
    assert not invalid, "invalid missing: %r" % invalid[:5]
    assert not unexpected, "unexpected: %r" % unexpected[:5]
    # non-BERT params actually restored
    for key in ("perceiver_l.latents", "fusion_all.0.weight"):
        assert key in stripped


def test_teacher_wrapper_does_not_reuse_clean_cache_for_masked_text():
    teacher = RecordingTeacher()
    wrapped = TeacherWrapper(teacher)
    batch = {
        "input_ids": torch.ones(2, 50, dtype=torch.long),
        "attention_mask": torch.ones(2, 50, dtype=torch.long),
        "token_type_ids": torch.zeros(2, 50, dtype=torch.long),
        "audio": torch.zeros(2, 50, 74),
        "vision": torch.zeros(2, 50, 35),
        "clean_text_features": torch.randn(2, 50, 16),
        "artificial_missing_mask": torch.zeros(2, 3, 50, dtype=torch.bool),
    }

    wrapped(batch)
    assert teacher.received_text_features is batch["clean_text_features"]

    batch["artificial_missing_mask"][0, 0, 10:20] = True
    wrapped(batch)
    assert teacher.received_text_features is None

    batch["artificial_missing_mask"].zero_()
    batch["artificial_missing_mask"][0, 1, 10:20] = True
    wrapped(batch)
    assert teacher.received_text_features is batch["clean_text_features"]
