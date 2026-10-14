"""Shared pytest fixtures for q2 tests.

Adds the repository root to sys.path so ``import q2`` works regardless of
the directory pytest is launched from, and re-exports the canonical fake
batch used by the existing smoke check.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from q2.smoke_model import fake_batch  # noqa: E402


@pytest.fixture
def fake_batch_fixture():
    """The canonical synthetic batch (batch_size=3, 50 steps)."""
    return fake_batch()
