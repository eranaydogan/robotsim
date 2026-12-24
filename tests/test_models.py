"""The committed models have to be the ones that the published results describe."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RECORD = json.loads((ROOT / "docs" / "results" / "phase3_runs.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_model_matches_every_recorded_repetition(seed):
    with zipfile.ZipFile(ROOT / "models" / f"ppo-s{seed}.zip") as archive:
        actual = hashlib.sha256(archive.read("policy.pth")).hexdigest()
    recorded = [
        run["policy_sha256"]
        for repetition in RECORD["repetitions"]
        for run in repetition["runs"]
        if run["seed"] == seed
    ]
    assert len(recorded) >= 2
    assert set(recorded) == {actual}
