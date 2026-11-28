import json
from pathlib import Path

import pytest

from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
from bioverse.factory import TransformFactory
from bioverse.transforms.scene_columns import (
    iter_scenes,
    parse_ranges,
    scene_sequences,
    scene_values,
)
from bioverse.utilities import config, load


@pytest.fixture
def afcath_raw_path():
    experiments = Path(__file__).resolve().parents[2] / "bioverse-experiments"
    raw = experiments / "raw"
    if not raw.is_dir():
        pytest.skip("bioverse-experiments raw subsample not available")
    return raw


def test_d_afcath_pipeline(afcath_raw_path, monkeypatch):
    monkeypatch.setattr(config, "raw_path", afcath_raw_path)
    config.workers = 1

    cfg = load(Path(__file__).resolve().parents[1] / "bioverse" / "datasets" / "D_AFCATH.yaml")
    transforms = TransformFactory(cfg["transforms"])
    batches, split, assets = ProteinInvBenchAdapter.download(sort=False)
    batches, split, assets = transforms(batches, split, assets)

    scenes = list(iter_scenes(batches))
    assert len(scenes) == len(split.data[split.default])
    assert len(scenes) == 68

    for scene in scenes:
        data = scene.data
        uniprot = scene_values(data["molecule_uniprot"])[0]
        ranges = parse_ranges(scene_values(data["molecule_ranges"])[0])
        sequence = scene_sequences(data["residue_label"])[0]
        expected = sum(end - start + 1 for start, end in ranges)
        assert len(sequence) == expected
        assert uniprot
        assert data["molecule_structure_source"][0][0][0] == "alphafold"

    manifest = afcath_raw_path.parent / "dataset_manifest.jsonl"
    if manifest.is_file():
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        assert len(rows) == len(scenes)