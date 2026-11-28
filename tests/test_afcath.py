import json
import shutil
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from importlib import import_module

from bioverse.factory import TransformFactory, _load_config
from bioverse.transforms.scene_columns import (
    scene_sequences,
    scene_values,
    split_labels,
    without_scene_axis,
)


def _contiguous_ranges(numbers):
    ordered = sorted(int(value) for value in numbers)
    ranges = []
    start = end = ordered[0]
    for value in ordered[1:]:
        if value == end + 1:
            end = value
            continue
        ranges.append([start, end])
        start = end = value
    ranges.append([start, end])
    return ranges


@pytest.fixture
def afcath_raw(tmp_path, monkeypatch):
    from bioverse.utilities import config

    raw = tmp_path / "raw"
    invbench = raw / "ProteinInvBench/data/cath4.2"
    invbench.mkdir(parents=True)
    (invbench / "chain_set_splits.json").write_text(
        '{"train": ["12as.A"], "validation": [], "test": []}'
    )
    entry = {
        "name": "12as.A",
        "CATH": "12asA00",
        "seq": "MGTAWIIF",
        "coords": {
            "N": [[0, 0, 0]] * 8,
            "CA": [[1, 1, 1]] * 8,
            "C": [[2, 2, 2]] * 8,
            "O": [[3, 3, 3]] * 8,
        },
    }
    with (invbench / "chain_set.jsonl").open("w") as handle:
        handle.write(json.dumps(entry) + "\n")
    sifts = raw / "SIFTS"
    sifts.mkdir()
    (sifts / "pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "12as,A,P00963,1,8,,8,1,8\n"
    )
    cath = raw / "CATH/v4_2_0"
    cath.mkdir(parents=True)
    (cath / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "12asA00\t1-8\n"
    )
    af_path = raw / "AlphaFoldDB/v4/swissprot_pdb"
    af_path.mkdir(parents=True)
    shutil.copy(
        Path(__file__).parent / "dummy" / "dummy.pdb",
        af_path / "AF-P00963-F1-model_v4.pdb",
    )
    monkeypatch.setattr(config, "raw_path", raw)
    return raw


def test_d_afcath_config_transform_chain():
    cfg = _load_config("D_AFCATH", "datasets")
    names = []
    for step in cfg["transforms"]:
        names.append(next(iter(step)) if isinstance(step, dict) else step)
    assert names[:3] == [
        "ResolveCathDomain",
        "ProjectRangesThroughSifts",
        "AttachAlphaFoldStructure",
    ]
    assert "ReplaceWithStructureFile" in names
    assert names.index("ReplaceWithStructureFile") < names.index("CropResiduesToRanges")


def test_afcath_pipeline_maps_domain(afcath_raw):
    cfg = _load_config("D_AFCATH", "datasets")
    adapter_name, adapter_kwargs = next(iter(cfg["adapter"].items()))
    adapter_cls = getattr(import_module("bioverse.adapters"), adapter_name)
    batches, split, assets = adapter_cls.download(**(adapter_kwargs or {}))
    transforms = TransformFactory(cfg["transforms"])
    batches, split, assets = transforms(batches, split, assets)

    _key, labels = split_labels(split)
    assert labels == ["train"]
    batch = next(iter(batches))
    assert scene_values(batch.data["molecule_id"]) == ["12as.A"]
    assert scene_values(batch.data["molecule_uniprot"]) == ["P00963"]
    record = without_scene_axis(batch[0:1])
    residue_numbers = np.asarray(
        ak.to_list(record["residue_number"][0, 0, 0]), dtype=int
    )
    sequence = scene_sequences(batch.data["residue_label"])[0]
    assert len(sequence) == len(residue_numbers)
    assert _contiguous_ranges(residue_numbers.tolist())


def test_b_afcath_config_loads():
    cfg = _load_config("B_AFCATH", "benchmarks")
    assert cfg["name"] == "B_AFCATH"
    assert cfg["dataset"] == "D_AFCATH"
    assert cfg["task"] == "InverseFoldingTask"