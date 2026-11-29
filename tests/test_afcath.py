"""End-to-end tests for the ``D_AFCATH`` dataset (adapter + transform chain)."""

import shutil
from pathlib import Path

import pytest

from bioverse.factory import DatasetFactory
from bioverse.transforms.scene_columns import (
    parse_ranges,
    scene_sequences,
    scene_values,
)
from bioverse.utilities import config


def _write_raw_fixture(raw_path: Path) -> None:
    invbench = raw_path / "ProteinInvBench" / "data" / "cath4.2"
    invbench.mkdir(parents=True)
    (invbench / "chain_set_splits.json").write_text(
        '{"train": ["12as.A"], "validation": [], "test": ["9xyz.B"]}'
    )
    coords = {
        "N": [[0.0, 0.0, 0.0]] * 5,
        "CA": [[0.0, 0.0, 0.0]] * 5,
        "C": [[0.0, 0.0, 0.0]] * 5,
        "O": [[0.0, 0.0, 0.0]] * 5,
    }
    (invbench / "chain_set.jsonl").write_text(
        '{"name": "12as.A", "CATH": "1.1.1.1", "seq": "MGIIA", "coords": %s}\n'
        '{"name": "9xyz.B", "CATH": "1.1.1.1", "seq": "MGIIA", "coords": %s}\n'
        % (__import__("json").dumps(coords), __import__("json").dumps(coords))
    )

    sifts = raw_path / "SIFTS"
    sifts.mkdir()
    (sifts / "pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "12as,A,P76011,1,84,,84,1,84\n"
    )

    cath = raw_path / "CATH" / "v4_2_0"
    cath.mkdir(parents=True)
    # 9xyz.B has no entry: that chain has no resolvable CATH domain.
    (cath / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "12asA00\t10-50\n"
    )

    af_path = raw_path / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    af_path.mkdir(parents=True)
    shutil.copy(
        Path(__file__).parent / "dummy" / "dummy.pdb",
        af_path / "AF-P76011-F1-model_v4.pdb",
    )
    (raw_path / "AlphaFoldDB" / "api").mkdir(parents=True)


@pytest.fixture
def raw_path(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_raw_fixture(raw)
    monkeypatch.setattr(config, "raw_path", raw)
    monkeypatch.setattr(config, "dataset_path", tmp_path / "datasets")
    config.workers = 1
    return raw


def test_d_afcath_crops_resolved_chain_and_drops_unresolved(raw_path):
    dataset = DatasetFactory("D_AFCATH")

    assert dataset.assets["skipped"]["no_domain"] == ["9xyz.B"]
    assert dataset.assets["skipped"]["no_uniprot"] == []
    assert dataset.assets["skipped"]["no_alphafold"] == []

    shards = list(dataset.shards)
    assert sum(len(shard) for shard in shards) == 1
    batch = shards[0]

    assert scene_values(batch.data["molecule_id"]) == ["12as.A"]
    assert scene_values(batch.data["molecule_uniprot"]) == ["P76011"]
    assert parse_ranges(scene_values(batch.data["molecule_ranges"])[0]) == [(10, 50)]

    sequence = scene_sequences(batch.data["residue_label"])[0]
    assert len(sequence) == 41  # inclusive 10..50

    assert dataset.split.names[dataset.split.default] == ["train"]
