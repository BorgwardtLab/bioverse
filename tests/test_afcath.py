"""Tests for the D_AFCATH dataset: ProteinInvBench CATH 4.2 domains recreated
on cropped AlphaFold Swiss-Prot structures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def afcath_raw(tmp_path, monkeypatch):
    """Build a minimal raw/ tree for one chain and point config.raw_path at it."""
    from bioverse.utilities import config

    raw = tmp_path / "raw"

    dummy_pdb = Path(__file__).parent / "dummy" / "dummy.pdb"
    af_dir = raw / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    af_dir.mkdir(parents=True)
    shutil.copy(dummy_pdb, af_dir / "AF-P76011-F1-model_v4.pdb")

    # dummy.pdb (P76011) has 84 residues; residues 10-40 give this sequence.
    seq = "DLIAGIIAKLIMPGRDGGGFFLTCILGIVGA"
    assert len(seq) == 31
    n = len(seq)
    coords = {
        atom: [[float(i), float(i), float(i)] for i in range(n)]
        for atom in ("N", "CA", "C", "O")
    }

    invbench = raw / "ProteinInvBench" / "data" / "cath4.2"
    invbench.mkdir(parents=True)
    (invbench / "chain_set_splits.json").write_text(
        json.dumps({"train": ["dumy.A"], "validation": [], "test": []})
    )
    with open(invbench / "chain_set.jsonl", "w") as handle:
        handle.write(
            json.dumps(
                {
                    "name": "dumy.A",
                    "CATH": ["1.1.1"],
                    "seq": seq,
                    "coords": coords,
                    "num_chains": 1,
                }
            )
            + "\n"
        )

    sifts = raw / "SIFTS"
    sifts.mkdir()
    (sifts / "pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "dumy,A,P76011,1,84,1,84,1,84\n"
    )

    cath = raw / "CATH" / "v4_2_0"
    cath.mkdir(parents=True)
    (cath / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "dumyA00\t10-40\n"
    )

    monkeypatch.setattr(config, "raw_path", raw)
    monkeypatch.setattr(config, "dataset_path", tmp_path / "datasets")
    config.workers = 1
    return raw, seq


def test_afcath_release(afcath_raw):
    from bioverse.factory import DatasetFactory
    from bioverse.transforms.scene_columns import (
        parse_ranges,
        scene_sequences,
        scene_values,
    )

    _raw, expected_seq = afcath_raw
    dataset = DatasetFactory("D_AFCATH")
    shard = next(iter(dataset.shards))

    assert len(shard) == 1
    assert scene_values(shard.data["molecule_id"])[0] == "dumy.A"
    assert scene_values(shard.data["molecule_uniprot"])[0] == "P76011"
    assert scene_sequences(shard.data["residue_label"])[0] == expected_seq

    ranges = parse_ranges(scene_values(shard.data["molecule_ranges"])[0])
    assert ranges == [(10, 40)]

    split = dataset.split
    key = split.default
    label = split.names[key][int(split.data[key][0])]
    assert label == "train"


def test_afcath_drops_chain_with_no_alphafold_structure(afcath_raw):
    """A chain whose AlphaFold structure cannot be resolved is dropped, not invented.

    A second chain (``dumz.B``) has a resolvable CATH domain and SIFTS mapping
    but no matching local or API AlphaFold structure for its UniProt
    accession, so it must be dropped while the resolvable chain is kept.
    """
    from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
    from bioverse.transforms.attach_alpha_fold_structure import AttachAlphaFoldStructure
    from bioverse.transforms.project_ranges_through_sifts import ProjectRangesThroughSifts
    from bioverse.transforms.resolve_cath_domain import ResolveCathDomain
    from bioverse.transforms.scene_columns import scene_values

    raw, _expected_seq = afcath_raw
    invbench = raw / "ProteinInvBench" / "data" / "cath4.2"
    splits = json.loads((invbench / "chain_set_splits.json").read_text())
    splits["train"].append("dumz.B")
    (invbench / "chain_set_splits.json").write_text(json.dumps(splits))
    with open(invbench / "chain_set.jsonl", "a") as handle:
        handle.write(
            json.dumps(
                {
                    "name": "dumz.B",
                    "CATH": ["1.1.1"],
                    "seq": "AAA",
                    "coords": {
                        atom: [[0.0, 0.0, 0.0]] * 3 for atom in ("N", "CA", "C", "O")
                    },
                    "num_chains": 1,
                }
            )
            + "\n"
        )
    with open(raw / "SIFTS" / "pdb_chain_uniprot.csv", "a") as handle:
        handle.write("dumz,B,Q99999,1,3,1,3,1,3\n")
    with open(
        raw / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt",
        "a",
    ) as handle:
        handle.write("dumzB00\t1-3\n")

    batches, split, assets = ProteinInvBenchAdapter.download(sort=False)
    batches, split, assets = ResolveCathDomain()(batches, split, assets)
    batches, split, assets = ProjectRangesThroughSifts()(batches, split, assets)
    batches, split, assets = AttachAlphaFoldStructure(api_fallback=False)(
        batches, split, assets
    )

    kept = [name for batch in batches for name in scene_values(batch.data["molecule_id"])]
    assert kept == ["dumy.A"]
    assert "dumz.B" in assets["skipped"]["no_alphafold"]
