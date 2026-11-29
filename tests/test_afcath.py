"""End-to-end test for the D_AFCATH dataset config.

D_AFCATH recreates the ProteinInvBench CATH 4.2 dataset on AlphaFold
structures: a ``ProteinInvBenchAdapter`` followed by ``ResolveCathDomain``,
``ProjectRangesThroughSifts``, ``AttachAlphaFoldStructure``,
``ReplaceWithStructureFile``, and ``CropResiduesToRanges``.
"""

import json
import shutil
from pathlib import Path

from bioverse.transforms.scene_columns import scene_sequences, scene_values


def _chain_entry(name: str, seq: str, cath: list[str]) -> dict:
    coords = [[float(i), 0.0, 0.0] for i in range(len(seq))]
    return {
        "seq": seq,
        "coords": {"N": coords, "CA": coords, "C": coords, "O": coords},
        "num_chains": 1,
        "name": name,
        "CATH": cath,
    }


def _write_fixture(raw_path: Path, extra_chains: list[dict] = ()) -> None:
    invbench = raw_path / "ProteinInvBench" / "data" / "cath4.2"
    invbench.mkdir(parents=True)
    names = ["12as.A"] + [chain["name"] for chain in extra_chains]
    (invbench / "chain_set_splits.json").write_text(
        json.dumps({"train": names, "validation": [], "test": []})
    )
    # The dummy AlphaFold structure (UniProt P76011) starts "MGIIAWIIF...";
    # the CATH domain and chain sequence below match its first 9 residues
    # so ResolveCathDomain's closest-sequence-length pick is unambiguous.
    chains = [_chain_entry("12as.A", "MGIIAWIIF", ["3.30.930"]), *extra_chains]
    with (invbench / "chain_set.jsonl").open("w") as handle:
        for chain in chains:
            handle.write(json.dumps(chain) + "\n")

    sifts = raw_path / "SIFTS"
    sifts.mkdir()
    (sifts / "pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "12as,A,P76011,1,9,,9,1,9\n"
    )

    cath = raw_path / "CATH" / "v4_2_0"
    cath.mkdir(parents=True)
    (cath / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "12asA00\t1-9\n"
    )

    af_path = raw_path / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    af_path.mkdir(parents=True)
    shutil.copy(
        Path(__file__).parent / "dummy" / "dummy.pdb",
        af_path / "AF-P76011-F1-model_v4.pdb",
    )


def test_afcath_release(tmp_path, monkeypatch):
    from bioverse.factory import DatasetFactory
    from bioverse.utilities import config

    raw_path = tmp_path / "raw"
    _write_fixture(raw_path)
    monkeypatch.setattr(config, "raw_path", raw_path)
    monkeypatch.setattr(config, "dataset_path", tmp_path / "datasets")
    config.workers = 1

    dataset = DatasetFactory("D_AFCATH")
    batch = next(iter(dataset.shards))

    assert len(batch) == 1
    assert scene_values(batch.data["molecule_id"])[0] == "12as.A"
    assert scene_values(batch.data["molecule_uniprot"])[0] == "P76011"
    assert scene_values(batch.data["molecule_ranges"])[0] == "1-9"
    assert scene_sequences(batch.data["residue_label"])[0] == "MGIIAWIIF"

    split = dataset.split
    key = split.default
    label = split.names[key][int(split.data[key][0])]
    assert label == "train"


def test_afcath_drops_chain_with_no_cath_domain(tmp_path, monkeypatch):
    from bioverse.factory import DatasetFactory
    from bioverse.utilities import config

    raw_path = tmp_path / "raw"
    # "9xyz.B" has no CATH boundary entry, so it must be dropped while
    # "12as.A" (which does) survives to the end of the chain.
    _write_fixture(raw_path, extra_chains=[_chain_entry("9xyz.B", "ACDEFGH", ["1.1.1"])])
    monkeypatch.setattr(config, "raw_path", raw_path)
    monkeypatch.setattr(config, "dataset_path", tmp_path / "datasets")
    config.workers = 1

    dataset = DatasetFactory("D_AFCATH")
    batch = next(iter(dataset.shards))

    assert len(batch) == 1
    assert scene_values(batch.data["molecule_id"])[0] == "12as.A"
    assert dataset.assets["skipped"]["no_domain"] == ["9xyz.B"]
