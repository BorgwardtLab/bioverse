import json
import shutil
from pathlib import Path

from bioverse.factory import DatasetFactory
from bioverse.transforms.scene_columns import parse_ranges, scene_sequences, scene_values
from bioverse.utilities import config


def _protein_invbench_record(name: str, seq: str, cath: str) -> dict:
    coords = {
        atom: [[float(index), float(index), float(index)] for index in range(1, len(seq) + 1)]
        for atom in ("N", "CA", "C", "O")
    }
    return {"name": name, "seq": seq, "coords": coords, "num_chains": 1, "CATH": [cath]}


def test_afcath_dataset_release(tmp_path, monkeypatch):
    raw_path = tmp_path / "raw"
    invbench = raw_path / "ProteinInvBench" / "data" / "cath4.2"
    invbench.mkdir(parents=True)
    record = _protein_invbench_record("1abc.A", "ACDEFGHIK", "1.10.8")
    (invbench / "chain_set.jsonl").write_text(json.dumps(record) + "\n")
    (invbench / "chain_set_splits.json").write_text(
        json.dumps({"train": [], "validation": ["1abc.A"], "test": []})
    )

    sifts = raw_path / "SIFTS"
    sifts.mkdir()
    (sifts / "pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "1abc,A,P00963,1,9,1,9,1,9\n"
    )

    cath = raw_path / "CATH" / "v4_2_0"
    cath.mkdir(parents=True)
    (cath / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "1abcA00\t2-4,7-8\n"
    )

    af_path = raw_path / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    af_path.mkdir(parents=True)
    shutil.copy(
        Path(__file__).parent / "dummy" / "dummy.pdb",
        af_path / "AF-P00963-F1-model_v4.pdb",
    )

    monkeypatch.setattr(config, "raw_path", raw_path)
    monkeypatch.setattr(config, "dataset_path", tmp_path / "datasets")
    config.workers = 1

    dataset = DatasetFactory("D_AFCATH")
    batch = next(iter(dataset.shards))

    assert len(batch) == 1
    assert dataset.split.names[dataset.split.default] == ["val"]
    assert scene_values(batch.data["molecule_id"]) == ["1abc.A"]
    assert scene_values(batch.data["molecule_uniprot"]) == ["P00963"]
    assert scene_values(batch.data["molecule_structure_origin"]) == ["local"]
    assert parse_ranges(scene_values(batch.data["molecule_ranges"])[0]) == [(2, 4), (7, 8)]
    assert scene_sequences(batch.data["residue_label"]) == ["GIIII"]
