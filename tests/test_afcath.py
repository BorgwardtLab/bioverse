import json
import shutil
from pathlib import Path

import awkward as ak
import pytest

from bioverse.data import Assets, Split
from bioverse.factory import _load_config
from bioverse.transforms import (
    AttachAlphaFoldStructure,
    CropResiduesToRanges,
    ProjectRangesThroughSifts,
    ReplaceWithStructureFile,
    ResolveCathDomain,
    ShuffleWithinSplit,
)
from bioverse.transforms.scene_columns import scene_sequences, scene_values
from bioverse.utilities import config

FIXTURE = Path(__file__).parent / "dummy" / "dummy.pdb"


@pytest.fixture(autouse=True)
def workers(monkeypatch):
    monkeypatch.setattr(config, "workers", 1)


def _write_invbench(path: Path, names: list[str], partitions: dict[str, str]) -> None:
    cath = path / "ProteinInvBench/data/cath4.2"
    cath.mkdir(parents=True)
    entries = [
        {
            "name": name,
            "seq": "ACDEFGHIK",
            "CATH": ["3.30.70"],
            "coords": {
                key: [[0.0, 0.0, 0.0]] * 9
                for key in ("N", "CA", "C", "O")
            },
            "num_chains": 1,
        }
        for name in names
    ]
    with (cath / "chain_set.jsonl").open("w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    split = {partition: [] for partition in ("train", "validation", "test")}
    for name, partition in partitions.items():
        split[partition if partition != "val" else "validation"].append(name)
    (cath / "chain_set_splits.json").write_text(json.dumps(split))


def _write_reference_tables(path: Path) -> None:
    (path / "SIFTS").mkdir()
    (path / "SIFTS/pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "12AS,A,P00963,1,9,,9,1,9\n"
    )
    cath = path / "CATH/v4_2_0"
    cath.mkdir(parents=True)
    (cath / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "12asA00\t1-9\n"
    )


def _adapter_batch(name: str):
    from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter

    batches, split, assets = ProteinInvBenchAdapter.download(sort=False)
    batches = list(batches)
    assert any(scene_values(batch.data["molecule_id"])[0] == name for batch in batches)
    return batches, split, assets


def test_factory_definitions():
    dataset_cfg = _load_config("D_AFCATH", "datasets")
    benchmark_cfg = _load_config("B_AFCATH", "benchmarks")
    assert dataset_cfg["name"] == "D_AFCATH"
    assert dataset_cfg["adapter"]["ProteinInvBenchAdapter"]["sort"] is False
    assert benchmark_cfg["dataset"] == "D_AFCATH"
    transform_names = [next(iter(item)) for item in dataset_cfg["transforms"]]
    assert transform_names[:2] == ["ResolveCathDomain", "ProjectRangesThroughSifts"]


def test_afcath_mapping_chain(tmp_path, monkeypatch):
    raw_path = tmp_path / "raw"
    af_path = raw_path / "AlphaFoldDB/v4/swissprot_pdb"
    af_path.mkdir(parents=True)
    shutil.copy(FIXTURE, af_path / "AF-P00963-F1-model_v4.pdb")
    _write_invbench(raw_path, ["12as.A"], {"12as.A": "train"})
    _write_reference_tables(raw_path)
    monkeypatch.setattr(config, "raw_path", raw_path)

    batches, split, assets = _adapter_batch("12as.A")
    chain = [
        ResolveCathDomain(pick="closest_sequence_length"),
        ProjectRangesThroughSifts(),
        AttachAlphaFoldStructure(api_fallback=False),
        ReplaceWithStructureFile(),
        CropResiduesToRanges(),
        ShuffleWithinSplit(seed=0),
    ]
    for transform in chain:
        batches, split, assets = transform(batches, split, assets)
    batch = next(iter(batches))
    scene = batch[0:1]
    assert scene_values(scene.data["molecule_id"]) == ["12as.A"]
    assert scene_values(scene.data["molecule_uniprot"]) == ["P00963"]
    sequence = scene_sequences(scene.data["residue_label"])[0]
    assert sequence
    assert split.names[split.default] == ["train"]

