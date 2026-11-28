import json
import shutil
from pathlib import Path

import awkward as ak

SEQ = "MGIIAWIIFDLIAGIIAKLIMPGRDGGGFFLTCILGIVGAVVGGWLATMFGIGGSISGFNLHSFLVAVVGAILVLGIFRLLRRE"


def _write_fixture(
    raw_path: Path, af_dir: Path, include_unresolvable: bool = False
) -> None:
    invbench = raw_path / "ProteinInvBench" / "data" / "cath4.2"
    invbench.mkdir(parents=True)
    coord = [[float(i), 0.0, 0.0] for i in range(len(SEQ))]
    items = [
        {
            "name": "dumy.A",
            "CATH": "1.10.10.10",
            "seq": SEQ,
            "coords": {"N": coord, "CA": coord, "C": coord, "O": coord},
        }
    ]
    train_names = ["dumy.A"]
    if include_unresolvable:
        # "nodm.A" has no CATH boundary entry below, so ResolveCathDomain
        # must drop it while keeping "dumy.A".
        items.append(
            {
                "name": "nodm.A",
                "CATH": "1.10.10.10",
                "seq": SEQ,
                "coords": {"N": coord, "CA": coord, "C": coord, "O": coord},
            }
        )
        train_names.append("nodm.A")
    (invbench / "chain_set_splits.json").write_text(
        json.dumps({"train": train_names, "validation": [], "test": []})
    )
    (invbench / "chain_set.jsonl").write_text(
        "\n".join(json.dumps(item) for item in items) + "\n"
    )

    sifts = raw_path / "SIFTS"
    sifts.mkdir()
    sifts_rows = ["PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END"]
    sifts_rows.append("dumy,A,P76011,1,84,1,84,1,84")
    if include_unresolvable:
        sifts_rows.append("nodm,A,P76011,1,84,1,84,1,84")
    (sifts / "pdb_chain_uniprot.csv").write_text("\n".join(sifts_rows) + "\n")

    cath = raw_path / "CATH" / "v4_2_0"
    cath.mkdir(parents=True)
    # The resolved CATH domain only spans a sub-range of the chain, so the
    # test also exercises SIFTS projection and residue cropping. "nodm.A"
    # intentionally has no matching domain entry.
    (cath / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "dumyA00\t10-40\n"
    )

    af_dir.mkdir(parents=True)
    shutil.copy(
        Path(__file__).parent / "dummy" / "dummy.pdb",
        af_dir / "AF-P76011-F1-model_v4.pdb",
    )


def test_d_afcath_release(tmp_path, monkeypatch):
    from bioverse.factory import DatasetFactory
    from bioverse.utilities import config

    raw_path = tmp_path / "raw"
    af_dir = raw_path / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    _write_fixture(raw_path, af_dir)

    monkeypatch.setattr(config, "raw_path", raw_path)
    monkeypatch.setattr(config, "dataset_path", tmp_path / "datasets")
    config.workers = 1

    dataset = DatasetFactory("D_AFCATH")

    assert dataset.split.names
    shards = list(dataset.shards)
    assert sum(len(shard) for shard in shards) == 1
    shard = shards[0]

    assert ak.to_list(shard.data["molecule_id"])[0][0][0] == "dumy.A"
    assert ak.to_list(shard.data["molecule_uniprot"])[0][0][0] == "P76011"

    residue_numbers = ak.to_list(shard.data["residue_number"])[0][0][0][0]
    residue_labels = ak.to_list(shard.data["residue_label"])[0][0][0][0]
    assert residue_numbers == list(range(10, 41))
    assert "".join(residue_labels) == SEQ[9:40]

    split_key = dataset.split.default
    label = dataset.split.names[split_key][int(dataset.split.data[split_key][0])]
    assert label == "train"


def test_d_afcath_drops_chain_without_cath_domain(tmp_path, monkeypatch):
    from bioverse.factory import DatasetFactory
    from bioverse.utilities import config

    raw_path = tmp_path / "raw"
    af_dir = raw_path / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    _write_fixture(raw_path, af_dir, include_unresolvable=True)

    monkeypatch.setattr(config, "raw_path", raw_path)
    monkeypatch.setattr(config, "dataset_path", tmp_path / "datasets")
    config.workers = 1

    dataset = DatasetFactory("D_AFCATH")
    shards = list(dataset.shards)
    molecule_ids = [
        name[0][0] for shard in shards for name in ak.to_list(shard.data["molecule_id"])
    ]
    assert molecule_ids == ["dumy.A"]
