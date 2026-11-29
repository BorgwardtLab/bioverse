import shutil
from pathlib import Path
from unittest.mock import patch

import awkward as ak
import pytest

from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
from bioverse.factory import TransformFactory, _load_config
from bioverse.transform import Compose
from bioverse.transforms.attach_alpha_fold_structure import AttachAlphaFoldStructure
from bioverse.transforms.crop_residues_to_ranges import (
    CropResiduesToRanges,
    crop_record_to_ranges,
)
from bioverse.transforms.project_ranges_through_sifts import ProjectRangesThroughSifts
from bioverse.transforms.replace_with_structure_file import ReplaceWithStructureFile
from bioverse.transforms.resolve_cath_domain import ResolveCathDomain
from bioverse.transforms.shuffle_within_split import ShuffleWithinSplit
from bioverse.utilities.id_mapping import (
    alphafold_candidates,
    build_alphafold_index,
    cath_domains_for_chain,
    fetch_alphafold_structure,
    fetch_alphafold_structures,
    load_cath_domain_boundaries,
    load_sifts_segments,
    map_seqres_range,
    parse_cath_boundary_line,
    parse_invbench_name,
    resolve_alphafold_structure,
    resolve_invbench_domain_mapping,
)


def test_parse_invbench_name():
    assert parse_invbench_name("12as.A") == ("12AS", "A")
    assert parse_invbench_name("2fyz.A") == ("2FYZ", "A")


def test_build_alphafold_index(tmp_path):
    pdb_path = tmp_path / "AF-P00963-F1-model_v4.pdb"
    pdb_path.write_text("END\n")
    index = build_alphafold_index(tmp_path, version="v4")
    assert index["P00963"] == pdb_path

    gz_path = tmp_path / "AF-P01000-F1-model_v4.pdb.gz"
    gz_path.write_text("END\n")
    index = build_alphafold_index(tmp_path, version="v4")
    assert index["P01000"] == gz_path


def test_alphafold_candidates():
    sifts = {("12AS", "A"): ["P00963", "P00000"]}
    index = {"P00963": Path("/tmp/AF-P00963-F1-model_v4.pdb")}
    candidates = alphafold_candidates("12as", "A", sifts, index)
    assert candidates == [("P00963", index["P00963"])]


def test_fetch_alphafold_structure_uses_cache(tmp_path):
    cached = tmp_path / "AF-Q8DIT2-F1-model_v6.pdb"
    shutil.copy(Path(__file__).parent / "dummy" / "dummy.pdb", cached)
    assert fetch_alphafold_structure("Q8DIT2", tmp_path) == cached


def test_fetch_alphafold_structure_downloads_direct_url(tmp_path):
    pdb_bytes = (Path(__file__).parent / "dummy" / "dummy.pdb").read_bytes()

    class FakeResponse:
        status_code = 200
        content = pdb_bytes

    with patch(
        "bioverse.utilities.id_mapping._get_session"
    ) as mock_session:
        mock_session.return_value.get.return_value = FakeResponse()
        path = fetch_alphafold_structure("Q8DIT2", tmp_path)

    assert path == tmp_path / "AF-Q8DIT2-F1-model_v6.pdb"
    assert path.exists()


def test_fetch_alphafold_structures_bulk(tmp_path):
    cached = tmp_path / "AF-P00963-F1-model_v6.pdb"
    shutil.copy(Path(__file__).parent / "dummy" / "dummy.pdb", cached)
    pdb_bytes = cached.read_bytes()

    class FakeResponse:
        status_code = 200
        content = pdb_bytes

    with patch(
        "bioverse.utilities.id_mapping._get_session"
    ) as mock_session:
        mock_session.return_value.get.return_value = FakeResponse()
        index = fetch_alphafold_structures(
            ["P00963", "Q8DIT2"], tmp_path, workers=2
        )

    assert index["P00963"] == cached
    assert index["Q8DIT2"] == tmp_path / "AF-Q8DIT2-F1-model_v6.pdb"


def test_resolve_alphafold_structure_prefers_local(tmp_path):
    local = tmp_path / "local" / "AF-P00963-F1-model_v4.pdb"
    local.parent.mkdir(parents=True)
    local.write_text("END\n")
    index = {"P00963": local}
    api_cache = tmp_path / "api"
    resolved = resolve_alphafold_structure("P00963", index, api_cache)
    assert resolved == (local, "local")


@pytest.fixture
def afcath_fixture(tmp_path, monkeypatch):
    from bioverse.utilities import config

    raw_path = tmp_path / "raw"
    invbench_path = raw_path / "ProteinInvBench" / "data" / "cath4.2"
    invbench_path.mkdir(parents=True)
    (invbench_path / "chain_set_splits.json").write_text(
        '{"train": ["12as.A"], "validation": [], "test": []}'
    )
    backbone = ",".join(["[0,0,0]"] * 9)
    (invbench_path / "chain_set.jsonl").write_text(
        '{"name": "12as.A", "seq": "ACDEFGHIK", "CATH": ["3.30.930"], '
        f'"coords": {{"N": [{backbone}], "CA": [{backbone}], "C": [{backbone}], "O": [{backbone}]}}}}\n'
    )

    sifts_path = raw_path / "SIFTS"
    sifts_path.mkdir(parents=True)
    (sifts_path / "pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "12as,A,P00963,1,9,,9,1,9\n"
    )

    af_path = raw_path / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    af_path.mkdir(parents=True)
    shutil.copy(
        Path(__file__).parent / "dummy" / "dummy.pdb",
        af_path / "AF-P00963-F1-model_v4.pdb",
    )

    cath_path = raw_path / "CATH" / "v4_2_0"
    cath_path.mkdir(parents=True)
    (cath_path / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "12asA00\t1-9\n"
    )

    monkeypatch.setattr(config, "raw_path", raw_path)
    return raw_path


def run_afcath(api_workers=1, api_fallback=True):
    """The D_AFCATH chain, with the same seed and file order as the old adapter."""
    batches, split, assets = ProteinInvBenchAdapter.download(sort=False)
    pipeline = Compose(
        ResolveCathDomain(pick="closest_sequence_length"),
        ProjectRangesThroughSifts(),
        AttachAlphaFoldStructure(
            name="swissprot_pdb",
            version="v4",
            api_fallback=api_fallback,
            api_workers=api_workers,
        ),
        ReplaceWithStructureFile(),
        CropResiduesToRanges(),
        ShuffleWithinSplit(split="ProteinInvBench_scene_split"),
    )
    return pipeline(batches, split, assets)


def test_dataset_config_uses_the_transform_chain():
    cfg = _load_config("D_AFCATH", "datasets")
    assert cfg["adapter"]["ProteinInvBenchAdapter"]["sort"] is False
    pipeline = TransformFactory(cfg["transforms"])
    assert [type(step).__name__ for step in pipeline.transforms] == [
        "ResolveCathDomain",
        "ProjectRangesThroughSifts",
        "AttachAlphaFoldStructure",
        "ReplaceWithStructureFile",
        "CropResiduesToRanges",
        "ShuffleWithinSplit",
    ]


def test_pipeline_maps_invbench_to_alphafold(afcath_fixture):
    from bioverse.utilities import config

    config.workers = 1
    batches, split, assets = run_afcath(api_workers=1)
    batch = next(iter(batches))

    assert assets["mapping_summary"]["mapped"] == 1
    assert assets["mapping_summary"]["mapped_local"] == 1
    assert batch.data["molecule_id"][0][0][0] == "12as.A"
    assert batch.data["molecule_uniprot"][0][0][0] == "P00963"
    assert batch.data["molecule_structure_source"][0][0][0] == "alphafold"
    assert "molecule_structure_path" not in batch.data
    assert "molecule_structure_origin" not in batch.data
    assert len(batch.data["residue_label"][0][0][0][0]) == 9
    assert (
        split.names["ProteinInvBench_scene_split"][
            split.data["ProteinInvBench_scene_split"][0]
        ]
        == "train"
    )


def test_pipeline_api_fallback(afcath_fixture):
    from bioverse.utilities import config

    config.workers = 1
    api_cache = afcath_fixture / "AlphaFoldDB/api"
    api_cache.mkdir(parents=True)
    shutil.copy(
        Path(__file__).parent / "dummy" / "dummy.pdb",
        api_cache / "AF-P00963-F1-model_v6.pdb",
    )

    invbench_path = afcath_fixture / "ProteinInvBench/data/cath4.2/chain_set.jsonl"
    backbone = ",".join(["[0,0,0]"] * 8)
    invbench_path.write_text(
        '{"name": "12as.A", "seq": "WRONGSEQ", "CATH": ["3.30.930"], '
        f'"coords": {{"N": [{backbone}], "CA": [{backbone}], "C": [{backbone}], "O": [{backbone}]}}}}\n'
    )

    local_path = afcath_fixture / "AlphaFoldDB/v4/swissprot_pdb/AF-P00963-F1-model_v4.pdb"
    local_path.unlink()

    batches, split, assets = run_afcath(api_workers=1)
    batch = next(iter(batches))
    assert assets["mapping_summary"]["mapped"] == 1
    assert assets["mapping_summary"]["mapped_api"] == 1
    assert batch.data["molecule_id"][0][0][0] == "12as.A"
    assert len(batch.data["residue_label"][0][0][0][0]) == 9


def test_pipeline_matches_historical_order_and_skips(afcath_fixture):
    """Local hits stay ahead of API hits, then each split is shuffled as before."""
    import json

    import numpy as np

    from bioverse.utilities import config

    config.workers = 1
    raw = afcath_fixture
    records = []
    for name in ("12as.A", "1abc.A", "1xyz.A", "9zzz.A", "8bad.A"):
        records.append(
            {
                "name": name,
                "seq": "ACDEFGHIK",
                "CATH": ["3.30.930"],
                "coords": {
                    "N": [[0, 0, 0]] * 9,
                    "CA": [[0, 0, 0]] * 9,
                    "C": [[0, 0, 0]] * 9,
                    "O": [[0, 0, 0]] * 9,
                },
            }
        )
    inv = raw / "ProteinInvBench" / "data" / "cath4.2"
    (inv / "chain_set.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    (inv / "chain_set_splits.json").write_text(
        json.dumps(
            {
                "train": ["12as.A", "1abc.A", "8bad.A"],
                "validation": ["1xyz.A"],
                "test": ["9zzz.A"],
            }
        )
    )
    (raw / "SIFTS" / "pdb_chain_uniprot.csv").write_text(
        "PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END\n"
        "12as,A,P00963,1,9,,9,1,9\n"
        "1abc,A,P00001,1,9,,9,1,9\n"
        "1xyz,A,P00963,1,9,,9,1,9\n"
        "9zzz,A,P00002,1,9,,9,1,9\n"
    )
    af = raw / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    dummy = Path(__file__).parent / "dummy" / "dummy.pdb"
    shutil.copy(dummy, af / "AF-P00002-F1-model_v4.pdb")
    api = raw / "AlphaFoldDB" / "api"
    api.mkdir(parents=True, exist_ok=True)
    shutil.copy(dummy, api / "AF-P00001-F1-model_v6.pdb")
    (raw / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "12asA00\t1-9\n1abcA00\t1-9\n1xyzA00\t1-9\n9zzzA00\t1-9\n"
    )

    batches, split, assets = run_afcath(api_workers=1)
    found = []
    for batch in batches:
        for node in ak.to_list(batch.data["molecule_id"]):
            while isinstance(node, list) and len(node) == 1:
                node = node[0]
            found.append(str(node))
    labels = [
        split.names[split.default][int(code)]
        for code in np.asarray(split.data[split.default]).reshape(-1)
    ]
    rng = np.random.default_rng(config.seed)
    train = ["12as.A", "1abc.A"]
    train = [train[int(index)] for index in rng.permutation(len(train))]
    assert found == train + ["1xyz.A", "9zzz.A"]
    assert labels == ["train", "train", "val", "test"]
    assert assets["mapping_summary"]["total"] == 5
    assert assets["mapping_summary"]["mapped"] == 4
    assert assets["mapping_summary"]["mapped_local"] == 3
    assert assets["mapping_summary"]["mapped_api"] == 1
    assert assets["skipped"]["no_domain"] == ["8bad.A"]


def test_parse_cath_boundary_line():
    assert parse_cath_boundary_line("12asA00\t4-330") == ("12asA00", [(4, 330)])
    assert parse_cath_boundary_line("10gsA01\t2-78,187-208") == (
        "10gsA01",
        [(2, 78), (187, 208)],
    )
    assert parse_cath_boundary_line("# comment") is None


def test_resolve_invbench_domain_mapping_picks_matching_domain():
    from bioverse.utilities.id_mapping import SiftsSegment

    sifts = {
        ("12AS", "A"): [SiftsSegment("P00963", 1, 330, 1, 330)],
    }
    boundaries = {
        "12asA01": [(1, 100)],
        "12asA02": [(101, 300)],
        "12asB00": [(1, 50)],
    }
    assert cath_domains_for_chain("12AS", "A", boundaries) == ["12asA01", "12asA02"]
    mapped = resolve_invbench_domain_mapping(
        "12as.A", sifts, boundaries, seq="X" * 100
    )
    assert mapped == [("P00963", [(1, 100)])]
    mapped = resolve_invbench_domain_mapping(
        "12as.A", sifts, boundaries, seq="X" * 200
    )
    assert mapped == [("P00963", [(101, 300)])]


def test_map_seqres_range_projects_to_uniprot():
    from bioverse.utilities.id_mapping import SiftsSegment

    segments = [SiftsSegment("P00963", 1, 330, 10, 339)]
    assert map_seqres_range(4, 9, segments) == [("P00963", 13, 18)]


def test_load_sifts_segments_and_cath_boundaries(afcath_fixture):
    segments = load_sifts_segments()
    assert segments[("12AS", "A")][0].uniprot == "P00963"
    assert segments[("12AS", "A")][0].sp_beg == 1
    assert segments[("12AS", "A")][0].sp_end == 9
    boundaries = load_cath_domain_boundaries()
    assert boundaries["12asA00"] == [(1, 9)]


def test_crop_record_to_ranges(afcath_fixture):
    from bioverse.processors import PdbProcessor

    pdb_path = afcath_fixture / "AlphaFoldDB/v4/swissprot_pdb/AF-P00963-F1-model_v4.pdb"
    record = PdbProcessor.process_file(pdb_path)
    cropped = crop_record_to_ranges(record, [(1, 9)])
    assert cropped is not None
    assert len(ak.to_list(cropped["residue_number"][0, 0, 0])) == 9
    assert crop_record_to_ranges(record, [(1000, 1001)]) is None
