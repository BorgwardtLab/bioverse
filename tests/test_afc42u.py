"""Tests for the D_AFC42U dataset: ProteinInvBench CATH 4.2 chains recreated
on cropped AlphaFold Swiss-Prot v4 structures.
"""

from __future__ import annotations

import json
import random
import signal
from pathlib import Path

import pytest

from bioverse.adapters.protein_inv_bench import ProteinInvBenchAdapter
from bioverse.transform import Compose
from bioverse.transforms.attach_alpha_fold_structure import AttachAlphaFoldStructure
from bioverse.transforms.crop_residues_to_ranges import CropResiduesToRanges
from bioverse.transforms.project_ranges_through_sifts import ProjectRangesThroughSifts
from bioverse.transforms.replace_with_structure_file import ReplaceWithStructureFile
from bioverse.transforms.resolve_cath_domain import ResolveCathDomain
from bioverse.transforms.scene_columns import (
    parse_ranges,
    scene_sequences,
    scene_values,
    split_labels,
)
from bioverse.utilities import config

AA3 = [
    "ALA", "GLY", "SER", "VAL", "LEU", "ILE", "PRO", "PHE", "TYR", "THR",
    "CYS", "ASN", "GLN", "LYS", "ARG", "HIS", "ASP", "GLU", "MET", "TRP",
]
THREE_TO_ONE = {
    "ALA": "A", "GLY": "G", "SER": "S", "VAL": "V", "LEU": "L", "ILE": "I",
    "PRO": "P", "PHE": "F", "TYR": "Y", "THR": "T", "CYS": "C", "ASN": "N",
    "GLN": "Q", "LYS": "K", "ARG": "R", "HIS": "H", "ASP": "D", "GLU": "E",
    "MET": "M", "TRP": "W",
}


def _make_alphafold_pdb(n_res: int, seed: int) -> str:
    """A minimal, cheap-to-parse stand-in for an AlphaFold model PDB file."""
    rng = random.Random(seed)
    lines = ["HEADER    SYNTHETIC ALPHAFOLD-LIKE TEST STRUCTURE"]
    atom_idx = 0
    x = 0.0
    resname = AA3[0]
    for res_i in range(1, n_res + 1):
        resname = rng.choice(AA3)
        for aname, dx, dy in (("N", 0.0, 0.0), ("CA", 1.0, 0.0), ("C", 2.0, 0.0), ("O", 2.0, 1.0)):
            atom_idx += 1
            bfac = 70.0 + (res_i % 20)
            lines.append(
                f"ATOM  {atom_idx:5d}  {aname:<3s}{resname:>4s} A{res_i:4d}    "
                f"{x + dx:8.3f}{dy:8.3f}{0.0:8.3f}{1.00:6.2f}{bfac:6.2f}          {aname[0]:>2s}"
            )
        x += 3.8
    lines.append(f"TER   {atom_idx + 1:5d}      {resname:>3s} A{n_res:4d}")
    lines.append("END")
    return "\n".join(lines) + "\n"


def _build_fixture(
    raw_path: Path,
    n_chains: int,
    size_range: tuple[int, int] = (50, 500),
    seed: int = 42,
) -> dict:
    """Write a synthetic raw/ tree shaped like the real ProteinInvBench inputs.

    Each chain gets its own CATH domain, SIFTS mapping, and local AlphaFold
    structure so the whole resolve -> sifts -> attach -> replace -> crop
    chain runs without any network access.
    """
    invbench = raw_path / "ProteinInvBench" / "data" / "cath4.2"
    invbench.mkdir(parents=True)
    sifts_dir = raw_path / "SIFTS"
    sifts_dir.mkdir(parents=True)
    cath_dir = raw_path / "CATH" / "v4_2_0"
    cath_dir.mkdir(parents=True)
    af_dir = raw_path / "AlphaFoldDB" / "v4" / "swissprot_pdb"
    af_dir.mkdir(parents=True)

    rng = random.Random(seed)
    chain_set = []
    split_lookup = {"train": [], "validation": [], "test": []}
    sifts_lines = ["PDB,CHAIN,SP_PRIMARY,RES_BEG,RES_END,PDB_BEG,PDB_END,SP_BEG,SP_END"]
    cath_lines = []
    expected = {}

    for i in range(1, n_chains + 1):
        name = f"z{i:03d}.A"
        pdb_id = f"z{i:03d}"
        uniprot = f"P{i:05d}"
        n_res = rng.randint(*size_range)
        pdb_text = _make_alphafold_pdb(n_res, seed=i)
        residues = [
            THREE_TO_ONE[line[17:21].strip()]
            for line in pdb_text.splitlines()
            if line.startswith("ATOM") and line[12:16].strip() == "CA"
        ]
        seq = "A" * n_res
        coords = {
            axis: [[0.0, 0.0, 0.0]] * n_res for axis in ("N", "CA", "C", "O")
        }
        chain_set.append(
            {"name": name, "seq": seq, "coords": coords, "CATH": ["1", "10", "287", "10"]}
        )
        bucket = "train" if i % 3 else ("validation" if i % 3 == 1 else "test")
        split_lookup[bucket].append(name)

        start = 1 + (i % 20)
        end = min(n_res, start + 30 + (i % 100))
        sifts_lines.append(f"{pdb_id},A,{uniprot},1,{n_res},1,{n_res},1,{n_res}")
        cath_lines.append(f"{pdb_id}A00\t{start}-{end}")
        (af_dir / f"AF-{uniprot}-F1-model_v4.pdb").write_text(pdb_text)

        expected[name] = {
            "split": {"train": "train", "validation": "val", "test": "test"}[bucket],
            "uniprot": uniprot,
            "sequence": "".join(residues[start - 1 : end]),
            "ranges": [[start, end]],
        }

    (invbench / "chain_set.jsonl").write_text(
        "\n".join(json.dumps(item) for item in chain_set) + "\n"
    )
    (invbench / "chain_set_splits.json").write_text(json.dumps(split_lookup))
    (sifts_dir / "pdb_chain_uniprot.csv").write_text("\n".join(sifts_lines) + "\n")
    (cath_dir / "cath-domain-boundaries-seqreschopping-v4_2_0.txt").write_text(
        "\n".join(cath_lines) + "\n"
    )
    return expected


def _run_pipeline(api_fallback: bool = False):
    batches, split, assets = ProteinInvBenchAdapter.download()
    pipeline = Compose(
        ResolveCathDomain(),
        ProjectRangesThroughSifts(),
        AttachAlphaFoldStructure(api_fallback=api_fallback),
        ReplaceWithStructureFile(),
        CropResiduesToRanges(),
    )
    return pipeline(batches, split, assets)


def test_full_chain_resolves_crops_and_splits(tmp_path, monkeypatch):
    expected = _build_fixture(tmp_path, n_chains=5)
    monkeypatch.setattr(config, "raw_path", tmp_path)
    config.workers = 1

    batches, split, assets = _run_pipeline()
    batches = list(batches)
    assert len(batches) == 1
    batch = batches[0]
    assert len(batch) == len(expected)

    _, labels = split_labels(split)
    names = scene_values(batch.data["molecule_id"])
    uniprots = scene_values(batch.data["molecule_uniprot"])
    seqs = scene_sequences(batch.data["residue_label"])
    ranges_text = scene_values(batch.data["molecule_ranges"])

    seen = set()
    for name, label, uniprot, seq, rtext in zip(names, labels, uniprots, seqs, ranges_text):
        name = str(name)
        seen.add(name)
        want = expected[name]
        assert label == want["split"]
        assert str(uniprot) == want["uniprot"]
        assert seq == want["sequence"]
        assert [list(pair) for pair in parse_ranges(rtext)] == want["ranges"]
    assert seen == set(expected)


def test_drops_chains_with_no_domain_uniprot_or_structure(tmp_path, monkeypatch):
    expected = _build_fixture(tmp_path, n_chains=4)
    names = sorted(expected)

    # No CATH domain at all for this chain.
    boundaries_path = (
        tmp_path / "CATH" / "v4_2_0" / "cath-domain-boundaries-seqreschopping-v4_2_0.txt"
    )
    pdb_id_no_domain = names[0].split(".")[0]
    lines = boundaries_path.read_text().splitlines()
    lines = [line for line in lines if not line.startswith(pdb_id_no_domain)]
    boundaries_path.write_text("\n".join(lines) + "\n")
    del expected[names[0]]

    # No SIFTS row for this chain, so it can never reach a UniProt accession.
    sifts_path = tmp_path / "SIFTS" / "pdb_chain_uniprot.csv"
    pdb_id_no_uniprot = names[1].split(".")[0]
    sifts_lines = sifts_path.read_text().splitlines()
    sifts_lines = [
        line for line in sifts_lines if not line.startswith(f"{pdb_id_no_uniprot},")
    ]
    sifts_path.write_text("\n".join(sifts_lines) + "\n")
    del expected[names[1]]

    # No local AlphaFold structure for this chain's accession.
    uniprot_no_structure = expected.pop(names[2])["uniprot"]
    af_path = (
        tmp_path / "AlphaFoldDB" / "v4" / "swissprot_pdb" / f"AF-{uniprot_no_structure}-F1-model_v4.pdb"
    )
    af_path.unlink()

    monkeypatch.setattr(config, "raw_path", tmp_path)
    config.workers = 1

    batches, split, assets = _run_pipeline(api_fallback=False)
    batches = list(batches)
    batch = batches[0] if batches else None
    kept = set(scene_values(batch.data["molecule_id"])) if batch is not None and len(batch) else set()
    assert kept == {names[3]}

    skipped = assets["skipped"]
    assert names[0] in skipped["no_domain"]
    assert names[1] in skipped["no_uniprot"]
    assert names[2] in skipped["no_alphafold"]


def test_many_scenes_complete_quickly(tmp_path, monkeypatch):
    """Regression guard for the with_scene_axis memory blow-up.

    Concatenating many cropped, variably-sized AlphaFold scenes used to
    require gigabytes of transient memory and effectively hang (see
    ``with_scene_axis`` in ``scene_columns.py``) because molecule-level
    columns carried unpacked, layered Awkward views through several
    pipeline stages. With packing in place this should finish in a few
    seconds even for dozens of differently-sized, differently-cropped
    chains.
    """
    _build_fixture(tmp_path, n_chains=60, size_range=(50, 500))
    monkeypatch.setattr(config, "raw_path", tmp_path)
    config.workers = 1

    def _on_timeout(signum, frame):
        raise TimeoutError("Pipeline did not complete in time; check with_scene_axis packing.")

    previous = signal.signal(signal.SIGALRM, _on_timeout)
    signal.alarm(45)
    try:
        batches, split, assets = _run_pipeline()
        batches = list(batches)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)

    total = sum(len(b) for b in batches)
    assert total == 60
