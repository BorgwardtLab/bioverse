"""Attach an AlphaFold structure file to each UniProt candidate list."""

from __future__ import annotations

import awkward as ak
import numpy as np

from ..data import Batch
from ..utilities import config, download, glob_delete
from ..utilities.id_mapping import build_alphafold_index, fetch_alphafold_structures
from .marked_filter import MarkedFilter
from .scene_columns import (
    format_ranges,
    iter_scenes,
    molecule_strings,
    parse_candidates,
    rebatch_scenes,
    scene_values,
    split_from_labels,
    split_labels,
)


class AttachAlphaFoldStructure(MarkedFilter):
    """Choose an AlphaFold file for each scene's UniProt candidates.

    Local Swiss-Prot files win. With ``api_fallback``, missing accessions are
    fetched once during ``fit`` and reused. Kept scenes are then ordered as
    local hits followed by API hits, which is the order the former adapter
    used before shuffling inside each split.

    Writes ``molecule_uniprot``, ``molecule_ranges``, ``molecule_structure_path``,
    ``molecule_structure_source``, and ``molecule_structure_origin``.
    """

    skip_reason = "no_alphafold"
    count_origin = True

    def __init__(
        self,
        name: str = "swissprot_pdb",
        version: str = "v4",
        api_fallback: bool = True,
        api_workers: int | None = None,
    ):
        self.name = name
        self.version = version
        self.api_fallback = api_fallback
        self.api_workers = api_workers
        self.local_index = {}
        self.api_index = {}

    def fit(self, batches, split, assets) -> None:
        af_path = config.raw_path / "AlphaFoldDB" / self.version / self.name
        if not af_path.exists() or not any(af_path.glob("AF-*")):
            base_url = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
            download(f"{base_url}/{self.name}_{self.version}.tar", af_path)
            glob_delete(str(af_path / "*.cif.gz"))
        self.local_index = build_alphafold_index(af_path, version=self.version)
        self.api_index = {}
        workers = self.api_workers or max(config.workers, 32)
        assets["af_name"] = self.name
        assets["af_version"] = self.version
        assets["use_api_fallback"] = self.api_fallback
        assets["api_workers"] = workers
        if not self.api_fallback:
            return
        missing = []
        for batch in batches:
            if "molecule_candidates" not in batch.data:
                continue
            for payload in scene_values(batch.data["molecule_candidates"]):
                candidates = parse_candidates(payload)
                if candidates and not any(
                    uniprot in self.local_index for uniprot, _ranges in candidates
                ):
                    missing.extend(uniprot for uniprot, _ranges in candidates)
        self.api_index = fetch_alphafold_structures(
            missing, config.raw_path / "AlphaFoldDB" / "api", workers=workers
        )

    def transform_batch(self, batch: Batch) -> Batch:
        if len(batch) == 0:
            return batch
        flags = []
        uniprots = []
        ranges = []
        paths = []
        origins = []
        for payload in scene_values(batch.data["molecule_candidates"]):
            chosen = self._choose(parse_candidates(payload))
            if chosen is None:
                flags.append(False)
                uniprots.append("")
                ranges.append("")
                paths.append("")
                origins.append("")
                continue
            uniprot, range_pairs, path, origin = chosen
            flags.append(True)
            uniprots.append(uniprot)
            ranges.append(format_ranges(range_pairs))
            paths.append(str(path))
            origins.append(origin)
        data = dict(batch.data)
        data["molecule_uniprot"] = molecule_strings(uniprots)
        data["molecule_ranges"] = molecule_strings(ranges)
        data["molecule_structure_path"] = molecule_strings(paths)
        data["molecule_structure_source"] = molecule_strings(
            ["alphafold" if flag else "" for flag in flags]
        )
        data["molecule_structure_origin"] = molecule_strings(origins)
        data["scene_filter"] = ak.Array(np.asarray(flags, dtype=bool))
        return Batch(data, prefixes=list(batch.prefixes), resolution=batch.resolution)

    def _choose(self, candidates):
        for origin, index in (("local", self.local_index), ("api", self.api_index)):
            for uniprot, ranges in candidates:
                path = index.get(uniprot)
                if path is not None:
                    return uniprot, ranges, path, origin
        return None

    def __call__(self, batches, split, assets):
        batches, split, assets = super().__call__(batches, split, assets)
        return self._locals_then_api(batches, split, assets)

    def _locals_then_api(self, batches, split, assets):
        _key, labels = split_labels(split)
        scenes = list(iter_scenes(batches))
        if len(scenes) != len(labels):
            raise ValueError(
                f"Split has {len(labels)} scenes but the batches have {len(scenes)}"
            )
        origins = [
            str(scene_values(scene.data["molecule_structure_origin"])[0])
            for scene in scenes
        ]
        order = [i for i, origin in enumerate(origins) if origin == "local"]
        order.extend(i for i, origin in enumerate(origins) if origin != "local")
        ordered_labels = [labels[i] for i in order]
        return (
            rebatch_scenes([scenes[i] for i in order]),
            split_from_labels(split.default, ordered_labels),
            assets,
        )
