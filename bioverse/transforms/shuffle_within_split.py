"""Reorder scenes inside an existing split without changing its labels."""

from __future__ import annotations

import numpy as np

from ..transform import Transform
from ..utilities import config
from .scene_columns import iter_scenes, rebatch_scenes, split_from_labels, split_labels

# Intermediate columns used to build the chain. The released scene keeps the
# same fields the previous adapter wrote.
_PRIVATE_COLUMNS = (
    "molecule_domain_id",
    "molecule_seqres_ranges",
    "molecule_candidates",
    "molecule_ranges",
    "molecule_structure_path",
    "molecule_structure_origin",
)


class ShuffleWithinSplit(Transform):
    """Shuffle scenes inside each partition of an existing split.

    Partitions are emitted in ``train``, ``val``, ``test`` order. The shuffle
    inside a partition follows the order scenes already have, so callers that
    need the historical AlphaFold ProteinInvBench order should feed file order
    with local structures before API structures.

    Parameters
    ----------
    split : str
        Split column to read and rewrite. Defaults to the ProteinInvBench split.
    seed : int, optional
        Generator seed. The library seed is used when this is omitted.
    """

    def __init__(self, split: str = "ProteinInvBench_scene_split", seed: int | None = None):
        self.split = split
        self.seed = config.seed if seed is None else int(seed)

    def transform(self, batches, split, assets):
        key, labels = split_labels(split)
        if key != self.split and self.split in split.data:
            codes = np.asarray(split.data[self.split]).reshape(-1)
            names = split.names[self.split]
            labels = [names[int(code)] for code in codes]
            key = self.split
        scenes = [_without_private_columns(scene) for scene in iter_scenes(batches)]
        if len(scenes) != len(labels):
            raise ValueError(
                f"Split '{key}' has {len(labels)} scenes but the batches have {len(scenes)}"
            )
        if not scenes:
            raise ValueError("CATH domain residue ranges did not match any structures.")
        rng = np.random.default_rng(self.seed)
        order = []
        for partition in ("train", "val", "test"):
            bucket = [index for index, label in enumerate(labels) if label == partition]
            if not bucket:
                continue
            permutation = rng.permutation(len(bucket))
            order.extend(bucket[int(index)] for index in permutation)
        placed = set(order)
        order.extend(index for index in range(len(scenes)) if index not in placed)
        ordered_labels = [labels[index] for index in order]
        assets["mapping_summary"] = _mapping_summary(ordered_labels, assets)
        assets["split_sizes"] = {
            partition: ordered_labels.count(partition)
            for partition in ("train", "val", "test")
        }
        return (
            rebatch_scenes([scenes[index] for index in order]),
            split_from_labels(key, ordered_labels),
            assets,
        )


def _without_private_columns(scene):
    data = {
        key: value
        for key, value in scene.data.items()
        if key not in _PRIVATE_COLUMNS
    }
    return type(scene)(data, prefixes=list(scene.prefixes), resolution=scene.resolution)


def _mapping_summary(labels: list[str], assets) -> dict:
    skipped = assets.setdefault("skipped", {})
    for reason in ("no_domain", "no_uniprot", "no_alphafold"):
        skipped.setdefault(reason, [])
    kept = len(labels)
    return {
        "total": kept + sum(len(skipped[reason]) for reason in skipped),
        "mapped": kept,
        "mapped_local": int(assets.get("mapped_local", 0)),
        "mapped_api": int(assets.get("mapped_api", 0)),
        "skipped_no_domain": len(skipped["no_domain"]),
        "skipped_no_uniprot": len(skipped["no_uniprot"]),
        "skipped_no_alphafold": len(skipped["no_alphafold"]),
        "af_name": assets.get("af_name"),
        "af_version": assets.get("af_version"),
        "use_api_fallback": assets.get("use_api_fallback"),
        "api_workers": assets.get("api_workers"),
    }
