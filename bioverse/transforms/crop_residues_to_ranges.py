"""Crop residue and atom columns to inclusive residue-number ranges."""

from __future__ import annotations

import awkward as ak
import numpy as np

from ..data import Batch
from .marked_filter import MarkedFilter
from .scene_columns import (
    combine_scenes,
    parse_ranges,
    scene_values,
    with_scene_axis,
    without_scene_axis,
)


def crop_record_to_ranges(record, ranges: list[tuple[int, int]]):
    """Keep residues whose numbers fall in ``ranges``.

    ``record`` is a field mapping or an Awkward record with the PDB nesting
    ``(frame, molecule, chain, residue)``. Returns ``None`` when nothing remains.
    """
    data = record if isinstance(record, dict) else {field: record[field] for field in record.fields}
    if not ranges:
        return None
    residue_numbers = np.asarray(ak.to_list(data["residue_number"][0, 0, 0]))
    mask = np.zeros(len(residue_numbers), dtype=bool)
    for start, end in ranges:
        mask |= (residue_numbers >= int(start)) & (residue_numbers <= int(end))
    if not mask.any():
        return None
    keep = np.flatnonzero(mask)
    cropped = dict(data)
    for key, value in data.items():
        prefix = key.split("_")[0]
        if prefix in {"residue", "atom"}:
            cropped[key] = value[:, :, :, keep]
    return cropped


class CropResiduesToRanges(MarkedFilter):
    """Crop each scene to the inclusive ranges in ``molecule_ranges``.

    Residue numbers are the UniProt numbers on an AlphaFold structure. Scenes
    whose crop is empty are dropped.
    """

    skip_reason = "no_domain"

    def transform_batch(self, batch: Batch) -> Batch:
        if len(batch) == 0:
            return batch
        range_text = scene_values(batch.data["molecule_ranges"])
        flags = []
        scenes = []
        for index, text in enumerate(range_text):
            scene = batch[index : index + 1]
            cropped = crop_record_to_ranges(
                without_scene_axis(scene), parse_ranges(text)
            )
            if cropped is None:
                flags.append(False)
                scenes.append(scene)
            else:
                flags.append(True)
                scenes.append(with_scene_axis(cropped))
        combined = combine_scenes(scenes)
        combined.data["scene_filter"] = ak.Array(np.asarray(flags, dtype=bool))
        return combined
