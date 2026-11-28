"""Project SEQRES ranges onto UniProt residue numbers."""

from __future__ import annotations

import awkward as ak
import numpy as np

from ..data import Batch
from ..utilities.id_mapping import (
    load_sifts_segments,
    parse_invbench_name,
    uniprot_ranges_for_segments,
)
from .marked_filter import MarkedFilter
from .scene_columns import (
    format_candidates,
    molecule_strings,
    parse_ranges,
    scene_values,
)


class ProjectRangesThroughSifts(MarkedFilter):
    """Map ``molecule_seqres_ranges`` through SIFTS onto UniProt coordinates.

    Writes ``molecule_candidates``, a JSON list of ``{uniprot, ranges}``
    objects. A chain whose ranges hit no SIFTS segment is dropped.
    """

    skip_reason = "no_uniprot"

    def __init__(self):
        self.segments = None

    def fit(self, batches, split, assets) -> None:
        self.segments = load_sifts_segments()

    def transform_batch(self, batch: Batch) -> Batch:
        if len(batch) == 0:
            return batch
        names = [str(value) for value in scene_values(batch.data["molecule_id"])]
        seqres = [
            parse_ranges(value)
            for value in scene_values(batch.data["molecule_seqres_ranges"])
        ]
        flags = []
        payloads = []
        for name, ranges in zip(names, seqres):
            pdb_id, chain = parse_invbench_name(name)
            mapped = uniprot_ranges_for_segments(
                ranges, self.segments.get((pdb_id, chain), [])
            )
            if not mapped:
                flags.append(False)
                payloads.append("")
            else:
                flags.append(True)
                payloads.append(format_candidates(mapped))
        data = dict(batch.data)
        data["molecule_candidates"] = molecule_strings(payloads)
        data["scene_filter"] = ak.Array(np.asarray(flags, dtype=bool))
        return Batch(data, prefixes=list(batch.prefixes), resolution=batch.resolution)
