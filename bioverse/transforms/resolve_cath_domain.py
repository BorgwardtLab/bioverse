"""Attach a CATH domain id and its SEQRES ranges to each chain."""

from __future__ import annotations

import awkward as ak
import numpy as np

from ..data import Batch
from ..utilities.id_mapping import (
    cath_domains_for_chain,
    load_cath_domain_boundaries,
    parse_invbench_name,
    pick_cath_domain,
)
from .marked_filter import MarkedFilter
from .scene_columns import format_ranges, molecule_strings, scene_sequences, scene_values


class ResolveCathDomain(MarkedFilter):
    """Resolve ``molecule_id`` PDB chains to CATH domain boundaries.

    ``molecule_id`` values look like ``12as.A``. The domain id and its SEQRES
    ranges are written to ``molecule_domain_id`` and ``molecule_seqres_ranges``.
    Chains with no domain are dropped.

    Parameters
    ----------
    pick : {"closest_sequence_length", "first"}
        How to choose when a chain contains more than one domain.
        ``closest_sequence_length`` matches the ProteinInvBench convention:
        the domain whose SEQRES length is closest to the chain sequence.
    """

    skip_reason = "no_domain"

    def __init__(self, pick: str = "closest_sequence_length"):
        if pick not in {"closest_sequence_length", "first"}:
            raise ValueError(f"Unknown domain pick '{pick}'")
        self.pick = pick
        self.boundaries = None

    def fit(self, batches, split, assets) -> None:
        self.boundaries = load_cath_domain_boundaries()

    def transform_batch(self, batch: Batch) -> Batch:
        if len(batch) == 0:
            return batch
        names = [str(value) for value in scene_values(batch.data["molecule_id"])]
        sequences = scene_sequences(batch.data["residue_label"])
        flags = []
        domain_ids = []
        ranges = []
        for name, sequence in zip(names, sequences):
            pdb_id, chain = parse_invbench_name(name)
            found = cath_domains_for_chain(pdb_id, chain, self.boundaries)
            if self.pick == "closest_sequence_length":
                chosen = pick_cath_domain(found, self.boundaries, sequence or None)
            else:
                chosen = found[0] if found else None
            if chosen is None:
                flags.append(False)
                domain_ids.append("")
                ranges.append("")
            else:
                flags.append(True)
                domain_ids.append(chosen)
                ranges.append(format_ranges(self.boundaries[chosen]))
        data = dict(batch.data)
        data["molecule_domain_id"] = molecule_strings(domain_ids)
        data["molecule_seqres_ranges"] = molecule_strings(ranges)
        data["scene_filter"] = ak.Array(np.asarray(flags, dtype=bool))
        return Batch(data, prefixes=list(batch.prefixes), resolution=batch.resolution)
