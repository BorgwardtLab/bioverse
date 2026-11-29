"""Scene-dropping transform that records why each scene was removed."""

from __future__ import annotations

import awkward as ak
import numpy as np

from ..transform import Transform
from .scene_columns import scene_values


class MarkedFilter(Transform):
    """Drop scenes whose ``scene_filter`` entry is false and record their ids.

    Subclasses set ``skip_reason``. ``count_origin`` counts kept scenes by
    ``molecule_structure_origin`` (``local`` or ``api``).
    """

    filter = "scenes"
    skip_reason = "no_domain"
    count_origin = False

    def filter_scenes(self, batches, split, assets):
        def tracking():
            for batch in batches:
                self._account(batch, assets)
                yield batch

        return Transform.filter_scenes(self, tracking(), split, assets)

    def _account(self, batch, assets) -> None:
        mask = np.asarray(ak.to_numpy(ak.ravel(batch.data["scene_filter"])), dtype=bool)
        names = scene_values(batch.data["molecule_id"])
        if len(mask) != len(names):
            raise ValueError(
                f"{type(self).__name__} scene_filter length {len(mask)} "
                f"does not match {len(names)} scenes"
            )
        skipped = assets.setdefault("skipped", {})
        bucket = skipped.setdefault(self.skip_reason, [])
        origins = (
            scene_values(batch.data["molecule_structure_origin"])
            if self.count_origin and "molecule_structure_origin" in batch.data
            else [""] * len(names)
        )
        for keep, name, origin in zip(mask, names, origins):
            if not keep:
                bucket.append(str(name))
                continue
            if origin == "local":
                assets["mapped_local"] = int(assets.get("mapped_local", 0)) + 1
            elif origin == "api":
                assets["mapped_api"] = int(assets.get("mapped_api", 0)) + 1
