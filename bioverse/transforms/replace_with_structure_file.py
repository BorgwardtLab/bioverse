"""Replace chain coordinates with a parsed structure file."""

from __future__ import annotations

from ..data import Batch
from ..processors import PdbProcessor
from ..transform import Transform
from .scene_columns import combine_scenes, with_scene_axis, without_scene_axis


class ReplaceWithStructureFile(Transform):
    """Parse ``molecule_structure_path`` and adopt its residue and atom fields.

    Molecule-level columns already on the scene, including ``molecule_id``,
    are kept. The filename written by the PDB parser is not.
    """

    def transform_batch(self, batch: Batch) -> Batch:
        if len(batch) == 0:
            return batch
        scenes = []
        for index in range(len(batch)):
            scene = batch[index : index + 1]
            current = without_scene_axis(scene)
            path = current["molecule_structure_path"]
            while getattr(path, "ndim", 0) > 0 and len(path) == 1:
                path = path[0]
            parsed = PdbProcessor.process_file(str(path))
            data = {field: parsed[field] for field in parsed.fields}
            for key, value in current.items():
                if key.startswith("molecule_"):
                    data[key] = value
            scenes.append(with_scene_axis(data))
        return combine_scenes(scenes)
