"""Nested-field helpers shared by the structure-mapping transforms."""

from __future__ import annotations

import json
from typing import Iterator

import awkward as ak
import numpy as np

from ..data import Batch, Split
from ..utilities import rebatch


def first_scalar(node):
    """First non-list value in a scene/frame/molecule nesting."""
    while isinstance(node, list):
        if not node:
            return ""
        node = node[0]
    return node


def scene_values(array) -> list:
    """One leaf value per scene."""
    return [first_scalar(scene) for scene in ak.to_list(array)]


def flat_strings(node) -> str:
    """Concatenate every string stored under a scene, in traversal order."""
    chars: list[str] = []

    def walk(value):
        if isinstance(value, list):
            for child in value:
                walk(child)
        elif value is not None:
            chars.append(str(value))

    walk(node)
    return "".join(chars)


def scene_sequences(array) -> list[str]:
    return [flat_strings(scene) for scene in ak.to_list(array)]


def format_ranges(ranges) -> str:
    return ",".join(f"{int(start)}-{int(end)}" for start, end in ranges)


def parse_ranges(text) -> list[tuple[int, int]]:
    text = "" if text is None else str(text).strip()
    if not text:
        return []
    pairs = []
    for part in text.split(","):
        start, _, end = part.partition("-")
        pairs.append((int(start), int(end)))
    return pairs


def format_candidates(candidates) -> str:
    payload = [
        {"uniprot": uniprot, "ranges": [[int(a), int(b)] for a, b in ranges]}
        for uniprot, ranges in candidates
    ]
    return json.dumps(payload)


def parse_candidates(text) -> list[tuple[str, list[tuple[int, int]]]]:
    text = "" if text is None else str(text).strip()
    if not text:
        return []
    return [
        (
            item["uniprot"],
            [(int(start), int(end)) for start, end in item["ranges"]],
        )
        for item in json.loads(text)
    ]


def molecule_strings(values) -> ak.Array:
    """Scene/frame/molecule column of strings, matching ``molecule_id``."""
    return ak.Array([[[value]] for value in values])


def iter_scenes(batches) -> Iterator[Batch]:
    for batch in batches:
        for index in range(len(batch)):
            yield batch[index : index + 1]


def combine_scenes(scenes: list[Batch]) -> Batch:
    """Concatenate single-scene batches, repacking string columns first.

    ``batch[index : index + 1]`` keeps slicing scenes as views into the
    original batch's buffers rather than copying them. Reducing such views
    with ``Batch.__add__`` then concatenates the full shared buffer at every
    step, so memory grows quadratically in the number of scenes even though
    each scene's actual content is tiny. ``ak.to_packed`` compacts each
    scene to its own small buffer first, keeping the reduction linear.
    """
    packed = [
        Batch(
            {key: ak.to_packed(value) for key, value in scene.data.items()},
            prefixes=scene.prefixes,
            resolution=scene.resolution,
        )
        for scene in scenes
    ]
    combined = packed[0]
    for scene in packed[1:]:
        combined = combined + scene
    return combined


def without_scene_axis(scene: Batch) -> dict:
    """Field arrays of a length-1 scene batch, with the scene axis removed."""
    if len(scene) != 1:
        raise ValueError("without_scene_axis expects one scene")
    return {key: value[0] for key, value in scene.data.items()}


def with_scene_axis(data: dict) -> Batch:
    wrapped = {key: ak.Array(value)[np.newaxis] for key, value in data.items()}
    return Batch(wrapped)


def split_labels(split: Split) -> tuple[str, list[str]]:
    key = split.default
    codes = np.asarray(split.data[key]).reshape(-1)
    names = split.names[key]
    return key, [names[int(code)] for code in codes]


def split_from_labels(key: str, labels: list[str]) -> Split:
    return Split({key: labels}, default=key)


def rebatch_scenes(scenes: list[Batch]):
    if not scenes:
        raise ValueError("No scenes left to rebatch.")
    return rebatch(iter(scenes))
