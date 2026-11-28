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


def _packed_batch(batch: Batch) -> Batch:
    """Repack every field so it no longer views a larger parent batch.

    ``batch[index : index + 1]`` (used to peel one scene off a many-scene
    batch) is a cheap view: its string/molecule columns still reference the
    *whole* parent batch's backing buffers. Concatenating many such views in
    a loop (as :func:`combine_scenes` does) then re-copies every parent
    buffer on every step, which is quadratic and blows up memory on batches
    with more than a handful of scenes.
    """
    return type(batch)(
        {key: ak.to_packed(value) for key, value in batch.data.items()},
        prefixes=list(batch.prefixes),
        resolution=batch.resolution,
    )


def combine_scenes(scenes: list[Batch]) -> Batch:
    combined = _packed_batch(scenes[0])
    for scene in scenes[1:]:
        combined = _packed_batch(combined + _packed_batch(scene))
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
