"""Tests for :class:`bioverse.data.Batch`, focused on ``__add__``."""

import awkward as ak

from bioverse.data import Batch
from tests.dummy.dummy import dummy_scene


def _scene(i: int) -> Batch:
    data = dummy_scene()
    data["molecule_id"] = ak.Array([[f"scene-{i}"]])
    data["residue_label"] = ak.Array([[list("ACDEFGHIK"[: i % 9 + 1])]])
    return Batch(data)


def test_add_preserves_scene_order_and_content():
    scenes = [_scene(i) for i in range(5)]
    combined = scenes[0]
    for scene in scenes[1:]:
        combined = combined + scene

    assert len(combined) == 5
    assert ak.to_list(combined.data["molecule_id"]) == [
        [f"scene-{i}"] for i in range(5)
    ]
    assert ak.to_list(combined.data["residue_label"])[3] == [
        list("ACDEFGHIK"[: 3 % 9 + 1])
    ]


def test_add_does_not_retain_full_source_buffer_when_combining_slices():
    """Regression test for a latent ``Batch.__add__`` memory blow-up.

    Slicing one scene out of a larger batch keeps a view onto that batch's
    full backing buffer (expected Awkward behaviour). Repeatedly
    concatenating such slices with ``combine_scenes``-style code (as
    ``bioverse.transforms.crop_residues_to_ranges.CropResiduesToRanges`` and
    ``bioverse.transforms.replace_with_structure_file.ReplaceWithStructureFile``
    do, one scene at a time) must not carry that full source buffer into the
    result at every step, or memory grows by the size of the *source* batch
    on every addition instead of the size of the slice being added.
    """
    source = _scene(0)
    for i in range(1, 50):
        source = source + _scene(i)
    assert len(source) == 50

    combined = source[0:1]
    for index in range(1, len(source)):
        combined = combined + source[index : index + 1]

    assert len(combined) == 50
    assert ak.to_list(combined.data["molecule_id"]) == ak.to_list(
        source.data["molecule_id"]
    )
    # Packing slices before concatenation keeps the result's buffer close to
    # the logical content size; without it this field's buffer grows by the
    # size of the full 50-scene source on every one of the 50 additions.
    assert combined.data["molecule_id"].nbytes < 5 * source.data["molecule_id"].nbytes
