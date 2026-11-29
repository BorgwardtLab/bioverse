import awkward as ak

from bioverse.data import Batch
from bioverse.transforms.scene_columns import (
    combine_scenes,
    format_candidates,
    format_ranges,
    parse_candidates,
    parse_ranges,
)


def test_format_parse_ranges_roundtrip():
    ranges = [(12, 45), (50, 60)]
    text = format_ranges(ranges)
    assert text == "12-45,50-60"
    assert parse_ranges(text) == ranges
    assert parse_ranges("") == []
    assert parse_ranges(None) == []


def test_format_parse_candidates_roundtrip():
    candidates = [("P00963", [(1, 9)]), ("P76011", [(2, 4), (10, 12)])]
    text = format_candidates(candidates)
    assert parse_candidates(text) == candidates
    assert parse_candidates("") == []


def test_combine_scenes_does_not_duplicate_shared_buffers():
    """Combining scenes sliced from a shared batch must stay linear in size.

    ``batch[index : index + 1]`` keeps slicing scenes as views into the
    original batch's buffers. Reducing such views with plain ``Batch.__add__``
    concatenates the full shared buffer at every step, so a naive combine
    grows quadratically even though each scene's real content is tiny.
    ``combine_scenes`` must pack scenes first to stay linear.
    """
    n = 10
    long_text = "x" * 50_000
    batch = Batch(
        {
            "molecule_id": ak.Array([[[f"mol{i}"]] for i in range(n)]),
            "molecule_note": ak.Array([[[long_text]] for _ in range(n)]),
        }
    )
    scenes = [batch[i : i + 1] for i in range(n)]

    combined = combine_scenes(scenes)

    assert len(combined) == n
    assert ak.to_list(combined.data["molecule_id"]) == [
        [[f"mol{i}"]] for i in range(n)
    ]
    # Real content is n * len(long_text). A regression to the quadratic
    # pairwise-concatenate-of-shared-buffers bug would instead produce
    # roughly n times that (n * n * len(long_text)).
    expected_bytes = n * len(long_text)
    assert combined.data["molecule_note"].nbytes < 4 * expected_bytes
