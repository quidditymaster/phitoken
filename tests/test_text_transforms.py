import pytest

import phitoken as phit


def test_spaces_are_replaced_and_a_marker_prepended():
    assert phit.Metaspace().encode("hello world") == "▁hello▁world"
    assert phit.Metaspace()("a  b") == "▁a▁▁b"


def test_prepend_is_optional():
    assert phit.Metaspace(prepend=False).encode(" hello world") == "▁hello▁world"


def test_custom_replacement():
    assert phit.Metaspace(replacement="_").encode("a b") == "_a_b"


@pytest.mark.parametrize("replacement", ["", "a b", 3])
def test_bad_replacement_raises(replacement):
    with pytest.raises(ValueError):
        phit.Metaspace(replacement=replacement)


def test_every_string_gets_a_marker(sep):
    ms = phit.Metaspace(replacement="_")
    assert ms.encode([sep, "a b", sep, "c"]) == [sep, "_a_b", sep, "_c"]
    assert ms.encode(["a", ("b c",)]) == ["_a", ("_b_c",)]
    assert ms.encode(sep) is sep


def test_encode_bad_type_raises():
    with pytest.raises(TypeError):
        phit.Metaspace().encode(3)


@pytest.mark.parametrize("prepend", [True, False])
@pytest.mark.parametrize("doc", [
    "hello world",
    " leading and trailing ",
    "",
    "héllo  ☃",
    ["some text", ("more text", "and more")],
])
def test_round_trip(prepend, doc):
    ms = phit.Metaspace(prepend=prepend)
    assert ms.decode(ms.encode(doc)) == doc


def test_round_trip_with_special_symbols(sep):
    ms = phit.Metaspace()
    doc = [sep, "héllo world", sep]
    assert ms.decode(ms.encode(doc)) == doc


def test_markers_in_the_text_decode_to_spaces():
    ms = phit.Metaspace(replacement="_")
    assert ms.decode(ms.encode("snake_case name")) == "snake case name"


def test_in_an_encoder_chain(sep, pair_score):
    tokenizer = phit.EncoderChain([
        phit.Metaspace(),
        phit.ByteSplitter(encoding="UTF8"),
        phit.PartitionOptimizer(pair_score, max_chunk_size=4, signature="subsequence"),
    ])
    doc = [sep, "some text", sep]
    cells = tokenizer.encode(doc)
    assert cells[1][0] == tuple("▁".encode("utf-8"))[:2]
    assert tokenizer.decode(cells) == doc
