"""PartitionOptimizer + ScoreLookup reproduces the segmentation of a
sentencepiece Unigram model, when the cell scores are the piece log
probabilities. Skipped if sentencepiece is not installed."""
import io
import random

import pytest

import phitoken as phit

spm = pytest.importorskip("sentencepiece")

# sentencepiece scores an unknown character as the lowest piece score minus this
UNK_PENALTY = 10.0


SYLLABLES = ["ka", "to", "ri", "se", "mun", "dé", "lo", "pra", "ve", "xi", "ña", "th", "or", "an", "e", "s"]


def _lexicon(n_words, rng):
    return ["".join(rng.choice(SYLLABLES) for _ in range(rng.randint(1, 5))) for _ in range(n_words)]


def _corpus(n_lines, words, rng, extra_chars=""):
    weights = [1.0/(rank + 1) for rank in range(len(words))]
    lines = []
    for _ in range(n_lines):
        tokens = rng.choices(words, weights, k=rng.randint(1, 15))
        if rng.random() < 0.3:
            tokens.insert(rng.randrange(len(tokens) + 1), str(rng.randint(0, 2000)))
        if extra_chars and rng.random() < 0.3:
            tokens.append("".join(rng.choice(extra_chars) for _ in range(rng.randint(1, 3))))
        sep = rng.choice([" ", " ", " ", "  ", ", "])
        line = sep.join(tokens) + rng.choice([".", "", "!"])
        if rng.random() < 0.1:
            line = " " + line
        lines.append(line)
    return lines


@pytest.fixture(scope="module")
def unigram():
    rng = random.Random(0)
    #more words than pieces, so the model has to learn subwords
    words = _lexicon(2000, rng)
    train = _corpus(3000, words, rng)
    #half of the test words are new, and characters which never appear in
    #training are unknown
    test = _corpus(300, words[:1000] + _lexicon(1000, rng), rng, extra_chars="αβγ漢字")
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(train), model_writer=model, model_type="unigram",
        vocab_size=300, hard_vocab_limit=False, normalization_rule_name="identity",
        remove_extra_whitespaces=False, character_coverage=1.0, minloglevel=2,
    )
    sp = spm.SentencePieceProcessor(model_proto=model.getvalue())
    return sp, test


def test_partition_optimizer_matches_sentencepiece_unigram(unigram):
    sp, lines = unigram

    #cell scores keyed by the utf-8 bytes of each piece
    scores = {}
    for i in range(sp.get_piece_size()):
        if not (sp.is_unknown(i) or sp.is_control(i) or sp.is_unused(i)):
            scores[tuple(sp.id_to_piece(i).encode("utf-8"))] = sp.get_score(i)
    vocab = set(scores)
    unk_score = min(scores.values()) - UNK_PENALTY
    text = "".join(phit.Metaspace().encode(lines))
    unknown_chars = {c for c in text if tuple(c.encode("utf-8")) not in vocab}
    assert unknown_chars
    for c in unknown_chars:
        scores[tuple(c.encode("utf-8"))] = unk_score

    tokenizer = phit.EncoderChain([
        phit.Metaspace(),
        phit.ByteSplitter(encoding="UTF8"),
        phit.PartitionOptimizer(
            phit.ScoreLookup(scores, oov_value=float("-inf")),
            max_chunk_size=max(len(k) for k in scores),
        ),
    ])
    ours = tokenizer.encode(lines)
    assert tokenizer.decode(ours) == lines

    def merge_unknown(cells):
        #sentencepiece reports a run of unknown characters as a single piece
        merged = []
        for cell in cells:
            if merged and cell not in vocab and merged[-1][0] not in vocab:
                merged[-1].append(cell)
            else:
                merged.append([cell])
        return ["".join(bytes(c).decode("utf-8") for c in run) for run in merged]

    def total_score(pieces):
        return sum(
            scores[key] if key in vocab else unk_score*len(piece)
            for piece, key in ((p, tuple(p.encode("utf-8"))) for p in pieces)
        )

    n_same = 0
    for line, cells in zip(lines, ours):
        theirs = sp.encode(line, out_type=str)
        mine = merge_unknown(cells)
        assert "".join(mine) == "".join(theirs)
        #identical up to ties: both segmentations must reach the same optimum
        assert total_score(mine) == pytest.approx(total_score(theirs), rel=1e-6, abs=1e-3)
        n_same += mine == theirs
    assert n_same >= 0.95*len(lines)
    assert any(sp.piece_to_id(p) == sp.unk_id() for line in lines for p in sp.encode(line, out_type=str))
