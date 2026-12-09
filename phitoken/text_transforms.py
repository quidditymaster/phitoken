from .special_symbols import is_special


class Metaspace(object):
    """Replace spaces in text with a visible marker character, optionally
    also putting a marker at the start of every string.

    This is the whitespace handling of sentencepiece (and of the Metaspace
    pre-tokenizer in huggingface tokenizers). With the marker at the start,
    a word looks the same at the beginning of a document as it does after a
    space, e.g.

        Metaspace().encode("hello world")
        #-> "▁hello▁world"

    Strings are transformed, special symbols pass through unchanged, and
    lists (or tuples) are processed elementwise, so every string in a
    document like [sep, "hello world", sep] gets its own leading marker.

    Text which already contains the marker character can't be recovered
    exactly, those markers decode to spaces.
    """

    def __init__(
        self,
        replacement="▁",
        prepend=True,
    ):
        """
        replacement: str
          the marker which spaces are replaced by. Defaults to "▁" (U+2581,
          LOWER ONE EIGHTH BLOCK) as used by sentencepiece.
        prepend: bool
          if True a marker is put at the start of every string.
        """
        if not isinstance(replacement, str) or len(replacement) == 0 or " " in replacement:
            raise ValueError("replacement must be a non-empty string without spaces")
        self.replacement = replacement
        self.prepend = prepend

    def encode(self, x):
        if is_special(x):
            return x
        elif isinstance(x, str):
            x = x.replace(" ", self.replacement)
            if self.prepend:
                x = self.replacement + x
            return x
        elif isinstance(x, (list, tuple)):
            return type(x)(self.encode(e) for e in x)
        else:
            raise TypeError(
                "Metaspace can't encode objects of type {}".format(type(x))
            )

    def __call__(self, x):
        return self.encode(x)

    def decode(self, x):
        """Invert encode. With prepend=True one leading marker is removed
        from each string (if it is there)."""
        if is_special(x):
            return x
        elif isinstance(x, str):
            if self.prepend and x.startswith(self.replacement):
                x = x[len(self.replacement):]
            return x.replace(self.replacement, " ")
        elif isinstance(x, (list, tuple)):
            return type(x)(self.decode(e) for e in x)
        else:
            raise TypeError(
                "Metaspace can't decode objects of type {}".format(type(x))
            )

    def __repr__(self):
        return "Metaspace(replacement={!r}, prepend={!r})".format(self.replacement, self.prepend)
