"""Prompt helpers shared by the benchmarks. Every function takes a tokenizer."""

import hashlib
import random
from typing import Any


def encode(tokenizer: Any, text: str) -> list[int]:
    """Tokenize text without automatically adding special tokens."""
    return tokenizer.encode(
        text,
        add_special_tokens=False,
    )


def fingerprint(text: str) -> str:
    """Short stable hash, used to prove two prompts are (or are not) identical."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def common_prefix_len(a: list[int], b: list[int]) -> int:
    """Number of leading tokens two sequences share (prefix-cache overlap)."""
    shared = 0

    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1

    return shared


def vocab_pieces(tokenizer: Any) -> list[str]:
    """ASCII alphabetic vocabulary pieces, used to build varied, unique text."""
    pieces = set()

    for piece in tokenizer.get_vocab():
        word = piece.lstrip("Ġ")

        if len(word) >= 2 and word.isascii() and word.isalpha():
            pieces.add(word)

    return sorted(pieces)


def build_varied_text(pieces: list[str], n_words: int, seed: int | str) -> str:
    """Seeded text made of many distinct pseudo-words (gibberish, but unique)."""
    rng = random.Random(seed)

    return " ".join(
        "".join(rng.choices(pieces, k=rng.randint(1, 3)))
        for _ in range(n_words)
    )


def make_prompt(
    tokenizer: Any,
    n_tokens: int,
    unit: str = " the quick brown fox",
) -> tuple[str, int]:
    """Build a repetitive prompt targeting n_tokens and return its actual count.

    Decoding and re-encoding can change token boundaries. Always use
    the returned actual count in subsequent benchmarks. Repetitive prompts
    are cache-friendly, so do not use them for load tests.
    """
    if n_tokens < 0:
        raise ValueError("n_tokens cannot be negative.")

    if n_tokens == 0:
        return "", 0

    if not unit:
        raise ValueError("unit cannot be empty.")

    repetitions = max(n_tokens, 1)

    while True:
        source_ids = encode(tokenizer, unit * repetitions)

        if len(source_ids) >= n_tokens:
            break

        repetitions *= 2

    selected_ids = source_ids[:n_tokens]

    text = tokenizer.decode(
        selected_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    return text, len(encode(tokenizer, text))


def make_varied_prompt(
    tokenizer: Any,
    pieces: list[str],
    n_tokens: int,
    seed: int,
) -> tuple[str, int]:
    """Build a unique prompt (per seed and length) of about n_tokens tokens.

    The random stream is derived from (seed, n_tokens), so prompts of
    different lengths never share a prefix. A shared prefix would hit the
    prompt or prefix cache and flatter the server.
    """
    if n_tokens < 0:
        raise ValueError("n_tokens cannot be negative.")

    if n_tokens == 0:
        return "", 0

    # n_tokens words always produce at least n_tokens tokens.
    text = build_varied_text(pieces, n_tokens, f"{seed}:{n_tokens}")
    selected_ids = encode(tokenizer, text)[:n_tokens]

    prompt = tokenizer.decode(
        selected_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    return prompt, len(encode(tokenizer, prompt))