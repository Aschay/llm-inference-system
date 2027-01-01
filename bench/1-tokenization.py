from typing import Any

import transformers
from transformers import AutoTokenizer

from prompts import (
    build_varied_text,
    common_prefix_len,
    encode,
    fingerprint,
    make_prompt,
    make_varied_prompt,
    vocab_pieces,
)
from utils import save, summarize, timed


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SHORT_REPEATS = 50
LONG_REPEATS = 10
WARMUP_ITERATIONS = 3

# Long-input benchmark: every call sees different text, so the tokenizer's
# per-word cache cannot make the result look better than real traffic.
LONG_TEXT_WORDS = 3000
LONG_TEXT_COUNT = WARMUP_ITERATIONS + LONG_REPEATS

SAMPLE_TEXTS = {
    "english": "The quick brown fox jumps over the lazy dog.",
    "french": "Le renard brun rapide saute par-dessus le chien paresseux.",
    "arabic": "الثعلب البني السريع يقفز فوق الكلب الكسول",
    "code": "def add(a, b):\n    return a + b\n",
    "json": '{"name": "Ada", "age": 36, "langs": ["en", "fr"]}',
    "digits": "3141592653589793238462643383279",
    "emoji": "🙂🙂🙂 ok 👍",
    "spaces": "a" + " " * 20 + "b",
    "rare_word": "Pneumonoultramicroscopicsilicovolcanoconiosis",
}

TOKEN_PIECES_TEXT = "The quick brown fox jumps over the lazy dog."

PROMPT_LENGTHS = (64, 128, 512, 1024)
VARIED_PROMPT_SEEDS = (1, 2)
MAX_ACCEPTED_SHARED_PREFIX = 2

USER_MESSAGES = [
    {"role": "user", "content": "Hi"},
]

SYSTEM_MESSAGES = [
    {"role": "system", "content": "You are terse."},
    {"role": "user", "content": "Hi"},
]

CHAT_CASES = {
    "user_only_generation_on": (USER_MESSAGES, True),
    "user_only_generation_off": (USER_MESSAGES, False),
    "system_generation_on": (SYSTEM_MESSAGES, True),
    "system_generation_off": (SYSTEM_MESSAGES, False),
}


def analyze_text(tokenizer: Any, text: str) -> dict:
    """Collect token counts and round-trip information."""
    token_ids = encode(tokenizer, text)

    decoded = tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    characters = len(text)
    words = len(text.split())
    tokens = len(token_ids)

    return {
        "characters": characters,
        "words": words,
        "tokens": tokens,
        "chars_per_token": (
            characters / tokens if tokens else None
        ),
        "tokens_per_word": (
            tokens / words if words else None
        ),
        "tokens_per_character": (
            tokens / characters if characters else None
        ),
        "roundtrip_ok": decoded == text,
        "decoded_text": decoded,
    }


def analyze_text_types(tokenizer: Any) -> dict:
    """Analyze all sample text types."""
    results = {}

    for name, text in SAMPLE_TEXTS.items():
        results[name] = {
            "text": text,
            **analyze_text(tokenizer, text),
        }

    return results


def benchmark_tokenization(
    tokenizer: Any,
    texts: list[str],
    repeats: int,
) -> dict:
    """Measure repeated tokenization time and throughput.

    One text: the same input is tokenized on every call, so the tokenizer's
    word cache is warm (this measures per-call overhead).
    Several texts: they are cycled, so every call sees new words. Provide at
    least WARMUP_ITERATIONS + repeats texts to avoid reuse.

    Token counts are recorded inside the timed operation, so no text is
    tokenized (and cached) before it is timed.
    """
    if not texts:
        raise ValueError("texts cannot be empty.")

    lengths: list[int] = []

    def operation() -> list[int]:
        text = texts[len(lengths) % len(texts)]
        ids = encode(tokenizer, text)
        lengths.append(len(ids))
        return ids

    samples = timed(
        operation,
        warmup=WARMUP_ITERATIONS,
        repeats=repeats,
    )

    timed_lengths = lengths[-repeats:]
    mean_tokens = sum(timed_lengths) / len(timed_lengths)

    result = summarize(samples)
    median_seconds = result["median"]

    return {
        **result,
        "median_ms": median_seconds * 1000,
        "tokens_per_call_mean": mean_tokens,
        "distinct_texts": len(texts),
        "tokens_per_second": (
            mean_tokens / median_seconds
            if median_seconds > 0
            else None
        ),
    }


def render_chat(
    tokenizer: Any,
    messages: list[dict],
    add_generation_prompt: bool,
) -> dict:
    """Render a chat template and count the resulting tokens."""
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )

    manual_ids = encode(tokenizer, rendered)

    direct_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )

    direct_ids = list(direct_ids)

    return {
        "messages": messages,
        "add_generation_prompt": add_generation_prompt,
        "rendered": rendered,
        "has_system_block": "<|im_start|>system" in rendered,
        "token_count": len(manual_ids),
        "token_ids": manual_ids,
        "direct_tokenization_matches": manual_ids == direct_ids,
    }


def print_section(title: str) -> None:
    print(f"\n{'=' * 75}")
    print(title)
    print("=" * 75)


def print_text_table(rows: dict) -> None:
    print(
        f"{'type':12} {'chars':>6} {'words':>6} {'tokens':>7} "
        f"{'chr/tok':>8} {'tok/word':>9} {'tok/char':>9} {'roundtrip'}"
    )

    for name, row in rows.items():
        print(
            f"{name:12} "
            f"{row['characters']:6d} "
            f"{row['words']:6d} "
            f"{row['tokens']:7d} "
            f"{row['chars_per_token']:8.2f} "
            f"{row['tokens_per_word']:9.2f} "
            f"{row['tokens_per_character']:9.3f} "
            f"{row['roundtrip_ok']}"
        )


def print_timing(name: str, result: dict) -> None:
    print(
        f"{name:10} "
        f"median={result['median_ms']:.4f} ms | "
        f"min={result['min'] * 1000:.4f} ms | "
        f"max={result['max'] * 1000:.4f} ms | "
        f"{result['tokens_per_second']:.0f} tokens/s "
        f"({result['tokens_per_call_mean']:.0f} tokens/call, "
        f"{result['distinct_texts']} distinct text(s))"
    )


def main() -> None:
    # 1. Load tokenizer.
    print(f"Loading tokenizer: {MODEL_ID}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    if not tokenizer.is_fast:
        raise RuntimeError("Expected a fast tokenizer, but received a slow tokenizer.")

    if not tokenizer.chat_template:
        raise RuntimeError("The tokenizer does not provide a chat template.")

    slow_note = (
        f"not compared: transformers {transformers.__version__} "
        "does not provide a separate slow tokenizer for this model"
    )

    print(f"Tokenizer:         {type(tokenizer).__name__}")
    print(f"Vocabulary size:   {tokenizer.vocab_size}")
    print(f"Total token count: {len(tokenizer)}")
    print(f"Fast vs slow:      {slow_note}")

    pieces = vocab_pieces(tokenizer)
    print(f"Usable vocabulary pieces for varied text: {len(pieces)}")

    # 2. Token counts across different text types.
    text_results = analyze_text_types(tokenizer)

    print_section("1. TOKEN COUNTS ACROSS TEXT TYPES")
    print_text_table(text_results)

    mismatches = {
        name: {
            "original": row["text"],
            "decoded": row["decoded_text"],
        }
        for name, row in text_results.items()
        if not row["roundtrip_ok"]
    }

    print(f"\nRound-trip mismatches: {len(mismatches)}")

    for name, mismatch in mismatches.items():
        print(f"{name}:")
        print(f"  Original: {mismatch['original']!r}")
        print(f"  Decoded:  {mismatch['decoded']!r}")

    highest_density = max(
        text_results,
        key=lambda name: text_results[name]["tokens_per_character"],
    )

    print(f"\nHighest token density: {highest_density}")

    # 3. Inspect token pieces and IDs.
    pieces_ids = encode(tokenizer, TOKEN_PIECES_TEXT)
    token_pieces = tokenizer.convert_ids_to_tokens(pieces_ids)

    token_details = [
        {"id": token_id, "piece": piece}
        for token_id, piece in zip(pieces_ids, token_pieces)
    ]

    print_section("2. TOKEN PIECES AND IDs")
    print(f"Text: {TOKEN_PIECES_TEXT}")

    for item in token_details:
        print(f"{item['id']:>7}  {item['piece']}")

    # 4. Chat-template comparison.
    raw_hi_tokens = len(encode(tokenizer, "Hi"))
    chat_results = {}

    print_section("3. CHAT TEMPLATE")

    print(f"Raw user text 'Hi': {raw_hi_tokens} tokens")

    for name, (messages, add_generation_prompt) in CHAT_CASES.items():
        result = render_chat(
            tokenizer,
            messages,
            add_generation_prompt,
        )

        result["overhead_tokens"] = result["token_count"] - raw_hi_tokens
        chat_results[name] = result

        print(f"\n--- {name} ---")
        print(result["rendered"])
        print(f"Token count:      {result['token_count']}")
        print(f"Overhead vs 'Hi': {result['overhead_tokens']} tokens")
        print(f"Has system block: {result['has_system_block']}")
        print(
            "Manual encoding matches direct template tokenization: "
            f"{result['direct_tokenization_matches']}"
        )

        if not result["direct_tokenization_matches"]:
            raise RuntimeError(
                f"Chat tokenization mismatch in case: {name}"
            )

    default_system_inserted = chat_results[
        "user_only_generation_on"
    ]["has_system_block"]

    generation_prefix_tokens = (
        chat_results["user_only_generation_on"]["token_count"]
        - chat_results["user_only_generation_off"]["token_count"]
    )

    print(
        "\nTemplate inserts a default system message when none is given: "
        f"{default_system_inserted}"
    )
    print(f"Generation prefix cost: {generation_prefix_tokens} tokens")

    # 5. Special tokens.
    special_tokens_map = {
        name: (
            [str(token) for token in value]
            if isinstance(value, list)
            else str(value) if value is not None else None
        )
        for name, value in tokenizer.special_tokens_map.items()
    }

    special_token_ids = {}
    special_token_listed = {}

    for token in ("<|im_start|>", "<|im_end|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)

        if token_id is None:
            raise RuntimeError(f"Expected token has no ID: {token}")

        special_token_ids[token] = token_id
        special_token_listed[token] = token in tokenizer.all_special_tokens

    special_results = {
        "special_tokens_map": special_tokens_map,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "im_start_id": special_token_ids["<|im_start|>"],
        "im_end_id": special_token_ids["<|im_end|>"],
        "listed_as_special": special_token_listed,
    }

    print_section("4. SPECIAL TOKENS")
    print(f"Special tokens map: {special_tokens_map}")
    print(f"EOS: {tokenizer.eos_token} | ID: {tokenizer.eos_token_id}")
    print(f"PAD: {tokenizer.pad_token} | ID: {tokenizer.pad_token_id}")

    for token, token_id in special_token_ids.items():
        print(
            f"{token}: {token_id} "
            f"(listed as special: {special_token_listed[token]})"
        )

    # 6. Tokenizer timing.
    long_texts = [
        build_varied_text(pieces, LONG_TEXT_WORDS, f"long:{index}")
        for index in range(LONG_TEXT_COUNT)
    ]

    short_timing = benchmark_tokenization(
        tokenizer,
        [SAMPLE_TEXTS["english"]],
        SHORT_REPEATS,
    )
    long_timing = benchmark_tokenization(
        tokenizer,
        long_texts,
        LONG_REPEATS,
    )

    print_section("5. TOKENIZER TIMING")
    print("Short input (the same text repeated, so the word cache is warm).")
    print("Use this as per-call overhead, not as a throughput figure:")
    print_timing("short", short_timing)
    print("\nLong input (different text on every call). Use this throughput:")
    print_timing("long", long_timing)

    # 7. Controlled prompt lengths for later experiments.
    prompt_results = {}

    print_section("6. PROMPT LENGTH CONTROL")

    for requested in PROMPT_LENGTHS:
        repeated_text, repeated_actual = make_prompt(tokenizer, requested)

        varied = {}

        for seed in VARIED_PROMPT_SEEDS:
            text, actual = make_varied_prompt(
                tokenizer,
                pieces,
                requested,
                seed,
            )
            varied[str(seed)] = {
                "actual_tokens": actual,
                "fingerprint": fingerprint(text),
                "preview": text[:80],
            }

        fingerprints = {row["fingerprint"] for row in varied.values()}

        prompt_results[str(requested)] = {
            "requested_tokens": requested,
            "repeated": {
                "actual_tokens": repeated_actual,
                "fingerprint": fingerprint(repeated_text),
                "preview": repeated_text[:80],
            },
            "varied": varied,
            "varied_prompts_differ": len(fingerprints) == len(varied),
        }

        varied_counts = ", ".join(
            str(row["actual_tokens"]) for row in varied.values()
        )

        print(
            f"Requested: {requested:5d} | "
            f"repeated actual: {repeated_actual:5d} | "
            f"varied actual: {varied_counts} | "
            f"varied differ: {len(fingerprints) == len(varied)}"
        )

    # Prompts of different lengths must not share a prefix (cache hits).
    first_seed = VARIED_PROMPT_SEEDS[0]
    ids_by_length = {
        length: encode(
            tokenizer,
            make_varied_prompt(tokenizer, pieces, length, first_seed)[0],
        )
        for length in PROMPT_LENGTHS
    }

    prefix_overlap = {}

    for shorter, longer in zip(PROMPT_LENGTHS, PROMPT_LENGTHS[1:]):
        prefix_overlap[f"{shorter}_vs_{longer}"] = common_prefix_len(
            ids_by_length[shorter],
            ids_by_length[longer],
        )

    no_shared_prefix = all(
        shared <= MAX_ACCEPTED_SHARED_PREFIX
        for shared in prefix_overlap.values()
    )

    print(
        f"\nShared leading tokens between prompts of different lengths "
        f"(seed {first_seed}): {prefix_overlap}"
    )
    print(f"No meaningful shared prefix across lengths: {no_shared_prefix}")

    # 8. Save experiment results.
    rows = {
        "text_types": text_results,
        "roundtrip_mismatches": mismatches,
        "highest_token_density": highest_density,
        "token_pieces": {
            "text": TOKEN_PIECES_TEXT,
            "tokens": token_details,
        },
        "chat_template": {
            "raw_hi_token_count": raw_hi_tokens,
            "default_system_inserted_when_none_given": default_system_inserted,
            "generation_prefix_tokens": generation_prefix_tokens,
            "cases": chat_results,
        },
        "special_tokens": special_results,
        "tokenizer_timing": {
            "short_input_warm_cache": short_timing,
            "long_input_varied": long_timing,
        },
        "prompt_length_control": prompt_results,
        "prefix_overlap_across_lengths": {
            "seed": first_seed,
            "shared_leading_tokens": prefix_overlap,
            "no_shared_prefix": no_shared_prefix,
        },
    }

    output_path = save(
        name="1-tokenization",
        rows=rows,
        meta={
            "model_id": MODEL_ID,
            "tokenizer_class": type(tokenizer).__name__,
            "fast_vs_slow": slow_note,
            "vocabulary_size": tokenizer.vocab_size,
            "total_tokenizer_size": len(tokenizer),
            "usable_vocab_pieces": len(pieces),
            "short_repeats": SHORT_REPEATS,
            "long_repeats": LONG_REPEATS,
            "warmup_iterations": WARMUP_ITERATIONS,
            "long_text_words": LONG_TEXT_WORDS,
        },
    )

    print_section("7. RESULTS")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()