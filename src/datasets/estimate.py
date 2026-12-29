"""Estimate total corpus tokens by source using held-out documents."""

from collections import Counter, defaultdict
from urllib.parse import urlsplit

from src.utils.io_utils import read_json


def estimate_tokens(validation, tokenizer):
    if validation.part != "val" or not tokenizer.is_fitted:
        raise ValueError("Use the validation split and an already trained tokenizer")
    stats = read_json(validation.data_dir / "statistics.json")
    sample = defaultdict(Counter)
    domains = defaultdict(Counter)
    for doc in validation.iter_documents():
        counts = sample[doc.source]
        counts["docs"] += 1
        counts["bytes"] += len(doc.text.encode())
        counts["words"] += len(doc.text.split())
        tokens = len(tokenizer.encode(doc.text, add_eos=True))
        counts["tokens"] += tokens
        domain = urlsplit(doc.url or "").hostname or "unknown"
        domains[doc.source][domain] += tokens

    estimates = {}
    for name, corpus in stats["sources"].items():
        if not corpus.get("kept"):
            continue
        counts = sample[name]
        if not counts["docs"]:
            raise ValueError(
                f"No {name} documents in validation. Increase val_fraction."
            )
        ratio = counts["bytes"] / counts["tokens"]
        estimates[name] = dict(
            sample=counts,
            top_domains_by_sample_tokens=dict(domains[name].most_common(10)),
            bytes_per_token=ratio,
            tokens_per_word=counts["tokens"] / counts["words"],
            estimated_tokens=round(corpus["bytes"] / ratio),
        )
    return dict(
        tokenizer=str(tokenizer.path),
        vocab_size=tokenizer.vocab_size,
        sources=estimates,
        estimated_total=sum(s["estimated_tokens"] for s in estimates.values()),
    )
