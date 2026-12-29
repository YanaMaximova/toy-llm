import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict

import zstandard as zstd
from tqdm.auto import tqdm

from src.datasets.base_text_dataset import BaseTextDataset
from src.datasets.source import Document
from src.utils.io_utils import ROOT_PATH, read_json, write_json

PARTS = ("train", "val", "test")


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u200b\ufeff]", " ", text)
    return "\n".join(
        " ".join(line.split()) for line in text.splitlines() if line.strip()
    )


def reject(text, min_chars, min_cyrillic_ratio, min_letter_ratio):
    if len(text) < min_chars:
        return "short"
    letters = len(re.findall(r"[^\W\d_]", text))
    if not letters or letters < len(text) * min_letter_ratio:
        return "few_letters"
    if len(re.findall("[А-Яа-яЁёӘәӨөҮүҖҗҢңҺһ]", text)) < letters * min_cyrillic_ratio:
        return "low_cyrillic"
    if re.search(r"(.)\1{19,}", text):
        return "repetition"


class CorpusDataset(BaseTextDataset):
    """Build all splits in one pass. Each instance reads one split."""

    def __init__(
        self,
        sources,
        part,
        corpus_dir,
        block_size=256,
        seed=42,
        val_fraction=0.01,
        test_fraction=0.01,
        min_chars=200,
        min_letter_ratio=0.5,
        min_cyrillic_ratio=0.6,
    ):
        if (
            part not in PARTS
            or min(val_fraction, test_fraction) < 0
            or val_fraction + test_fraction >= 1
        ):
            raise ValueError("Invalid split")
        if not (
            0 <= min_letter_ratio <= 1
            and 0 <= min_cyrillic_ratio <= 1
            and min_chars >= 1
        ):
            raise ValueError("Invalid text filter")
        self.sources = sources
        self.filters = dict(
            min_chars=min_chars,
            min_letter_ratio=min_letter_ratio,
            min_cyrillic_ratio=min_cyrillic_ratio,
        )
        self.settings = dict(
            version=1,
            sources=[(key, src.selection) for key, src in sources.items()],
            filters=self.filters,
            seed=seed,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
        )
        self.cache_id = hashlib.sha256(json.dumps(self.settings).encode()).hexdigest()[
            :16
        ]
        directory = ROOT_PATH / corpus_dir / self.cache_id
        self.processed = directory / "processed"
        self.manifest = directory / "manifest.json"
        super().__init__(directory, part, block_size)

    def _path(self, part):
        return self.processed / f"{part}.jsonl.zst"

    def _is_downloaded(self):
        if (
            not self.manifest.exists()
            or not (self.data_dir / "statistics.json").exists()
        ):
            return False
        sizes = read_json(self.manifest)["sizes"]
        return all(
            self._path(p).exists() and self._path(p).stat().st_size == sizes[p]
            for p in PARTS
        )

    def _download(self):
        self.processed.mkdir(parents=True, exist_ok=True)
        stats = defaultdict(Counter)
        splits = defaultdict(Counter)
        seen = set()
        tmp = {p: self._path(p).with_suffix(".tmp") for p in PARTS}
        with ExitStack() as stack:
            outputs = {
                p: stack.enter_context(zstd.open(tmp[p], "wt", encoding="utf-8"))
                for p in PARTS
            }
            for name, src in self.sources.items():
                counts = stats[name]
                for doc in tqdm(src.iter_documents(), desc=name, unit="doc"):
                    doc.source = name
                    counts["input"] += 1
                    doc.text = normalize(doc.text)
                    reason = reject(doc.text, **self.filters)
                    if reason:
                        counts[reason] += 1
                        continue
                    digest = hashlib.sha256(
                        " ".join(doc.text.split()).encode()
                    ).digest()
                    if digest in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(digest)
                    part = self._split(digest)
                    outputs[part].write(
                        json.dumps(asdict(doc), ensure_ascii=False) + "\n"
                    )
                    counts["kept"] += 1
                    counts["chars"] += len(doc.text)
                    counts["words"] += len(doc.text.split())
                    counts["bytes"] += len(doc.text.encode())
                    splits[part][name] += 1
        if not splits["train"]:
            raise ValueError("No training documents passed filters")
        for p in PARTS:
            tmp[p].replace(self._path(p))
        write_json(
            dict(sources=stats, splits=splits), self.data_dir / "statistics.json"
        )
        temp = self.manifest.with_suffix(".tmp")
        write_json(
            dict(
                settings=self.settings,
                sizes={p: self._path(p).stat().st_size for p in PARTS},
            ),
            temp,
        )
        temp.replace(self.manifest)

    def _split(self, digest):
        seed = str(self.settings["seed"]).encode()
        key = hashlib.sha256(seed + digest).digest()
        x = int.from_bytes(key[:8], "big") / 2**64
        if x < self.settings["test_fraction"]:
            return "test"
        if x < self.settings["test_fraction"] + self.settings["val_fraction"]:
            return "val"
        return "train"

    def iter_documents(self):
        with zstd.open(self._path(self.part), "rt", encoding="utf-8") as f:
            for line in f:
                yield Document(**json.loads(line))

    def iter_texts(self):
        for doc in self.iter_documents():
            yield doc.text
