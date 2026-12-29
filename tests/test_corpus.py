import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import zstandard as zstd
from torch.utils.data import ConcatDataset

from src.datasets import HPLTDataset, TatarWikiDataset
from src.datasets.corpus import PARTS, CorpusDataset, normalize
from src.datasets.data_utils import get_leaf_datasets, prepare_dataset
from src.datasets.estimate import estimate_tokens
from src.datasets.source import Document, download
from src.tokenizer import BPETokenizer
from src.utils.io_utils import read_json


class TinySource:
    selection = "test-v1"

    def iter_documents(self):
        for i in range(100):
            yield Document(f"Исәнме, дөнья! {i}", "test", str(i))
        yield Document("Исәнме,\n дөнья! 1", "test", "dup")
        yield Document("English text", "test", "en")
        yield Document("а", "test", "short")
        yield Document("һ" * 50, "test", "repeated")


class CorpusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def corpus(self, part="train", seed=1):
        return CorpusDataset(
            {"a": TinySource(), "b": TinySource()},
            part,
            self.root,
            block_size=8,
            seed=seed,
            min_chars=5,
            val_fraction=0.2,
            test_fraction=0.2,
        )

    def test_splits(self):
        self.assertEqual(normalize("  а\x00 б\r\n\n и\u0306 "), "а б\nй")
        datasets = [self.corpus(part) for part in PARTS]
        splits = [set(d.iter_texts()) for d in datasets]
        self.assertTrue(all(splits))
        self.assertEqual(sum(map(len, splits)), 100)
        self.assertEqual(len(set.union(*splits)), 100)
        self.assertEqual(splits[0], set(self.corpus().iter_texts()))
        self.assertNotEqual(datasets[0].data_dir, self.corpus(seed=2).data_dir)
        stats = read_json(datasets[0].data_dir / "statistics.json")["sources"]
        self.assertEqual(stats["a"]["duplicate"], 1)
        self.assertEqual(stats["b"]["duplicate"], 101)
        self.assertEqual(stats["a"]["low_cyrillic"], 1)
        self.assertEqual(stats["a"]["repetition"], 1)

    def test_estimate(self):
        tok = BPETokenizer()
        tok.update(self.corpus().iter_texts())
        tok.fit(270, verbose=False)
        val = self.corpus("val")
        report = estimate_tokens(val, tok)
        self.assertGreater(report["estimated_total"], 100)
        self.assertEqual(
            report["sources"]["a"]["sample"]["docs"], len(list(val.iter_texts()))
        )
        with self.assertRaises(ValueError):
            estimate_tokens(self.corpus(), tok)

    def test_concat_and_cache(self):
        corpus = self.corpus()
        tok = BPETokenizer()
        tok.update(corpus.iter_texts())
        tok.fit(270, verbose=False)
        combined = prepare_dataset(ConcatDataset([corpus]), tok)
        self.assertEqual(get_leaf_datasets(combined), [corpus])
        self.assertGreater(len(combined), 0)
        batch = combined[0]
        self.assertTrue(torch.equal(batch["input_ids"][1:], batch["labels"][:-1]))
        old = read_json(corpus.meta_path)
        other = BPETokenizer()
        other.update("абракадабра академия")
        other.fit(270, verbose=False)
        self.assertEqual(tok.vocab_size, other.vocab_size)
        corpus.prepare(other)
        self.assertNotEqual(
            old["tokenizer_hash"], read_json(corpus.meta_path)["tokenizer_hash"]
        )

    def test_source_formats(self):
        raw = self.root / "raw"
        raw.mkdir()
        archive = raw / "10_1.jsonl.zst"
        with zstd.open(archive, "wt", encoding="utf-8") as f:
            f.write(json.dumps(dict(id=10, u="example", text="Казан")) + "\n")
        with patch.object(HPLTDataset, "SIZES", {10: archive.stat().st_size}):
            source = HPLTDataset(10, data_dir=self.root)
            doc = next(source.iter_documents())
            self.assertEqual((doc.id, doc.url, doc.quality), ("10", "example", 10))

        wiki = raw / TatarWikiDataset.REVISION
        wiki.mkdir()
        entries = {}
        for i in range(2):
            path = wiki / f"part-{i}.parquet"
            pq.write_table(
                pa.table({"id": [2 * i, 2 * i + 1], "text": ["Бер", "Ике"]}), path
            )
            entries[path.name] = (path.stat().st_size, None)
        with patch.object(TatarWikiDataset, "FILES", entries):
            source = TatarWikiDataset(data_dir=self.root, max_documents=2)
            self.assertEqual([doc.id for doc in source.iter_documents()], ["1", "3"])

    @patch("src.datasets.source.requests.get")
    def test_resume(self, get):
        target = self.root / "a.zst"
        target.with_suffix(".zst.part").write_bytes(b"abc")
        r = get.return_value.__enter__.return_value
        r.status_code = 206
        r.headers = {"Content-Range": "bytes 3-5/6"}
        r.iter_content.return_value = [b"def"]
        download("https://example.org/a", target, 6)
        self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=3-")
        self.assertEqual(target.read_bytes(), b"abcdef")
