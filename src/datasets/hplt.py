import json

import zstandard as zstd

from src.datasets.source import Document, SourceDataset, download


class HPLTDataset(SourceDataset):
    URL = "https://data.hplt-project.org/three/sorted/tat_Cyrl"
    SIZES = {
        10: 10554358,
        9: 705590540,
        8: 441740597,
        7: 285004011,
        6: 163291582,
        5: 120304087,
    }

    # SHA-256 observed on the two v3 archives used for Debug and MVP.
    CHECKSUMS = {
        10: "04664a07d2bfede1b82f6e94c6c0acc25f1eb624f10f2e965849c59286c36a7a",
        9: "0718ef6d58f1294a214e8f30547fd3fc3083229619eec46ab69f17275ada233c",
    }

    def __init__(self, min_quality=9, data_dir="data/hplt", **kwargs):
        if min_quality not in self.SIZES:
            raise ValueError("min_quality must be 5..10")
        self.min_quality = min_quality
        super().__init__(data_dir, f"v3-tat_Cyrl-{min_quality}", **kwargs)

    @property
    def files(self):
        return [
            (self.raw / f"{q}_1.jsonl.zst", size, q)
            for q, size in self.SIZES.items()
            if q >= self.min_quality
        ]

    def _download(self):
        for path, size, quality in self.files:
            if not path.exists() or path.stat().st_size != size:
                download(
                    f"{self.URL}/{path.name}", path, size, self.CHECKSUMS.get(quality)
                )

    def _documents(self):
        for path, _, quality in self.files:
            with zstd.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    yield Document(
                        row["text"], "hplt", str(row["id"]), row.get("u"), quality
                    )
