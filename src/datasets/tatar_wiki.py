import pyarrow.parquet as pq

from src.datasets.source import Document, SourceDataset, download


class TatarWikiDataset(SourceDataset):
    REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
    URL = f"https://huggingface.co/datasets/wikimedia/wikipedia/resolve/{REVISION}/20231101.tt"
    FILES = {
        "train-00000-of-00002.parquet": (
            75084206,
            "ee71284ababe44e930d9591ebd555113a515fb0c8fb464dfd42e58555b131bcc",
        ),
        "train-00001-of-00002.parquet": (
            54056850,
            "9fe969be51bf8ee5d757bd9cac85bb368ff28c4c3699b7f7841eedb3f45e402f",
        ),
    }

    def __init__(self, subset="full", data_dir="data/tatar_wiki", **kwargs):
        if subset not in ("sample", "full"):
            raise ValueError("Invalid Wiki subset")
        self.subset = subset
        if subset == "sample":
            limit = kwargs.get("max_documents")
            kwargs["max_documents"] = 1000 if limit is None else min(limit, 1000)
        super().__init__(data_dir, f"{self.REVISION}-{subset}", **kwargs)

    @property
    def files(self):
        return [
            (self.raw / self.REVISION / name, size, sha)
            for name, (size, sha) in self.FILES.items()
            if self.subset == "full" or name.startswith("train-00000")
        ]

    def _download(self):
        for path, size, sha in self.files:
            if not path.exists() or path.stat().st_size != size:
                download(f"{self.URL}/{path.name}", path, size, sha)

    def _documents(self):
        # Sample evenly across the dump, whose articles are ordered by ID.
        files = [pq.ParquetFile(path) for path, _, _ in self.files]
        total = sum(f.metadata.num_rows for f in files)
        limit = min(total, self.max_documents or total)
        index = 0
        for file in files:
            for batch in file.iter_batches(batch_size=512):
                start, end = index, index + len(batch)
                index = end
                if self.subset == "full" and limit < total:
                    indices = [
                        i - start
                        for i in range(start, end)
                        if (i + 1) * limit // total > i * limit // total
                    ]
                    if not indices:
                        continue
                    batch = batch.take(indices)
                for row in batch.to_pylist():
                    yield Document(row["text"], "wiki", str(row["id"]), row.get("url"))
