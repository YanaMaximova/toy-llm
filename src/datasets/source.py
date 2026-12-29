import hashlib
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import requests
from tqdm.auto import tqdm

from src.datasets.base_text_dataset import BaseTextDataset
from src.utils.io_utils import ROOT_PATH


@dataclass
class Document:
    text: str
    source: str
    id: str
    url: str | None = None
    quality: float | None = None


def download(url, path, size, checksum=None):
    """Resume a partial transfer only when the server honors the range."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset >= size:
            offset = 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                if r.status_code != 206:
                    offset = 0
                elif not r.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise ValueError("Unexpected HTTP range")
                with tmp.open("ab" if offset else "wb") as out, tqdm(
                    total=size,
                    initial=offset,
                    unit="B",
                    unit_scale=True,
                    desc=path.name,
                ) as progress:
                    for chunk in r.iter_content(1024 * 1024):
                        progress.update(out.write(chunk))
            if tmp.stat().st_size != size:
                raise IOError(f"Wrong size for {path}")
            if checksum:
                with tmp.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                        raise IOError(f"Checksum mismatch: {path}")
            tmp.replace(path)
            return
        except (requests.RequestException, IOError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


class SourceDataset(BaseTextDataset):
    """A standalone source exposes all selected documents, without splitting."""

    def __init__(self, data_dir, selection, max_documents=None, block_size=256):
        if max_documents is not None and max_documents <= 0:
            raise ValueError("max_documents must be positive")
        self.raw = ROOT_PATH / data_dir / "raw"
        self.max_documents = max_documents
        self.selection = f"{selection}-{max_documents}"
        super().__init__(Path(data_dir) / self.selection, "train", block_size)

    def _is_downloaded(self):
        return all(
            p.is_file() and p.stat().st_size == size for p, size, _ in self.files
        )

    def iter_documents(self):
        return islice(self._documents(), self.max_documents)

    def iter_texts(self):
        for doc in self.iter_documents():
            yield doc.text
