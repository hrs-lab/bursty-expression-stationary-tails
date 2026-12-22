"""Fetch only measured data and segmentation results from the two public sources.
Run via reconstruct.py. Supply GAL10_ZIP for an existing complete OSF file.
"""

from pathlib import Path
from urllib.request import Request, urlopen
import hashlib, os, io, time

cache = Path(os.environ.get("FISH_CACHE", Path(__file__).resolve().parent / "cache"))
N = 1313030274
osf_url = "https://osf.io/download/wamg7/"
bay_url = "https://zenodo.org/api/records/830056/files/mgschiavon/BayFish-v1.0.0.zip/content"
parts = [
    ("osfhead", 0, 13734000, "019fee512f617a7f92d118f4b0186f87255257fc78a7b45bb9e1964b642ec941"),
    (
        "osfextra",
        1302000000,
        1302899999,
        "6e91a90705853b70e2f7eb342d32ecc5dedf5c5deca5a6a2a9daf1c9c4324a5d",
    ),
    (
        "osftail",
        1302900000,
        N - 1,
        "112e03903a6628c948d41ff9f700d7abf67ead2df465fd86997d2a8f9dcea089",
    ),
]


def read(url, key, sha, i=None, j=None):
    f = cache / key
    if f.exists():
        data = f.read_bytes()
    else:
        headers = {"User-Agent": "smFISH-public-data-reanalysis/1.0"}
        if i is not None:
            headers["Range"] = f"bytes={i}-{j}"
        for k in range(3):
            try:
                with urlopen(Request(url, headers=headers), timeout=120) as r:
                    if i is not None and (
                        r.status != 206 or r.headers["Content-Range"] != f"bytes {i}-{j}/{N}"
                    ):
                        raise IOError(
                            "Range request unsupported. Download wamg7 from OSF and set GAL10_ZIP."
                        )
                    data = r.read()
                break
            except OSError:
                if k == 2:
                    raise
                time.sleep(2 * (k + 1))
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Unexpected source version: " + key)
    if not f.exists():
        f.write_bytes(data)
    return data


class Archive(io.RawIOBase):
    # Expose byte ranges as a seekable file without filling missing image data with zeros.
    def __init__(self, parts):
        self.parts = parts
        self.pos = 0

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, pos, whence=0):
        self.pos = [0, self.pos, N][whence] + pos
        return self.pos

    def read(self, n=-1):
        n = N - self.pos if n < 0 else min(n, N - self.pos)
        out = []
        while n > 0:
            for begin, b in self.parts.items():
                if begin <= self.pos < begin + len(b):
                    k = self.pos - begin
                    block = b[k : k + n]
                    out.append(block)
                    self.pos += len(block)
                    n -= len(block)
                    break
            else:
                raise IOError("Requested unavailable image bytes")
        return b"".join(out)


def get_data():
    cache.mkdir(exist_ok=True, parents=True)
    bb = read(
        bay_url, "bayzip", "aedeace6256e00580c5224390392ffb7ea33c70ca3da971f72369bc7d9f39236"
    )
    if os.environ.get("GAL10_ZIP"):
        src = Path(os.environ["GAL10_ZIP"])
        with src.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == "9a7bccf6aefc894b0558d88742160f231d2dba73e35b7fcc8f1fc75ce8573dbd"
            )
    else:
        src = Archive({i: read(osf_url, key, sha, i, j) for key, i, j, sha in parts})
    return io.BytesIO(bb), src
