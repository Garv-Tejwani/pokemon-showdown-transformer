"""Download the full public Metamon replay set, pinned to one version, and verify every file's SHA-256.

    python -m showdown_transformer.training.fetch FOLDER            (rerunning skips files that already match)
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

REPO, VERSION = "jakegrigsby/metamon-raw-replays", "792a86b5cdbcab9696032e947483b218453a0d4f"
AGENT = {"User-Agent": "dataset-download/1.0"}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def fetch(name, size, sha, folder):
    path = folder / Path(name).name
    if path.exists() and path.stat().st_size == size and digest(path) == sha:
        return path.name, "already here"
    part = path.with_suffix(".part")
    for attempt in range(5):
        try:
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{VERSION}/{name}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r, part.open("wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            if part.stat().st_size == size and digest(part) == sha:
                part.replace(path)
                return path.name, "downloaded"
            problem = "checksum did not match"
        except OSError as e:
            problem = str(e)
        time.sleep(3 * 2 ** attempt)
    raise RuntimeError(f"{name}: {problem}")


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/datasets/{REPO}/revision/{VERSION}?blobs=true"
    with urllib.request.urlopen(urllib.request.Request(api, headers=AGENT), timeout=60) as r:
        files = [(s["rfilename"], s["size"], s["lfs"]["sha256"]) for s in json.load(r)["siblings"]
                 if s["rfilename"].endswith(".parquet")]
    assert len(files) == 46, len(files)
    with ThreadPoolExecutor(4) as pool:
        for i, done in enumerate(pool.map(lambda f: fetch(*f, folder), files), 1):
            print(i, *done, flush=True)
    (folder / "source.json").write_text(json.dumps(dict(
        repo=REPO, version=VERSION, bytes=sum(f[1] for f in files), sha256={Path(n).name: s for n, _, s in files}), indent=1))
    print("ALL FILES VERIFIED", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
