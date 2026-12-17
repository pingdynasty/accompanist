"""Fetch the project datasets into ``$DATA_DIR`` (DEL1).

Each dataset is handled by one function that is safe to re-run: it skips files
already present (by checksum where the source publishes one, otherwise by size),
resumes partial downloads, and writes a licence file next to the data. Datasets
are never committed; only this script is.

These scripts need network access, so they run in a Worker task and never in a
gate. Run all datasets, or a subset:

    python scripts/download_datasets.py                       # all
    python scripts/download_datasets.py --datasets groove,weimar,jht
    python scripts/download_datasets.py --max-file-bytes 2000000000

``--max-file-bytes`` skips any single remote file larger than the cap (0 means
no cap); use it to pull the small, symbolic assets first and leave multi-gigabyte
audio archives for a later re-run, which resumes by skipping what is already here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.error
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

USER_AGENT = "accompanist-dataset-downloader/1.0 (+https://github.com/; research use)"
CHUNK = 1024 * 1024
ALL_DATASETS = ("groove", "weimar", "jht", "filobass", "jazzsamba", "filosax", "mma_songs")


def log(msg: str) -> None:
    print(msg, flush=True)


def data_dir() -> Path:
    raw = os.environ.get("DATA_DIR")
    if not raw:
        raise SystemExit("DATA_DIR is not set; it is provided by the project environment")
    return Path(raw)


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def sha1sum(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def write_license(dir_path: Path, text: str) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "LICENSE.txt").write_text(text.strip() + "\n", encoding="utf-8")


def http_json(url: str, timeout: int = 60) -> dict:
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    expected_sha1: str | None = None,
    expected_size: int | None = None,
    timeout: int = 120,
) -> str:
    """Download ``url`` to ``dest``, resuming and skipping work already done.

    Returns "present" if the verified file was already there, else "downloaded".
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_sha1 is not None:
            if sha1sum(dest) == expected_sha1:
                return "present"
        elif expected_md5 is not None:
            if md5sum(dest) == expected_md5:
                return "present"
        elif expected_size is not None:
            if dest.stat().st_size == expected_size:
                return "present"
        else:
            return "present"
        dest.unlink()  # corrupt or stale; re-fetch

    part = dest.with_name(dest.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    req = Request(url, headers={"User-Agent": USER_AGENT})
    if existing:
        req.add_header("Range", f"bytes={existing}-")

    with urlopen(req, timeout=timeout) as resp:
        resumed = existing and getattr(resp, "status", 200) == 206
        mode = "ab" if resumed else "wb"
        with open(part, mode) as fh:
            shutil.copyfileobj(resp, fh, CHUNK)

    if expected_size is not None and part.stat().st_size != expected_size:
        raise RuntimeError(
            f"size mismatch for {dest.name}: got {part.stat().st_size}, want {expected_size}"
        )
    if expected_md5 is not None:
        actual = md5sum(part)
        if actual != expected_md5:
            raise RuntimeError(f"md5 mismatch for {dest.name}: got {actual}, want {expected_md5}")
    if expected_sha1 is not None:
        actual = sha1sum(part)
        if actual != expected_sha1:
            raise RuntimeError(
                f"sha1 mismatch for {dest.name}: got {actual}, want {expected_sha1}"
            )
    part.replace(dest)
    return "downloaded"


def unzip_idempotent(zip_path: Path, dest_dir: Path) -> int:
    """Extract members of ``zip_path`` into ``dest_dir`` without redoing finished work.

    A member is skipped when a file of the recorded size already exists at its
    target, so an interrupted extraction can be resumed by re-running.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = dest_dir / info.filename
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            zf.extract(info, dest_dir)
            extracted += 1
    return extracted


def untar_idempotent(tar_path: Path, dest_dir: Path) -> int:
    """Extract members of a ``.tar.gz`` into ``dest_dir`` without redoing work.

    A regular-file member is skipped when a file of the recorded size already
    exists at its target, so an interrupted extraction resumes on a re-run.
    Members with absolute paths or ``..`` components (path traversal) are
    refused. Returns the number of files newly written.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    extracted = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_root) + os.sep):
                raise RuntimeError(f"unsafe path in archive: {member.name!r}")
            if target.exists() and target.stat().st_size == member.size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, open(target, "wb") as fh:
                shutil.copyfileobj(src, fh, CHUNK)
            extracted += 1
    return extracted


# --- datasets ---------------------------------------------------------------


def dataset_groove(root: Path, _max_bytes: int) -> str:
    out = root / "groove"
    zip_path = out / "groove-v1.0.0-midionly.zip"
    if not zip_path.exists():
        return "groove: SKIPPED (archive groove-v1.0.0-midionly.zip not found in $DATA_DIR/groove)"
    extracted = unzip_idempotent(zip_path, out)
    write_license(
        out,
        """
Groove MIDI Dataset (groove-v1.0.0-midionly)
Source: https://magenta.tensorflow.org/datasets/groove
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
SPDX: CC-BY-4.0  (https://creativecommons.org/licenses/by/4.0/)
Obtained: unpacked from groove-v1.0.0-midionly.zip already present in this directory.
""",
    )
    return f"groove: unpacked ({extracted} new files), licence written"


def dataset_weimar(root: Path, _max_bytes: int) -> str:
    out = root / "wjazzd"
    db = out / "wjazzd.db"
    if not db.exists():
        return "weimar: SKIPPED (wjazzd/wjazzd.db not found in $DATA_DIR)"
    license_text = _weimar_license_from_db(db)
    write_license(out, license_text)
    return "weimar: licence written"


def _weimar_license_from_db(db: Path) -> str:
    import sqlite3

    statement = ""
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT license FROM db_info LIMIT 1").fetchone()
            if row and row[0]:
                statement = str(row[0]).strip()
        finally:
            con.close()
    except sqlite3.DatabaseError:
        statement = ""
    if not statement:
        statement = (
            "Open Database License (ODbL) 1.0 with the Database Contents License 1.0; "
            "see http://opendatacommons.org/licenses/odbl/1.0/"
        )
    return f"""
Weimar Jazz Database (WJazzD)
Source: https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db
Licence: Open Database License (ODbL) 1.0 + Database Contents License (DbCL) 1.0
SPDX: ODbL-1.0
Licence statement recorded inside the database (db_info.license):
{statement}
Note: the underlying recordings and compositions keep their own copyrights.
Obtained: database was placed in $DATA_DIR by the project before this task.
"""


def dataset_jht(root: Path, _max_bytes: int) -> str:
    out = root / "jht"
    tb = out / "treebank.json"
    if not tb.exists():
        return "jht: SKIPPED (jht/treebank.json not found in $DATA_DIR)"
    write_license(
        out,
        """
Jazz Harmony Treebank (JHT)
Source: https://github.com/DCMLab/JazzHarmonyTreebank
Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
SPDX: CC-BY-NC-SA-4.0  (https://creativecommons.org/licenses/by-nc-sa/4.0/)
Note: licence confirmed from the repository's LICENSE.md.
Obtained: treebank.json was placed in $DATA_DIR by the project before this task.
""",
    )
    return "jht: licence written"


def dataset_filobass(root: Path, max_bytes: int) -> str:
    out = root / "filobass"
    repo = "xavriley/FiloBass"
    tree = http_json(f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true")
    files = [e for e in tree if e.get("type") == "file"]
    downloaded = present = skipped_large = 0
    for entry in sorted(files, key=lambda e: e.get("size", 0)):
        path = entry["path"]
        size = int(entry.get("size", 0))
        if max_bytes and size > max_bytes:
            skipped_large += 1
            continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
        result = download_file(url, out / path, expected_size=size)
        if result == "downloaded":
            downloaded += 1
        else:
            present += 1
    write_license(
        out,
        """
FiloBass: A Dataset and Corpus Based Study of Jazz Basslines
Source: https://huggingface.co/datasets/xavriley/FiloBass
Paper (Zenodo): https://doi.org/10.5281/zenodo.10265335
Licence: MIT (as published on the Hugging Face dataset card)
SPDX: MIT
Note: built on the backing tracks used by FiloSax; the aligned MIDI, MusicXML
scores and bass annotations are what this project uses.
""",
    )
    tail = f", {skipped_large} over the size cap left for a re-run" if skipped_large else ""
    return f"filobass: {downloaded} downloaded, {present} already present{tail}, licence written"


def dataset_jazzsamba(root: Path, max_bytes: int) -> str:
    out = root / "jazzsamba"
    record = http_json("https://zenodo.org/api/records/24626406")
    license_id = (record.get("metadata", {}).get("license", {}) or {}).get("id", "cc-by-nc-sa-4.0")
    downloaded = present = skipped_large = 0
    unzipped = 0
    for entry in sorted(record.get("files", []), key=lambda e: e.get("size", 0)):
        key = entry["key"]
        size = int(entry.get("size", 0))
        checksum = entry.get("checksum", "")
        md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        if max_bytes and size > max_bytes:
            skipped_large += 1
            continue
        url = entry["links"]["self"]
        result = download_file(url, out / key, expected_md5=md5, expected_size=size)
        if result == "downloaded":
            downloaded += 1
        else:
            present += 1
        if key.endswith(".zip"):
            unzipped += unzip_idempotent(out / key, out)
    write_license(
        out,
        f"""
JazzSAMBA: Synchronous and Asynchronous Multi-take Band Audio of Jazz Standards
Source: https://zenodo.org/records/24626406  (https://doi.org/10.5281/zenodo.24626406)
Project page: https://pnlong.github.io/jazzsamba-demo/
Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
SPDX: {license_id.upper()}  (https://creativecommons.org/licenses/by-nc-sa/4.0/)
Note: a full LICENSE ships inside JazzSAMBA-catalog.zip; this file records the
licence Zenodo publishes for the record.
""",
    )
    tail = ""
    if skipped_large:
        tail = (
            f", {skipped_large} archive(s) over the size cap left for a re-run "
            "(re-run without --max-file-bytes to fetch the full audio stems)"
        )
    return (
        f"jazzsamba: {downloaded} downloaded, {present} already present, "
        f"{unzipped} new files unpacked{tail}, licence written"
    )


def dataset_filosax(root: Path, _max_bytes: int) -> str:
    out = root / "filosax"
    write_license(
        out,
        """
FiloSax: A Dataset of Annotated Jazz Saxophone Recordings
Source: https://dave-foster.github.io/filosax/
Data access: Zenodo, gated. Download permission is granted only after agreeing
to the usage terms, so this dataset cannot be fetched automatically and no data
is downloaded by this script.

Licence terms (from the project site; copyright material, by permission only):
  - Usable only by the individual granted access and their research group;
    permission is not transferable.
  - Non-commercial research use only.
  - May not be sold, leased, published or redistributed to any third party
    without written permission from the Filosax administrator.
  - Publicly released results must cite: D. Foster and S. Dixon (2021),
    "Filosax: A Dataset of Annotated Jazz Saxophone Recordings", ISMIR 2021.

How to obtain (manual, one time):
  1. Request access on Zenodo and agree to the usage terms (a smaller
     "Filosax Lite", 2 tracks, is available for testing).
  2. The downloadable data holds the saxophone recordings and annotations.
     Backing tracks are not redistributed: buy the listed files from
     jazzbooks.com (wish lists "Filosax Full"/"Filosax Lite"), place them in
     the dataset's /Aebersold folder, and run its Scripts/Compile_Backing.py.
  3. Place the unpacked dataset under this directory ($DATA_DIR/filosax/).
  The mirdata loader ("pip install mirdata", id "filosax") can then read it.
""",
    )
    data_present = any(p.name != "LICENSE.txt" for p in out.iterdir())
    state = "data present" if data_present else "no data (gated; see LICENSE.txt)"
    return f"filosax: licence and access note written, {state}"


MMA_SONGS_VERSION = "25.05.0"
MMA_SONGS_URL = f"https://www.mellowood.ca/mma/examples/mma-songs-{MMA_SONGS_VERSION}.tar.gz"
# SHA1 published next to the download link on the MMA examples page.
MMA_SONGS_SHA1 = "c7b14df31446193490b0f86d720c9c1d9daad73a"


def dataset_mma_songs(root: Path, _max_bytes: int) -> str:
    out = root / "mma_songs"
    archive = out / f"mma-songs-{MMA_SONGS_VERSION}.tar.gz"
    result = download_file(MMA_SONGS_URL, archive, expected_sha1=MMA_SONGS_SHA1, timeout=120)
    unpacked = untar_idempotent(archive, out)
    write_license(
        out,
        """
MMA Songs archive (mma-songs-25.05.0)
Source: https://www.mellowood.ca/mma/examples/examples.html
  archive: https://www.mellowood.ca/mma/examples/mma-songs-25.05.0.tar.gz
Contents: ~1,354 jazz standards (and a few country/Latin tunes) as MMA chord
  charts (.mma text files). No audio or MIDI; symbolic changes only.
Licence: Educational / private-research use only - not an open licence, no redistribution.
Stated terms (verbatim, from the source page):
  "Please respect other people's copyrights - these files are supplied for
   educational purposes only and should most likely not be used for public
   performance."
Treatment: private research use only. These charts are NOT redistributed and
  are never committed to the project; they stay in $DATA_DIR on the research
  machine. The MMA tool itself is GPL, but these song files are third-party
  transcriptions whose underlying compositions keep their own copyrights.
Obtained: downloaded and unpacked by scripts/download_datasets.py.
""",
    )
    tail = "" if result == "downloaded" else " (archive already present)"
    return f"mma_songs: {unpacked} new files unpacked{tail}, licence written"


DISPATCH = {
    "groove": dataset_groove,
    "weimar": dataset_weimar,
    "jht": dataset_jht,
    "filobass": dataset_filobass,
    "jazzsamba": dataset_jazzsamba,
    "filosax": dataset_filosax,
    "mma_songs": dataset_mma_songs,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch project datasets into $DATA_DIR (DEL1).")
    parser.add_argument(
        "--datasets",
        default="all",
        help="comma-separated subset to run, or 'all' (default). "
        f"Choices: {', '.join(ALL_DATASETS)}",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=0,
        help="skip any single remote file larger than this many bytes (0 = no cap)",
    )
    parser.add_argument("--data-dir", help="override $DATA_DIR")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.data_dir) if args.data_dir else data_dir()
    if args.datasets == "all":
        selected = list(ALL_DATASETS)
    else:
        selected = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in selected if d not in DISPATCH]
    if unknown:
        raise SystemExit(
            f"unknown dataset(s): {', '.join(unknown)}; choices: {', '.join(ALL_DATASETS)}"
        )

    root.mkdir(parents=True, exist_ok=True)
    log(f"Data directory: {root}")
    failures: list[str] = []
    for name in selected:
        log(f"\n== {name} ==")
        try:
            log(DISPATCH[name](root, args.max_file_bytes))
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            msg = f"{name}: FAILED ({exc.__class__.__name__}: {exc})"
            log(msg)
            failures.append(msg)

    log("\n== summary ==")
    if failures:
        log(f"{len(failures)} dataset(s) failed; re-run to resume:")
        for f in failures:
            log(f"  {f}")
        return 1
    log("all selected datasets handled")
    return 0


if __name__ == "__main__":
    sys.exit(main())
