"""Set up the rajpurkarlab/ReXGradient-160K dataset and inspect a sample.

ReXGradient-160K is a gated Hugging Face dataset of 160,000 chest X-ray
studies (273,004 images, 109,487 patients) with free-text radiology
reports. This script:

  1. looks up the repository file listing and prints the folder structure
     with sizes,
  2. loads the "metadata" config (train/validation/test CSV tables) and
     prints sample rows,
  3. shows exactly how many bytes will be downloaded and asks for
     confirmation before downloading the image tar parts,
  4. downloads the deid_png.partNN files (resumable, sha256 verified),
  5. concatenates the parts, decompresses zstd if needed, and streams
     them through tar to extract the PNG images,
  6. deletes the part files after a successful extraction.

Both stages are resumable after an unexpected exit: partial part files
are continued with HTTP Range requests (verified against a sha256
sidecar), and extraction skips images already present with the correct
size.

Downloads land in the Hugging Face default dataset storage directory
(`HF_HUB_CACHE/datasets--rajpurkarlab--ReXGradient-160K`, usually
`~/.cache/huggingface/hub/...`): images under `images/`, part files
under `parts/` until extraction finishes. Override with --dest.

Gated access requires an accepted agreement and a Hugging Face login
(`huggingface-cli login` or HF_TOKEN); the token is read automatically
from the local cache or the environment.

Note: the data use agreement requires downloading only the portion of
the data needed for your project.

Usage:
    python sample_data.py                # full interactive flow
    python sample_data.py --dry_run      # show structure + download plan only
    python sample_data.py --yes          # skip the confirmation prompt
    python sample_data.py --samples     # print metadata sample rows only, no download
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path

import httpx
from datasets import load_dataset
from huggingface_hub import HfApi, constants, get_hf_file_metadata, get_token, hf_hub_url

DATASET_ID = "rajpurkarlab/ReXGradient-160K"
REPO_TYPE = "dataset"
CONFIG = "metadata"  # the only datasets-loadable config (CSV metadata tables)
PART_RE = re.compile(r"^deid_png\.part\d+$")
CHUNK = 8 * 1024 * 1024
GB = 1e9
# HF default dataset storage directory for this repo (honours HF_HOME/HF_HUB_CACHE)
HF_DEFAULT_DEST = Path(constants.HF_HUB_CACHE) / f"datasets--{DATASET_ID.replace('/', '--')}"


# ---------------------------------------------------------------- helpers

def fmt_bytes(n):
    """Compact binary size string."""
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024


def fmt_eta(seconds):
    if seconds <= 0 or seconds == float("inf"):
        return "--:--"
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{sec:02d}s"


def status(message):
    """Compact single-line status update."""
    print(f"\r\033[K{message}", end="", flush=True)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------- repository layout

def print_structure(siblings):
    """Print the repository folder structure grouped by top-level entry."""
    groups = {}
    for entry in siblings:
        name = entry.rfilename
        if PART_RE.match(name):
            top = "deid_png.partNN"  # collapse the tar parts into one row
        else:
            top = name.split("/", 1)[0] + "/" if "/" in name else name
        group = groups.setdefault(top, {"files": 0, "bytes": 0})
        group["files"] += 1
        group["bytes"] += entry.size or 0

    total_bytes = sum(g["bytes"] for g in groups.values())
    print(f"Repository {DATASET_ID} ({len(siblings)} files, {fmt_bytes(total_bytes)})")
    notes = {"deid_png": "zstd-compressed tar parts, concatenate + extract", "metadata": "CSV/JSON tables"}
    for top, group in sorted(groups.items(), key=lambda kv: -kv[1]["bytes"]):
        note = ""
        for key, text in notes.items():
            if top.startswith(key):
                note = f"   # {text}"
                break
        print(f"  {fmt_bytes(group['bytes']):>10}  {group['files']:>3} files  {top}{note}")
    print()


# ------------------------------------------------------------ download plan

def sha256_sidecar(dest):
    return Path(str(dest) + ".sha256")


def part_is_complete(dest, entry):
    """True when the part exists at full size and passes its sha256 sidecar.

    Parts downloaded by older runs may lack a sidecar; the hash is then
    computed once and stored for future resume checks.
    """
    size = entry.size or 0
    if not dest.exists() or dest.stat().st_size != size:
        return False
    sidecar = sha256_sidecar(dest)
    if sidecar.exists():
        return sha256_of(dest) == sidecar.read_text().strip()
    sidecar.write_text(sha256_of(dest))
    return True


def plan_downloads(parts, parts_dir):
    """Split the tar parts into already-present and missing, with sizes."""
    ready, pending, pending_bytes = [], [], 0
    for entry in parts:
        dest = parts_dir / entry.rfilename
        if part_is_complete(dest, entry):
            ready.append((entry, dest))
        else:
            pending.append((entry, dest))
            pending_bytes += entry.size or 0
    return ready, pending, pending_bytes


def confirm_download(count, pending_bytes, parts_dir, dest_root, free_bytes):
    print(f"Will download {count} file(s), {fmt_bytes(pending_bytes)} total, into {parts_dir}")
    print(f"Disk free: {fmt_bytes(free_bytes)}; parts and extracted images coexist temporarily")
    if free_bytes < pending_bytes:
        sys.exit("Not enough disk space for the download. Aborting.")
    if not sys.stdin.isatty():
        sys.exit("Confirmation required but stdin is not a tty. Re-run with --yes.")
    answer = input("Proceed with download and extraction? [y/N] ").strip().lower()
    if answer not in ("y", "yes"):
        sys.exit("Aborted; nothing was downloaded.")


# ---------------------------------------------------------------- download

def download_part(client, token, repo_file, entry, dest, index, total_parts):
    """Stream one tar part to dest with resume, progress and sha256 check."""
    meta = get_hf_file_metadata(
        hf_hub_url(DATASET_ID, repo_file, repo_type=REPO_TYPE), token=token
    )
    expected = meta.size or (entry.size or 0)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    sha256_expected = meta.etag if re.fullmatch(r"[0-9a-f]{64}", str(meta.etag)) else None

    for attempt in range(1, 5):
        existing = dest.stat().st_size if dest.exists() else 0
        resumed = 0 < existing < expected
        try:
            req_headers = dict(headers)
            if resumed:
                req_headers["Range"] = f"bytes={existing}-"
            done = existing
            started = time.time()
            with client.stream("GET", meta.location, headers=req_headers) as response:
                if resumed and response.status_code != 206:
                    done = 0  # server ignored the range, restart from zero
                response.raise_for_status()
                mode = "ab" if (resumed and response.status_code == 206) else "wb"
                with open(dest, mode) as f:
                    for block in response.iter_bytes(CHUNK):
                        f.write(block)
                        done += len(block)
                        elapsed = max(time.time() - started, 1e-9)
                        rate = (done - existing) / elapsed
                        eta = fmt_eta((expected - done) / rate) if rate > 0 else "--:--"
                        status(
                            f"  [{index}/{total_parts}] {repo_file}  "
                            f"{done / GB:6.2f}/{expected / GB:.2f} GB "
                            f"({100 * done / expected:5.1f}%)  "
                            f"{rate / 1e6:6.1f} MB/s  eta {eta}"
                        )
            if done == expected:
                computed = sha256_of(dest)
                if sha256_expected and computed != sha256_expected:
                    dest.unlink()
                    sha256_sidecar(dest).unlink(missing_ok=True)
                    raise IOError("sha256 mismatch, retrying")
                sha256_sidecar(dest).write_text(computed)
                status("")
                print(f"  [{index}/{total_parts}] {repo_file}  done ({fmt_bytes(expected)})")
                return
            raise IOError(f"incomplete download ({done} of {expected} bytes)")
        except (httpx.HTTPError, OSError) as error:
            status("")
            if attempt == 4:
                sys.exit(f"Failed to download {repo_file}: {error}")
            wait = 2 ** attempt
            print(f"  [{index}/{total_parts}] {repo_file}  error: {error}; retrying in {wait}s")
            time.sleep(wait)


# --------------------------------------------------------------- extraction

class CountedStream:
    """File-like view over concatenated parts that counts bytes read."""

    def __init__(self, paths):
        self._handles = [open(path, "rb") for path in paths]
        self.total = 0

    def read(self, size=-1):
        out = bytearray()
        while size < 0 or len(out) < size:
            want = None if size < 0 else size - len(out)
            block = b""
            while self._handles:
                block = self._handles[0].read(want)
                if block:
                    break
                self._handles[0].close()
                self._handles.pop(0)
            if not block:
                break
            out += block
            self.total += len(block)
            if size < 0:
                break
        return bytes(out)

    def close(self):
        for handle in self._handles:
            handle.close()
        self._handles = []


ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
GZIP_MAGIC = b"\x1f\x8b"


def open_tar_stream(parts):
    """Open the concatenated parts as a tar stream, decompressing if needed.

    The deid_png.partNN files are one zstd-compressed tar archive split
    into fixed-size segments, so the concatenated stream must be passed
    through a zstd decompressor before tarfile can parse it. The format
    is detected from the magic bytes at the head of the first part; plain
    (uncompressed) tar and gzip streams are also handled.

    Returns (fileobj, tar_mode, raw_stream): fileobj yields tar bytes for
    tarfile, raw_stream is the CountedStream used for progress reporting.
    """
    with open(parts[0], "rb") as f:
        magic = f.read(4)
    stream = CountedStream(parts)
    if magic == ZSTD_MAGIC:
        try:  # Python 3.14+ standard library
            from compression import zstd as zstd_module
            return zstd_module.ZstdFile(stream), "r|", stream
        except ImportError:
            pass
        try:  # third-party fallback
            import zstandard
            return zstandard.ZstdDecompressor().stream_reader(stream), "r|", stream
        except ImportError:
            stream.close()
            sys.exit(
                "The image parts are zstd-compressed. Use Python 3.14+ or "
                "install a zstd decoder: pip install zstandard"
            )
    if magic == GZIP_MAGIC:
        return stream, "r|gz", stream
    return stream, "r|", stream


def extract_parts(parts, images_dir):
    """Stream the concatenated parts straight through tar into images_dir.

    Members already present with the correct size are skipped, so an
    interrupted extraction resumes instead of starting over.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    fileobj, tar_mode, stream = open_tar_stream(parts)
    total_bytes = sum(path.stat().st_size for path in parts)
    file_count, skipped, started, last_report = 0, 0, time.time(), 0.0

    with tarfile.open(fileobj=fileobj, mode=tar_mode) as archive:
        for member in archive:
            if member.isfile():
                file_count += 1
                target = images_dir / member.name
                if target.exists() and target.stat().st_size == member.size:
                    skipped += 1
                    continue
            try:
                archive.extract(member, images_dir, filter="data")
            except TypeError:  # Python without the filter argument
                archive.extract(member, images_dir)
            now = time.time()
            if now - last_report >= 2.0:
                rate = stream.total / max(now - started, 1e-9)
                status(
                    f"  extract: {file_count:,} files  {stream.total / GB:6.2f}/"
                    f"{total_bytes / GB:.2f} GB ({100 * stream.total / total_bytes:5.1f}%)  "
                    f"{rate / 1e6:6.1f} MB/s  eta {fmt_eta((total_bytes - stream.total) / rate)}"
                )
                last_report = now
    stream.close()
    status("")
    return file_count, skipped


# ------------------------------------------------------------------- sample

def print_first_rows(dataset, num_rows, max_field_chars):
    for i, row in enumerate(dataset.select(range(min(num_rows, len(dataset))))):
        print(f"===== Row {i} =====")
        for key, value in row.items():
            text = str(value).replace("\n", " ")
            if len(text) > max_field_chars:
                text = text[:max_field_chars] + f"... [{len(text) - max_field_chars} chars truncated]"
            print(f"  {key}: {text}")
        print()


# --------------------------------------------------------------------- main

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_rows", type=int, default=5,
                        help="number of rows to print from the test split (default: 5)")
    parser.add_argument("--max_field_chars", type=int, default=300,
                        help="truncate each field after this many characters (default: 300)")
    parser.add_argument("--dest", type=Path, default=HF_DEFAULT_DEST,
                        help=f"output root for images and part files "
                             f"(default: {HF_DEFAULT_DEST})")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="skip the download confirmation prompt")
    parser.add_argument("--dry_run", action="store_true",
                        help="only show the folder structure and download plan")
    parser.add_argument("--samples", action="store_true",
                        help="only print metadata sample rows and exit; "
                             "no image download or extraction is triggered")
    parser.add_argument("--force", action="store_true",
                        help="re-download and re-extract even if a previous run completed")
    return parser.parse_args()


def main():
    args = parse_args()
    parts_dir = args.dest / "parts"
    images_dir = args.dest / "images"
    marker = images_dir / ".extract_complete.json"

    # 0. metadata sample rows
    dataset = load_dataset(DATASET_ID, CONFIG, split="test")
    print(f"Loaded {DATASET_ID} [{CONFIG}] split=test")
    print(f"  rows:    {len(dataset):,}")
    print(f"  columns: {dataset.column_names}\n")
    print_first_rows(dataset, args.num_rows, args.max_field_chars)

    if args.samples:
        print("--samples: metadata rows printed; no image download or extraction performed.")
        return

    # 1. repository lookup and folder structure
    api = HfApi()
    info = api.dataset_info(DATASET_ID, files_metadata=True)
    print_structure(info.siblings)

    # 2. image download plan
    parts = [entry for entry in info.siblings if PART_RE.match(entry.rfilename)]
    ready, pending, pending_bytes = plan_downloads(parts, parts_dir)
    parts_total = sum(entry.size or 0 for entry in parts)
    extracted_before = marker.exists()

    print(f"Image tar parts: {len(parts)} files, {fmt_bytes(parts_total)}")
    print(f"  already on disk: {len(ready)} | to download: {len(pending)} ({fmt_bytes(pending_bytes)})")
    if extracted_before:
        print(f"  images already extracted (marker {marker}); use --force to redo")

    if args.dry_run:
        print("\nDry run: nothing downloaded.")
        return

    if extracted_before and not args.force:
        # clean up any part files left behind by an interrupted earlier run
        leftover = sorted(parts_dir.glob("deid_png.part*")) if parts_dir.exists() else []
        freed = sum(path.stat().st_size for path in leftover)
        for path in leftover:
            path.unlink()
            sha256_sidecar(path).unlink(missing_ok=True)
        note = f" (deleted {len(leftover)} leftover part files, freed {fmt_bytes(freed)})" if leftover else ""
        print(f"\nImages already extracted{note}; skipping download. Use --force to redo.")
    else:
        # 3. confirm, then download the missing parts
        if pending:
            # create the destination and parts directories on the fly so the
            # disk check and the part downloads below never hit a missing path
            args.dest.mkdir(parents=True, exist_ok=True)
            parts_dir.mkdir(parents=True, exist_ok=True)
            if not args.yes and not args.force:
                free = shutil.disk_usage(args.dest).free
                confirm_download(len(pending), pending_bytes, parts_dir, args.dest, free)
            token = get_token()
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=None)) as client:
                for index, (entry, dest) in enumerate(pending, start=len(ready) + 1):
                    download_part(client, token, entry.rfilename, entry, dest, index, len(parts))

        # 4. extract (resumable), 5. write the marker, then delete the parts
        all_parts = [parts_dir / entry.rfilename for entry in parts]
        file_count, skipped = extract_parts(all_parts, images_dir)
        marker.write_text(json.dumps({"parts": len(parts), "files": file_count,
                                      "images_dir": str(images_dir)}, indent=2))
        freed = sum(path.stat().st_size for path in all_parts)
        for path in all_parts:
            path.unlink()
            sha256_sidecar(path).unlink(missing_ok=True)
        resume_note = f" ({skipped:,} already present, skipped)" if skipped else ""
        print(f"Extracted {file_count:,} images into {images_dir}{resume_note}; "
              f"deleted {len(all_parts)} part files, freed {fmt_bytes(freed)}")
        print()



if __name__ == "__main__":
    main()