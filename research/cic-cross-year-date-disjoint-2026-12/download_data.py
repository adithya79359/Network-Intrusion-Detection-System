"""Obtain original CIC flow CSVs without downloading raw PCAPs or logs.

Uses Python's standard library. CIC2017's current portal requires registration;
provide the official ZIP yourself or pass its download URL after registration.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import zipfile


PORTAL_2017 = "https://cicresearch.ca/CICDataset/CIC-IDS-2017/"
S3_BASE = "https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/"
S3_PREFIX = "Processed Traffic Data for ML Algorithms/"
CHUNK_BYTES = 1024 * 1024
USER_AGENT = "ids-research-dataset-helper/1.0"


def open_url(url: str, *, headers: dict | None = None):
    if urlsplit(url).scheme != "https":
        raise ValueError("Dataset URLs must use HTTPS.")
    return urlopen(Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}), timeout=60)


def list_2018() -> list[dict]:
    """List only processed ML CSV objects, following S3 pagination."""
    items, token = [], None
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        params = {"list-type": "2", "prefix": S3_PREFIX}
        if token:
            params["continuation-token"] = token
        with open_url(S3_BASE + "?" + urlencode(params)) as response:
            root = ET.fromstring(response.read())
        for node in root.findall("s:Contents", ns):
            key = node.findtext("s:Key", namespaces=ns)
            if key and key.lower().endswith(".csv"):
                items.append({"name": PurePosixPath(key).name,
                              "size": int(node.findtext("s:Size", namespaces=ns)),
                              "url": S3_BASE + quote(key, safe="/"),
                              "etag": node.findtext("s:ETag", namespaces=ns)})
        if root.findtext("s:IsTruncated", namespaces=ns) != "true":
            break
        token = root.findtext("s:NextContinuationToken", namespaces=ns)
        if not token:
            raise ValueError("S3 returned a truncated listing without a continuation token.")
    if not items:
        raise ValueError("The official bucket returned no processed CSVs; check its current layout.")
    return sorted(items, key=lambda item: item["name"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, expected_size: int | None = None,
             retries: int = 3) -> str:
    """Download atomically, resume partial downloads when the server supports it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if expected_size is not None and target.stat().st_size == expected_size:
            print(f"Keeping {target.name} (existing file matches listed byte count).", flush=True)
            return sha256(target)
        raise ValueError(f"{target} already exists with an unverified/different size. "
                         "Use another --dest or inspect and remove this file manually.")
    partial = target.with_name(target.name + ".part")
    for attempt in range(1, retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if expected_size is not None and offset > expected_size:
            raise ValueError(f"Partial download {partial} exceeds the expected size.")
        if expected_size is not None and offset == expected_size:
            os.replace(partial, target)
            return sha256(target)
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with open_url(url, headers=headers) as response:
                if "text/html" in response.headers.get("Content-Type", "").lower():
                    raise ValueError("The server returned an HTML page rather than a dataset. "
                                     "Complete the official registration/download step first.")
                resumed = offset > 0 and response.status == 206
                if resumed:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError("Server returned an unexpected byte range; partial file retained.")
                else:
                    offset = 0
                response_length = response.headers.get("Content-Length")
                total = expected_size
                if response_length is not None:
                    reported = offset + int(response_length)
                    if total is not None and reported != total:
                        raise ValueError(f"Listed size {total} differs from HTTP size {reported}.")
                    total = reported
                if total and shutil.disk_usage(target.parent).free < total - offset:
                    raise ValueError(f"Insufficient free disk space for {target.name}.")
                received, last_report = offset, 0.0
                with partial.open("ab" if resumed else "wb") as handle:
                    while block := response.read(CHUNK_BYTES):
                        handle.write(block)
                        received += len(block)
                        now = time.monotonic()
                        if now - last_report >= 5:
                            suffix = f" / {total / 1e6:.1f} MB" if total else " MB"
                            print(f"{target.name}: {received / 1e6:.1f}{suffix}", flush=True)
                            last_report = now
                if total is not None and received != total:
                    raise OSError(f"Incomplete transfer: {received} of {total} bytes.")
            os.replace(partial, target)
            digest = sha256(target)
            print(f"Completed {target.name} ({target.stat().st_size:,} bytes).", flush=True)
            return digest
        except (URLError, TimeoutError, ConnectionError, OSError) as exc:
            if isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                raise
            if attempt == retries:
                raise RuntimeError(f"Download failed after {retries} attempts; "
                                   f"partial data retained at {partial}: {exc}") from exc
            print(f"Transfer interrupted; retry {attempt}/{retries - 1}: {exc}", file=sys.stderr)
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("Download did not complete.")


def csv_members(archive: zipfile.ZipFile, destination: Path,
                patterns: list[str] | None = None) -> list[tuple[zipfile.ZipInfo, Path]]:
    """Validate every ZIP path before selecting CSVs; reject traversal and links."""
    root = destination.resolve()
    members, names = [], set()
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        parts = PurePosixPath(name)
        if (parts.is_absolute() or ".." in parts.parts or ":" in name
                or stat.S_ISLNK(info.external_attr >> 16)):
            raise ValueError(f"Unsafe ZIP member: {info.filename!r}")
        target = (root / Path(*parts.parts)).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"ZIP member escapes destination: {info.filename!r}")
        if info.is_dir() or "__MACOSX" in parts.parts or not name.lower().endswith(".csv"):
            continue
        if patterns and not any(fnmatch.fnmatchcase(parts.name, p) for p in patterns):
            continue
        normalized = str(target).casefold()
        if normalized in names:
            raise ValueError(f"Duplicate CSV destination in ZIP: {info.filename!r}")
        names.add(normalized)
        members.append((info, target))
    if not members:
        raise ValueError("The archive contains no matching CSV files.")
    return members


def extract_2017(archive_path: Path, destination: Path,
                 patterns: list[str] | None = None) -> list[dict]:
    # csv_members returns absolute targets, including for the default relative --dest.
    destination = destination.resolve()
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        members = csv_members(archive, destination, patterns)
        for _, target in members:
            if target.exists():
                raise ValueError(f"CSV already exists: {target}. Use a separate --dest to avoid mixing releases.")
        destination.mkdir(parents=True, exist_ok=True)
        required = sum(info.file_size for info, _ in members)
        if shutil.disk_usage(destination).free < required:
            raise ValueError(f"Need {required / 1e9:.2f} GB of free disk space to extract CSVs.")
        for info, target in members:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            print(f"Extracting {info.filename} ({info.file_size / 1e6:.1f} MB)", flush=True)
            with archive.open(info) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output, length=CHUNK_BYTES)
            if partial.stat().st_size != info.file_size:
                raise ValueError(f"Extracted size mismatch for {info.filename}.")
            os.replace(partial, target)
            records.append({"dataset": "2017", "file": str(target.relative_to(destination.parent)),
                            "size": info.file_size, "sha256": sha256(target),
                            "archive_member": info.filename})
    return records


def safe_url(url: str) -> str:
    """Keep signed query tokens out of provenance files."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["2017", "2018", "all"], default="all")
    parser.add_argument("--dest", type=Path, default=Path("data"))
    parser.add_argument("--list", action="store_true", help="List available CSVs/sizes without downloading.")
    parser.add_argument("--file", action="append", dest="patterns",
                        help="Filename glob to select a subset; repeat for multiple patterns.")
    parser.add_argument("--archive2017", type=Path, help="Path to official MachineLearningCSV.zip.")
    parser.add_argument("--url2017", help="Official HTTPS ZIP URL obtained after CIC registration.")
    args = parser.parse_args(argv)
    if args.archive2017 and args.url2017:
        parser.error("Choose --archive2017 or --url2017, not both.")
    include_2017, include_2018 = args.dataset in {"2017", "all"}, args.dataset in {"2018", "all"}
    if include_2017 and not args.list and not (args.archive2017 or args.url2017):
        parser.error("CIC2017 currently requires registration at " + PORTAL_2017
                     + ". Download MachineLearningCSV.zip and pass --archive2017, "
                     "or pass its official --url2017. To download only 2018 use --dataset 2018.")
    try:
        items = list_2018() if include_2018 else []
        if args.patterns:
            items = [item for item in items if any(fnmatch.fnmatchcase(item["name"], p) for p in args.patterns)]
            if include_2018 and not items:
                raise ValueError("No 2018 filenames matched --file filters. Run --list without filters.")
        if items:
            for item in items:
                print(f"2018  {item['size']:>14,} bytes  {item['name']}")
            print(f"Selected 2018 CSVs: {len(items)}; {sum(i['size'] for i in items):,} bytes.")
        if args.list:
            if include_2017:
                if args.archive2017:
                    with zipfile.ZipFile(args.archive2017) as archive:
                        for info, _ in csv_members(archive, args.dest / "2017", args.patterns):
                            print(f"2017  {info.file_size:>14,} bytes  {info.filename}")
                else:
                    print("2017: obtain MachineLearningCSV.zip after registration at " + PORTAL_2017)
                    print("Use --archive2017 PATH --list to inspect its CSVs and uncompressed sizes.")
            return 0
        args.dest.mkdir(parents=True, exist_ok=True)
        manifest_path = args.dest / "download-manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {"files": [], "note": "SHA-256 values record local downloaded bytes; "
                        "S3 multipart ETags are not SHA-256 hashes. Subset selections are not a full benchmark."}

        def save_records(records):
            by_file = {row["file"]: row for row in manifest["files"]}
            by_file.update({row["file"]: row for row in records})
            manifest["files"] = list(by_file.values())
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if include_2017:
            archive_path = args.archive2017
            if args.url2017:
                archive_path = args.dest / "archives" / "MachineLearningCSV.zip"
                download(args.url2017, archive_path)
            records = extract_2017(archive_path, args.dest / "2017", args.patterns)
            archive_hash = sha256(archive_path)
            for row in records:
                row.update(archive_sha256=archive_hash, source=safe_url(args.url2017) if args.url2017 else PORTAL_2017)
            save_records(records)
        for item in items:
            target = args.dest / "2018" / item["name"]
            digest = download(item["url"], target, item["size"])
            save_records([{"dataset": "2018", "file": str(target.relative_to(args.dest)),
                           "size": item["size"], "sha256": digest,
                           "source": item["url"], "etag": item["etag"]}])
        print(f"Saved download provenance to {manifest_path}")
        return 0
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, ET.ParseError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
