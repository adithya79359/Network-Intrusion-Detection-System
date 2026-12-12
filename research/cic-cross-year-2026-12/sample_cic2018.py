"""Build a reproducible block sample of each public CSE-CIC-IDS2018 ML CSV.

Each of 48 equal byte strata contributes one randomly located 320 KiB window.
Keep complete lines only, preserving original headers and daily file boundaries.
This is a clustered sample and does not guarantee coverage of short attack bursts.
"""
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
from pathlib import Path
import random
import time

from download_data import list_2018, open_url, sha256


BASE = Path("data")
OUT = BASE / "sampled2018"
PARTS = BASE / "windows2018"
SEED, STRATA, WIDTH = 20261212, 48, 320 * 1024


def fetch(item, start, stop):
    path = PARTS / item["name"].removesuffix(".csv") / f"{item['etag'].strip(chr(34))}_{start}_{stop}.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == stop - start:
        return path.read_bytes()
    local = BASE / "2018" / item["name"]
    if local.is_file() and local.stat().st_size == item["size"]:
        with local.open("rb") as f:
            f.seek(start)
            data = f.read(stop - start)
    else:
        for attempt in range(5):
            try:
                headers = {"Range": f"bytes={start}-{stop-1}", "If-Match": item["etag"]}
                with open_url(item["url"], headers=headers) as response:
                    expected = f"bytes {start}-{stop-1}/{item['size']}"
                    if response.status != 206 or response.headers["Content-Range"] != expected:
                        raise ValueError(f"Unexpected S3 range for {item['name']}")
                    data = response.read()
                    if len(data) != stop-start:
                        raise OSError("Short response")
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1 + attempt)
        path.write_bytes(data)
    return data


def main():
    items = list_2018()
    if len(items) != 10:
        raise ValueError("The bucket listing has changed. Review filenames before sampling.")
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs = {}
        for item in items:
            rng = random.Random(f"{SEED}-{item['name']}")
            size = item["size"]
            ranges = [(0, 8192)]
            for i in range(STRATA):
                start = rng.randint(max(8192, size*i//STRATA), size*(i+1)//STRATA-WIDTH)
                ranges.append((start, start+WIDTH))
            jobs[item["name"]] = [(a,b,pool.submit(fetch,item,a,b)) for a,b in ranges]
        for item in items:
            ranges = jobs[item["name"]]
            header = ranges[0][2].result().split(b"\n",1)[0].rstrip(b"\r")
            if not header.lower().endswith(b"label"):
                raise ValueError(f"Unrecognized header in {item['name']}")
            path = OUT / item["name"]
            windows = []
            with path.with_suffix(".tmp").open("wb") as f:
                f.write(header+b"\n")
                for start,stop,future in ranges[1:]:
                    data = future.result()
                    lines = data.split(b"\n")[1:-1]
                    if not lines or any(line.count(b",") != header.count(b",") for line in lines):
                        raise ValueError(f"Incomplete or unexpected rows in {path.name} at {start}")
                    f.write(b"\n".join(lines)+b"\n")
                    windows.append(dict(start=start,stop_exclusive=stop,rows=len(lines),
                                        sha256=hashlib.sha256(data).hexdigest()))
            path.with_suffix(".tmp").replace(path)
            record = dict(source=item["url"],etag=item["etag"],original_bytes=item["size"],
                          filename=path.name,sha256=sha256(path),windows=windows,
                          rows=sum(w["rows"] for w in windows))
            records.append(record)
            print(f"{path.name}  {record['rows']:,} complete rows", flush=True)
    manifest = dict(source="CSE-CIC-IDS2018 / AWS public bucket",seed=SEED,
                    accessed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    method="One seeded random byte window per equal-size stratum. Drop boundary lines, keep header.",
                    strata_per_file=STRATA,window_bytes=WIDTH,files=records)
    (BASE/"cic2018_windows.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
