"""Reconstruct the omitted 2017 sample and verify its archived checksum.

This verifies identity with the sampled mirror release; it does not authenticate
the mirror against CIC's official release. Review dataset terms before use.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import experiment as ex
from download_data import download, extract_2017

BASE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--csv-root', type=Path, help='Folder containing the eight original CSVs, including MachineLearningCVE/')
    source.add_argument('--archive', type=Path, help='Existing original MachineLearningCSV ZIP')
    source.add_argument('--download-mirror', action='store_true', help='Fetch the pinned unofficial mirror ZIP (235 MB)')
    parser.add_argument('--output', type=Path, default=BASE/'samples/2017.parquet')
    args = parser.parse_args()
    provenance = json.loads((BASE/'inputs/cic2017_source.json').read_text(encoding='utf-8'))
    reference = json.loads((BASE/'reference/metadata.json').read_text(encoding='utf-8'))
    expected = json.loads((BASE/'results/run.json').read_text(encoding='utf-8'))['sample_sha256']['2017.parquet']
    output = args.output.resolve()
    if output.exists():
        if sha(output) != expected:
            raise ValueError('Output exists with a different hash; choose a new --output.')
        print('PASS: existing 2017 sample matches the recorded SHA-256')
        return
    with tempfile.TemporaryDirectory(prefix='cic2017-reconstruct-') as temp:
        work = Path(temp)
        if args.csv_root:
            csv_root = args.csv_root.resolve()
        else:
            archive = args.archive.resolve() if args.archive else work/'MachineLearningCSV.zip'
            if args.download_mirror:
                print('Downloading the pinned UNOFFICIAL mirror; this is not official-source authentication.', flush=True)
                download(provenance['source_url'], archive, provenance['archive_size_bytes'])
            if sha(archive) != provenance['archive_sha256']:
                raise ValueError('Archive differs from the recorded release; an exact replication requires the recorded bytes.')
            csv_root = work/'2017'
            extract_2017(archive, csv_root)
        raw, audit = ex.load(csv_root, 30000, 101)
        for item in audit:
            item['file'] = item['file'].replace('/', '\\')
        if audit != reference['files']['2017']:
            raise ValueError('CSV hashes, row counts, labels or sampled counts differ from the recorded inputs.')
        raw['group'] = raw.group.str.replace('/', '\\', regex=False)
        raw = raw[ex.FEATURES + ['label', 'group']].reset_index(drop=True)
        candidate = work/'2017.parquet'
        raw.to_parquet(candidate, index=False, compression='zstd')
        if sha(candidate) != expected:
            raise ValueError('Parquet bytes differ; install exact requirements-research.txt versions and Python 3.13.5.')
        output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive create: never overwrite a sample changed by another process.
        with output.open('xb') as target, candidate.open('rb') as stream:
            while block := stream.read(1024*1024):
                target.write(block)
    print(f'PASS: reconstructed {len(raw):,} rows with the exact archived SHA-256: {expected}')


if __name__ == '__main__':
    main()
