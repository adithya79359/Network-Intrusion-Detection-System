# Reproducible CIC cross-year intrusion-detection audit

Five-seed binary classification experiments using Random Forest,
HistGradientBoosting and Logistic Regression, with 6/12 features in both
CICIDS2017/CSE-CIC-IDS2018 transfer directions. This is sampled offline research,
not a validated live detector. Scores are real experimental outputs; dashboard
demonstration values are unrelated.

The package contains 90 main/sensitivity model fits and 330 complete score files,
plus 15 date-disjoint fits and 45 score files. `results/analysis_report.md`
contains measured results and graphs; `results/analysis.json` records independent
metric, row-membership and split checks. Five seeds are repeated splits of the
same sampled inputs, not independent populations. Standard deviations are
descriptive rather than confidence intervals.

## Reproduce

Use Python 3.13.5 and the pinned research dependencies. `results/environment.txt`
records the larger environment that was actually used. From this directory:

```powershell
python -m pip install -r requirements-research.txt
python verify_archive.py
python reconstruct_2017.py --download-mirror
python rerun.py --out replication_results
```

The reconstruction command explicitly downloads the pinned unofficial 2017 mirror
(235 MB ZIP; approximately 1 GB extracted temporarily). Alternatively, supply a
local ZIP with `--archive PATH` or the original extracted directory containing
`MachineLearningCVE/` with `--csv-root PATH`. Every input audit must match, and
the output Parquet checksum must equal the recorded sample checksum. This is
byte identity with the used release, not proof of official CIC provenance.

For a complete fresh analysis, preserve this deposited `results/` directory,
then run `python rerun.py`, `python day_sensitivity.py`, and `python analyse.py`.
These latter two commands intentionally read/write the recorded default result
directories. Timings depend on hardware and load; package/platform changes can
alter fitted models and Parquet serialization.

The exact 300,000-row pre-filter 2018 sample is included. The exact 240,000-row
2017 sample is omitted from this public package because its official page does
not explicitly grant blanket redistribution; the reconstruction program and
hashes preserve a route to reproducing it. There is no claim that both exact
sample-value files are directly deposited here.

## Evidence map

| Path | Meaning |
|---|---|
| `results/run.json` | Seeds, exact parameters, hardware, effective threads, timestamps, input/sample/code hashes |
| `results/fits.csv` | Feature selections, fit costs, serialized sizes and conflict sensitivity counts |
| `results/metrics.csv` | Both thresholds, AP, ROC-AUC, confusion counts and inference costs |
| `results/scores/*.npz` | Complete `sample_id`, true binary `y`, and unrounded attack probability `p`; open with `allow_pickle=False` |
| `results/rows_*.parquet` | Zero-based sample IDs, labels, feature hashes, source files/dates and cleaning status |
| `results/split_manifest.csv` | Source train, validation, internal and external partition files and counts |
| `day_results/` | Supplementary 2017 source splits grouped by capture date, all scores and paired summaries |
| `inputs/` | Source URLs, pinned mirror revision, per-file hashes and official 2018 byte-window provenance |
| `reference/` | Earlier three-seed inputs/splits/metrics used to verify the rerun; no earlier-hardware claim |
| `SHA256SUMS.json` | SHA-256 of every package file except this self-referential manifest |

## Design and limits

Seeds 42-46 vary source partitioning and estimator randomness. The main splits
keep entire capture files apart; several 2017 files share dates. The additional
2017 date-group experiment resolves this distinction explicitly; the ten 2018
files already correspond to separate dates. Neither protocol is a claim of
chronological future-only testing.

Main cleaning discards all vectors with conflicting binary labels and collapses
other identical 12-feature vectors. Conflicts may reflect a lossy feature space,
not incorrect ground truth. Exact cross-year feature overlap is excluded. The
target-restoration sensitivity retains conflicts passing the original overlap
screen. A paired source refit adds conflicting training-file records, keeps
clean validation fixed and screens new training overlap from both target
evaluations. These are controlled sensitivity analyses, not wholly unfiltered
population estimates.

All feature selection and preprocessing fit source training data only. Decision
thresholds are 0.5 or source-validation maximum recall subject to FPR <=1%.
The target-oracle diagnostics use test labels retrospectively and must never be
reported as deployable threshold selection. AP should be interpreted relative
to target prevalence; neither high accuracy nor an AUC above 0.5 establishes
operational suitability.

Inference cost uses already available feature vectors, 100 warmed single calls
and 20 batches of 512 with one thread. It excludes packet capture, flow
completion, feature extraction and downstream response. Serialized size is
pickle protocol-5 bytes for the pipeline plus metadata, not RAM consumption.
Models themselves are not serialized to disk; code, parameters, all scores and
serialized-size/hash records are included.

2018 input acquisition sampled 48 seeded 320-KiB byte windows per file, then
selected up to 30,000 valid rows per file. This is clustered sampling, not a
uniform draw from the full benchmark, and may omit short attack bursts. See
`inputs/cic2018_windows.json` and `sample_cic2018.py`; the latter runs from the
package directory and uses `data/` for its reconstructed windows.

## Dataset attribution and terms

CICIDS2017: [official description](https://www.unb.ca/cic/datasets/ids-2017.html).
The used archive came from the bencorn mirror at revision
`811c007f08d693a8a8b4226c197c138391806ce6`. Its archive and extracted files match
the pinned mirror hashes; no independent official checksum was obtained.

CSE-CIC-IDS2018: Communications Security Establishment and Canadian Institute
for Cybersecurity, [AWS Open Data registry](https://registry.opendata.aws/cse-cic-ids2018/),
accessed 12 December 2026. Data were obtained directly from the official public
S3 bucket. [UNB terms](https://www.unb.ca/cic/datasets/ids-2018.html) permit
redistribution with dataset credit and the AWS link.

Dataset research citation: Sharafaldin, I., Lashkari, A.H., and Ghorbani, A.A.
(2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
Characterization. ICISSP, 108-116. https://doi.org/10.5220/0006639801080116.

Third-party datasets retain their applicable terms. This package does not assign
new rights to those data. No additional software license is asserted here; see
the repository owner's licensing decisions before redistributing code.

## Publication record

This directory is prepared for the existing public repository:
https://github.com/adithya79359/Network-Intrusion-Detection-System/tree/research-cic-2026/research/cic-cross-year-2026-12
Its presence in a remotely accessible commit, rather than a local build, is the
publication record. No Zenodo DOI is claimed. `PACKAGE.json` records build
scope. No original manuscript, journal template, author contact information or
credential material is included in this research directory.
