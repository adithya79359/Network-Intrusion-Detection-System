# CIC cross-year intrusion detection: corrected date-disjoint protocol

This version replaces the earlier **2017 file-group protocol** as the primary
experiment. Source training, validation and internal test partitions now have
disjoint capture dates in **both directions**, for **six and twelve features**.
The 2018 allocation is deliberately preserved because it was already
date-disjoint. The target-year sample is unchanged. These are real sampled,
offline benchmark results, not dashboard demonstration values or a validated
live intrusion detector.

Five seeds (42–46), three classifiers (Random Forest, HistGradientBoosting and
Logistic Regression), two feature budgets and two directions produce 60 main
fits. Thirty additional twelve-feature fits test the effect of retaining
training conflicts. There are **90 fits, 330 complete score files and 660
metric rows** (two thresholds per score file). Repeated seeds reuse the same
sampled inputs; they are not independent deployments or populations.

The earlier file-group results remain available in the adjacent
[`cic-cross-year-2026-12`](../cic-cross-year-2026-12) directory. They are a
sensitivity comparison, not the primary validation-threshold results in this
version. The old 2017 source validation shared dates with other source
partitions; old 2018 source validation did not. Full score analysis, cost,
conflict sensitivity and five seeds had already been added in that version.

## Reproduction

Use Python 3.13.5 and the pinned dependencies. From this package directory:

```powershell
python -m pip install -r requirements-research.txt
python verify_archive.py
python rerun.py --out replication_results
```

Both exact pre-filter samples are included: 240,000 rows for 2017 and 300,000
for 2018. They contain twelve numerical flow measurements, the binary label
and capture filename; they contain no IP addresses or packet payloads.
No additional dataset download is needed to repeat these sampled experiments.
The original datasets and their applicable terms remain credited below.

For an optional acquisition check, `python reconstruct_2017.py --download-mirror`
verifies an existing 2017 sample or reconstructs a missing one from the pinned
235 MB unofficial archive. Reconstruction needs approximately 1 GB of temporary
extracted space. Alternatively use `--archive PATH` or `--csv-root PATH`.
This establishes byte identity with the sampled mirror, not authentication
against CIC's official archive.

Preserve deposited outputs before running the default `python rerun.py`, which
writes `results/`. Analysis uses that directory; run `python analyse.py` after
the default rerun. Read its `--help` for supported output/reference options.
The environment actually used is recorded in `results/environment.txt`.
Different hardware, load, libraries and platforms can change costs and fitted
models. The archived implementation, parameters and hashes specify this run.

## Evidence

| Location | Contents |
|---|---|
| `results/analysis.json` | Independent score, metric, membership and date-disjointness audit |
| `results/analysis_report.md` | Measured results and interpretation |
| `results/run.json` | Configuration, seeds, code/input hashes, timestamps, CPU, RAM and thread limits |
| `execution.log` | Unedited training console log, including any preprocessing warnings |
| `results/split_manifest.csv` | Original capture files, dates, partitions, counts and attack counts |
| `results/rows_*.parquet` | Sample row IDs, labels, feature hashes, capture files/dates and cleaning status |
| `results/scores/*.npz` | Full zero-based `sample_id`, binary true label `y` and unrounded attack probability `p`; use `allow_pickle=False` |
| `results/metrics.csv` | Accuracy, precision, recall, F1, FPR, AP, ROC-AUC and confusion counts for both thresholds |
| `results/fits.csv` | Selected features, fit time, serialized size/hash and conflict counts |
| `results/` graphs | PR/ROC curves and comparisons from full score arrays |
| `baseline/` | Archived comparison evidence from the earlier protocol |
| `inputs/` | Dataset source hashes and official 2018 sampling byte offsets/ETags |
| `reference/` | Earlier three-seed provenance, not a claim about its unknown hardware |
| `SHA256SUMS.json` | Hashes of every deposited file except the manifest itself |

## Protocol and interpretation

The five 2017 capture dates are grouped together before source splitting;
multiple files from the same day always stay together. The ten 2018 files each
represent a different date. Date grouping removes the reported same-day source
overlap. It does not establish independence of hosts, attack families or
capture environments, and it is not chronological future-only evaluation.

Median imputation, scaling and six-feature mutual-information selection use
source training data only. Decision thresholds are either 0.5 or the threshold
maximizing source-validation recall subject to FPR ≤1%. No target labels select
these operational thresholds. Target-oracle best-F1 diagnostics, if reported,
use target labels retrospectively and are not deployable validation results.

Cleaning removes every twelve-feature vector with conflicting binary labels
and collapses other identical vectors. Conflicts can arise from a lossy
representation; they are not proved annotation errors. Exact twelve-feature
cross-year overlap is excluded. Target-restoration sensitivity adds conflicts
passing the same overlap screen. A paired refit adds source conflicts from
training dates, freezes clean validation and evaluates both fits on a matched
target excluding newly introduced overlap. This is a controlled sensitivity,
not a wholly unfiltered population estimate.

Inference cost covers the fitted pipeline on already extracted features:
100 warmed single calls and 20 batches of 512 under a one-thread limit. It
excludes packet capture, flow completion, feature extraction, network I/O and
response. Pickle-protocol-5 serialized size includes pipeline metadata; it is
not peak RAM. Models are not deposited as executable pickles; code, all scores,
parameters and serialized size/hash records are supplied.

2018 acquisition used 48 seeded 320-KiB byte windows per file, followed by
selection of up to 30,000 rows per file. It is clustered sampling, not uniform
sampling from the whole benchmark. A source date holdout does not remove
this sampling limitation. Accuracy must be assessed alongside attack recall,
FPR, AP relative to prevalence and ROC-AUC; good accuracy alone is insufficient.

## Sources and terms

CICIDS2017: [official description](https://www.unb.ca/cic/datasets/ids-2017.html).
The used bencorn mirror is pinned to revision
`811c007f08d693a8a8b4226c197c138391806ce6`. No official-source archive or checksum
was obtained; `official_2017_status.md` records the 13 December 2026 recheck.
The official page's License section describes the files as publicly available
for researchers and requests citation of the dataset paper. The included
numerical research sample is credited to its creators; this package does not
assert a broader license or official authentication of the mirror.

CSE-CIC-IDS2018: Communications Security Establishment and Canadian Institute
for Cybersecurity, [AWS registry](https://registry.opendata.aws/cse-cic-ids2018/),
retrieved from the official public S3 bucket on 12 December 2026.
[UNB terms](https://www.unb.ca/cic/datasets/ids-2018.html) permit redistribution
with dataset credit and the AWS link.

Dataset citation: Sharafaldin, I., Lashkari, A.H., and Ghorbani, A.A. (2018).
Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
Characterization. ICISSP, 108–116.
https://doi.org/10.5220/0006639801080116

Third-party data retain their applicable terms. No new dataset or software
licensing rights are asserted by this package. No manuscript, author contact
information or journal template is included in this public research folder.

## Public record

Repository branch:
https://github.com/adithya79359/Network-Intrusion-Detection-System/tree/research-cic-2026/research/cic-cross-year-date-disjoint-2026-12

The remotely accessible Git commit establishes publication; local staging
alone does not. No Zenodo DOI is claimed.
