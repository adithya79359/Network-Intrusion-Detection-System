# Five-seed score and reproducibility audit

All 330 full score files (44,219,667 prediction records), 660 metric rows and 90 model fits passed independent checks. All 330 prior 2018-source metric rows and all 90 prior supplemental 2017 day-split metric rows were reproduced exactly, with 210 sorted full-score arrays matching their archived fingerprints (excluding timings).

## External results with 12 features

Values below are means across five seeds. Accuracy, recall, F1 and FPR are proportions. Full tables include sample SD and range; five seeds are not five independent datasets.

| source | model | operating_point | accuracy_mean | recall_mean | f1_mean | fpr_mean | ap_mean | roc_auc_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2017 | HGB | fixed | 0.8084 | 0.0143 | 0.0218 | 0.0365 | 0.3109 | 0.7020 |
| 2017 | HGB | source_fpr_1pct | 0.7997 | 0.0404 | 0.0613 | 0.0520 | 0.3109 | 0.7020 |
| 2017 | LR | fixed | 0.8006 | 0.0200 | 0.0315 | 0.0469 | 0.2612 | 0.6371 |
| 2017 | LR | source_fpr_1pct | 0.8279 | 0.0094 | 0.0175 | 0.0123 | 0.2612 | 0.6371 |
| 2017 | RF | fixed | 0.8022 | 0.0285 | 0.0410 | 0.0467 | 0.2928 | 0.6769 |
| 2017 | RF | source_fpr_1pct | 0.8127 | 0.0702 | 0.1033 | 0.0423 | 0.2928 | 0.6769 |
| 2018 | HGB | fixed | 0.8434 | 0.0536 | 0.0837 | 0.0186 | 0.2617 | 0.5680 |
| 2018 | HGB | source_fpr_1pct | 0.8347 | 0.0627 | 0.0906 | 0.0303 | 0.2617 | 0.5680 |
| 2018 | LR | fixed | 0.5305 | 0.5318 | 0.2300 | 0.4698 | 0.3144 | 0.5329 |
| 2018 | LR | source_fpr_1pct | 0.8690 | 0.2451 | 0.3007 | 0.0220 | 0.3144 | 0.5329 |
| 2018 | RF | fixed | 0.8392 | 0.0212 | 0.0373 | 0.0179 | 0.1629 | 0.5093 |
| 2018 | RF | source_fpr_1pct | 0.8399 | 0.0100 | 0.0176 | 0.0151 | 0.1629 | 0.5093 |

## Score interpretation

AP must be compared with the attack prevalence (about 16.34% for the 2018 clean target; 14.88% for the 2017 clean target). AUC 0.5 is random ranking. A small recall at threshold 0.5 alone cannot establish failed ranking. Target-oracle values use target labels and quantify retrospective score separability only. They are not deployable operating points.

| source | model | ap_mean | roc_auc_mean | oracle_max_f1_mean | oracle_recall_at_fpr_1pct_mean |
| --- | --- | --- | --- | --- | --- |
| 2017 | HGB | 0.3109 | 0.7020 | 0.5089 | 0.0144 |
| 2017 | LR | 0.2612 | 0.6371 | 0.4532 | 0.0103 |
| 2017 | RF | 0.2928 | 0.6769 | 0.4484 | 0.0379 |
| 2018 | HGB | 0.2617 | 0.5680 | 0.3799 | 0.0310 |
| 2018 | LR | 0.3144 | 0.5329 | 0.4312 | 0.0712 |
| 2018 | RF | 0.1629 | 0.5093 | 0.2994 | 0.0091 |

## Cost of six versus twelve features

Pipeline inference only: capture, flow extraction, CSV/parquet reading, scoring export and network transport are excluded. Single-flow medians/p95 derive from 100 calls; throughput from twenty batches of 512. Serialization covers the fitted pipeline and metadata.

| source | model | k | serialized_kib_mean | single_p50_ms_mean | single_p95_ms_mean | batch_flows_per_s_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 2017 | HGB | 6 | 164.4357 | 0.6904 | 1.0192 | 129726.3211 |
| 2017 | HGB | 12 | 199.3961 | 0.9431 | 1.6236 | 97733.8635 |
| 2017 | LR | 6 | 1.7539 | 0.4826 | 0.7064 | 1744548.7130 |
| 2017 | LR | 12 | 2.0713 | 0.2063 | 0.3713 | 1920928.6026 |
| 2017 | RF | 6 | 2036.7580 | 3.5977 | 5.1189 | 94879.1838 |
| 2017 | RF | 12 | 2113.3662 | 4.5961 | 6.2637 | 75985.0822 |
| 2018 | HGB | 6 | 187.0318 | 0.8647 | 1.2923 | 117802.4086 |
| 2018 | HGB | 12 | 199.3961 | 0.7183 | 0.9698 | 112250.7537 |
| 2018 | LR | 6 | 1.7510 | 0.1995 | 0.2973 | 2240939.9721 |
| 2018 | LR | 12 | 2.0713 | 0.2035 | 0.3263 | 2004058.5120 |
| 2018 | RF | 6 | 6616.1684 | 3.5467 | 5.3020 | 80194.4184 |
| 2018 | RF | 12 | 6873.1781 | 3.3984 | 4.6254 | 78175.6020 |

## Conflict sensitivity

The target-only contrast holds fitted models and thresholds fixed while restoring every conflicting target record passing the original cross-year vector screen. The source-refit contrast restores conflicting source training-file records, keeps source validation clean, and compares both models on the same target after screening newly introduced train overlap. Neither contrast is an unfiltered-population estimate: nonconflicting duplicates and cross-year overlap remain excluded.

| contrast | source | model | operating_point | recall_before_mean | recall_after_mean | ap_before_mean | ap_after_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| restore_source_training_conflicts | 2017 | HGB | fixed | 0.0137 | 0.0160 | 0.3379 | 0.3928 |
| restore_source_training_conflicts | 2017 | HGB | source_fpr_1pct | 0.0380 | 0.0494 | 0.3379 | 0.3928 |
| restore_source_training_conflicts | 2017 | LR | fixed | 0.0177 | 0.3224 | 0.2894 | 0.3086 |
| restore_source_training_conflicts | 2017 | LR | source_fpr_1pct | 0.0083 | 0.0059 | 0.2894 | 0.3086 |
| restore_source_training_conflicts | 2017 | RF | fixed | 0.0305 | 0.0496 | 0.3068 | 0.3389 |
| restore_source_training_conflicts | 2017 | RF | source_fpr_1pct | 0.0729 | 0.0523 | 0.3068 | 0.3389 |
| restore_source_training_conflicts | 2018 | HGB | fixed | 0.0443 | 0.0474 | 0.2975 | 0.2560 |
| restore_source_training_conflicts | 2018 | HGB | source_fpr_1pct | 0.0520 | 0.0871 | 0.2975 | 0.2560 |
| restore_source_training_conflicts | 2018 | LR | fixed | 0.5750 | 0.5834 | 0.3389 | 0.2978 |
| restore_source_training_conflicts | 2018 | LR | source_fpr_1pct | 0.2057 | 0.1460 | 0.3389 | 0.2978 |
| restore_source_training_conflicts | 2018 | RF | fixed | 0.0178 | 0.0567 | 0.1900 | 0.2880 |
| restore_source_training_conflicts | 2018 | RF | source_fpr_1pct | 0.0078 | 0.0383 | 0.1900 | 0.2880 |
| restore_target_conflicts | 2017 | HGB | fixed | 0.0143 | 0.0137 | 0.3109 | 0.3097 |
| restore_target_conflicts | 2017 | HGB | source_fpr_1pct | 0.0404 | 0.0375 | 0.3109 | 0.3097 |
| restore_target_conflicts | 2017 | LR | fixed | 0.0200 | 0.0173 | 0.2612 | 0.2643 |
| restore_target_conflicts | 2017 | LR | source_fpr_1pct | 0.0094 | 0.0081 | 0.2612 | 0.2643 |
| restore_target_conflicts | 2017 | RF | fixed | 0.0285 | 0.0315 | 0.2928 | 0.2840 |
| restore_target_conflicts | 2017 | RF | source_fpr_1pct | 0.0702 | 0.0731 | 0.2928 | 0.2840 |
| restore_target_conflicts | 2018 | HGB | fixed | 0.0536 | 0.0439 | 0.2617 | 0.2977 |
| restore_target_conflicts | 2018 | HGB | source_fpr_1pct | 0.0627 | 0.0522 | 0.2617 | 0.2977 |
| restore_target_conflicts | 2018 | LR | fixed | 0.5318 | 0.5858 | 0.3144 | 0.3351 |
| restore_target_conflicts | 2018 | LR | source_fpr_1pct | 0.2451 | 0.2051 | 0.3144 | 0.3351 |
| restore_target_conflicts | 2018 | RF | fixed | 0.0212 | 0.0183 | 0.1629 | 0.1966 |
| restore_target_conflicts | 2018 | RF | source_fpr_1pct | 0.0100 | 0.0125 | 0.1629 | 0.1966 |

## Split verification

Capture dates and filenames are disjoint across train, validation and internal test in every source-year/seed allocation, including conflict-refitted training. Source validation threshold selection therefore uses a held-out capture-date partition in both directions. The date groups are shuffled, not chronological future holdouts. See date_overlap_audit.csv and split_manifest.csv for exact dates and counts.

The preceding file-group protocol shared capture days across 2017 source partitions, but its 2018 partitions were already date-disjoint. Both six- and twelve-feature 2017 primary results now use date groups. The table compares the superseded file protocol with the corrected primary date protocol; matched seed numbers do not hold training composition fixed. Unchanged 2018 allocations provide a predictive reproducibility check.

| source | model | k | operating_point | recall_file_mean | recall_day_mean | ap_file_mean | ap_day_mean | roc_auc_file_mean | roc_auc_day_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2017 | HGB | 6 | fixed | 0.0109 | 0.0162 | 0.3453 | 0.3043 | 0.7088 | 0.7019 |
| 2017 | HGB | 6 | source_fpr_1pct | 0.0402 | 0.0337 | 0.3453 | 0.3043 | 0.7088 | 0.7019 |
| 2017 | HGB | 12 | fixed | 0.0110 | 0.0143 | 0.3269 | 0.3109 | 0.6940 | 0.7020 |
| 2017 | HGB | 12 | source_fpr_1pct | 0.0541 | 0.0404 | 0.3269 | 0.3109 | 0.6940 | 0.7020 |
| 2017 | LR | 6 | fixed | 0.3336 | 0.2135 | 0.3001 | 0.1821 | 0.5829 | 0.4897 |
| 2017 | LR | 6 | source_fpr_1pct | 0.0044 | 0.0163 | 0.3001 | 0.1821 | 0.5829 | 0.4897 |
| 2017 | LR | 12 | fixed | 0.2250 | 0.0200 | 0.2925 | 0.2612 | 0.6545 | 0.6371 |
| 2017 | LR | 12 | source_fpr_1pct | 0.0065 | 0.0094 | 0.2925 | 0.2612 | 0.6545 | 0.6371 |
| 2017 | RF | 6 | fixed | 0.0254 | 0.0381 | 0.3338 | 0.3125 | 0.7133 | 0.7012 |
| 2017 | RF | 6 | source_fpr_1pct | 0.0662 | 0.0445 | 0.3338 | 0.3125 | 0.7133 | 0.7012 |
| 2017 | RF | 12 | fixed | 0.0111 | 0.0285 | 0.3034 | 0.2928 | 0.7112 | 0.6769 |
| 2017 | RF | 12 | source_fpr_1pct | 0.0615 | 0.0702 | 0.3034 | 0.2928 | 0.7112 | 0.6769 |
| 2018 | HGB | 6 | fixed | 0.0255 | 0.0255 | 0.2193 | 0.2193 | 0.5511 | 0.5511 |
| 2018 | HGB | 6 | source_fpr_1pct | 0.0380 | 0.0380 | 0.2193 | 0.2193 | 0.5511 | 0.5511 |
| 2018 | HGB | 12 | fixed | 0.0536 | 0.0536 | 0.2617 | 0.2617 | 0.5680 | 0.5680 |
| 2018 | HGB | 12 | source_fpr_1pct | 0.0627 | 0.0627 | 0.2617 | 0.2617 | 0.5680 | 0.5680 |
| 2018 | LR | 6 | fixed | 0.5188 | 0.5188 | 0.3378 | 0.3378 | 0.5136 | 0.5136 |
| 2018 | LR | 6 | source_fpr_1pct | 0.1499 | 0.1499 | 0.3378 | 0.3378 | 0.5136 | 0.5136 |
| 2018 | LR | 12 | fixed | 0.5318 | 0.5318 | 0.3144 | 0.3144 | 0.5329 | 0.5329 |
| 2018 | LR | 12 | source_fpr_1pct | 0.2451 | 0.2451 | 0.3144 | 0.3144 | 0.5329 | 0.5329 |
| 2018 | RF | 6 | fixed | 0.1490 | 0.1490 | 0.2428 | 0.2428 | 0.6055 | 0.6055 |
| 2018 | RF | 6 | source_fpr_1pct | 0.0468 | 0.0468 | 0.2428 | 0.2428 | 0.6055 | 0.6055 |
| 2018 | RF | 12 | fixed | 0.0212 | 0.0212 | 0.1629 | 0.1629 | 0.5093 | 0.5093 |
| 2018 | RF | 12 | source_fpr_1pct | 0.0100 | 0.0100 | 0.1629 | 0.1629 | 0.5093 | 0.5093 |

## Evidence files

analysis.json records all audit assertions; score_sha256.json hashes every NPZ. Each NPZ carries sample_id, y and p; sample_id is the zero-based row in samples/<year>.parquet. rows_<year>.parquet records cleaning status, original capture and date. main_summary.csv contains all feature budgets and both operating points; sensitivity_paired.csv and cost_paired_changes.csv preserve seed-level paired changes.

![Precision-recall curves](pr_curves_12.png)

![ROC curves](roc_curves_12.png)
