# Five-seed score and reproducibility audit

All 330 full score files (44,968,791 prediction records), 660 metric rows and 90 model fits passed independent checks. The 144 original evaluations for seeds 42-44 were reproduced (excluding timings).

## External results with 12 features

Values below are means across five seeds. Accuracy, recall, F1 and FPR are proportions. Full tables include sample SD and range; five seeds are not five independent datasets.

| source | model | operating_point | accuracy_mean | recall_mean | f1_mean | fpr_mean | ap_mean | roc_auc_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2017 | HGB | fixed | 0.8128 | 0.0110 | 0.0161 | 0.0306 | 0.3269 | 0.6940 |
| 2017 | HGB | source_fpr_1pct | 0.7943 | 0.0541 | 0.0695 | 0.0611 | 0.3269 | 0.6940 |
| 2017 | LR | fixed | 0.8011 | 0.2250 | 0.2094 | 0.0863 | 0.2925 | 0.6545 |
| 2017 | LR | source_fpr_1pct | 0.8297 | 0.0065 | 0.0119 | 0.0095 | 0.2925 | 0.6545 |
| 2017 | RF | fixed | 0.8145 | 0.0111 | 0.0160 | 0.0286 | 0.3034 | 0.7112 |
| 2017 | RF | source_fpr_1pct | 0.8099 | 0.0615 | 0.0797 | 0.0439 | 0.3034 | 0.7112 |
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
| 2017 | HGB | 0.3269 | 0.6940 | 0.4693 | 0.0412 |
| 2017 | LR | 0.2925 | 0.6545 | 0.4745 | 0.0120 |
| 2017 | RF | 0.3034 | 0.7112 | 0.4788 | 0.0458 |
| 2018 | HGB | 0.2617 | 0.5680 | 0.3799 | 0.0310 |
| 2018 | LR | 0.3144 | 0.5329 | 0.4312 | 0.0712 |
| 2018 | RF | 0.1629 | 0.5093 | 0.2994 | 0.0091 |

## Cost of six versus twelve features

Pipeline inference only: capture, flow extraction, CSV/parquet reading, scoring export and network transport are excluded. Single-flow medians/p95 derive from 100 calls; throughput from twenty batches of 512. Serialization covers the fitted pipeline and metadata.

| source | model | k | serialized_kib_mean | single_p50_ms_mean | single_p95_ms_mean | batch_flows_per_s_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 2017 | HGB | 6 | 171.2844 | 0.7060 | 0.9841 | 132031.4299 |
| 2017 | HGB | 12 | 187.0668 | 0.7100 | 0.9638 | 125854.9247 |
| 2017 | LR | 6 | 1.7531 | 0.2052 | 0.3136 | 2120920.5803 |
| 2017 | LR | 12 | 2.0713 | 0.2111 | 0.3733 | 2004375.0695 |
| 2017 | RF | 6 | 1519.4133 | 3.3882 | 4.3563 | 105269.2976 |
| 2017 | RF | 12 | 1547.3455 | 3.3106 | 3.9820 | 104346.2357 |
| 2018 | HGB | 6 | 187.0318 | 0.7839 | 1.2547 | 112316.3614 |
| 2018 | HGB | 12 | 199.3961 | 1.7224 | 2.0717 | 96433.6518 |
| 2018 | LR | 6 | 1.7510 | 0.2011 | 0.2959 | 2189312.6854 |
| 2018 | LR | 12 | 2.0713 | 0.2133 | 0.3429 | 1842154.8172 |
| 2018 | RF | 6 | 6616.1684 | 3.2450 | 3.9603 | 87512.6758 |
| 2018 | RF | 12 | 6873.1781 | 6.6997 | 7.9846 | 72189.8580 |

## Conflict sensitivity

The target-only contrast holds fitted models and thresholds fixed while restoring every conflicting target record passing the original cross-year vector screen. The source-refit contrast restores conflicting source training-file records, keeps source validation clean, and compares both models on the same target after screening newly introduced train overlap. Neither contrast is an unfiltered-population estimate: nonconflicting duplicates and cross-year overlap remain excluded.

| contrast | source | model | operating_point | recall_before_mean | recall_after_mean | ap_before_mean | ap_after_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| restore_source_training_conflicts | 2017 | HGB | fixed | 0.0110 | 0.0103 | 0.3484 | 0.3495 |
| restore_source_training_conflicts | 2017 | HGB | source_fpr_1pct | 0.0614 | 0.0629 | 0.3484 | 0.3495 |
| restore_source_training_conflicts | 2017 | LR | fixed | 0.2386 | 0.3254 | 0.3202 | 0.3391 |
| restore_source_training_conflicts | 2017 | LR | source_fpr_1pct | 0.0058 | 0.0045 | 0.3202 | 0.3391 |
| restore_source_training_conflicts | 2017 | RF | fixed | 0.0112 | 0.0148 | 0.3207 | 0.3183 |
| restore_source_training_conflicts | 2017 | RF | source_fpr_1pct | 0.0722 | 0.0871 | 0.3207 | 0.3183 |
| restore_source_training_conflicts | 2018 | HGB | fixed | 0.0443 | 0.0474 | 0.2975 | 0.2560 |
| restore_source_training_conflicts | 2018 | HGB | source_fpr_1pct | 0.0520 | 0.0871 | 0.2975 | 0.2560 |
| restore_source_training_conflicts | 2018 | LR | fixed | 0.5750 | 0.5834 | 0.3389 | 0.2978 |
| restore_source_training_conflicts | 2018 | LR | source_fpr_1pct | 0.2057 | 0.1460 | 0.3389 | 0.2978 |
| restore_source_training_conflicts | 2018 | RF | fixed | 0.0178 | 0.0567 | 0.1900 | 0.2880 |
| restore_source_training_conflicts | 2018 | RF | source_fpr_1pct | 0.0078 | 0.0383 | 0.1900 | 0.2880 |
| restore_target_conflicts | 2017 | HGB | fixed | 0.0110 | 0.0109 | 0.3269 | 0.3286 |
| restore_target_conflicts | 2017 | HGB | source_fpr_1pct | 0.0541 | 0.0614 | 0.3269 | 0.3286 |
| restore_target_conflicts | 2017 | LR | fixed | 0.2250 | 0.2425 | 0.2925 | 0.2800 |
| restore_target_conflicts | 2017 | LR | source_fpr_1pct | 0.0065 | 0.0056 | 0.2925 | 0.2800 |
| restore_target_conflicts | 2017 | RF | fixed | 0.0111 | 0.0119 | 0.3034 | 0.2983 |
| restore_target_conflicts | 2017 | RF | source_fpr_1pct | 0.0615 | 0.0723 | 0.3034 | 0.2983 |
| restore_target_conflicts | 2018 | HGB | fixed | 0.0536 | 0.0439 | 0.2617 | 0.2977 |
| restore_target_conflicts | 2018 | HGB | source_fpr_1pct | 0.0627 | 0.0522 | 0.2617 | 0.2977 |
| restore_target_conflicts | 2018 | LR | fixed | 0.5318 | 0.5858 | 0.3144 | 0.3351 |
| restore_target_conflicts | 2018 | LR | source_fpr_1pct | 0.2451 | 0.2051 | 0.3144 | 0.3351 |
| restore_target_conflicts | 2018 | RF | fixed | 0.0212 | 0.0183 | 0.1629 | 0.1966 |
| restore_target_conflicts | 2018 | RF | source_fpr_1pct | 0.0100 | 0.0125 | 0.1629 | 0.1966 |

## Split verification

Capture filenames are disjoint across train/validation/internal test. 5 of ten source-seed allocations contain a date shared across partitions; therefore these results must not be called day-disjoint. See date_overlap_audit.csv and split_manifest.csv for exact dates and counts.

The supplemental 2017-to-2018 experiment uses truly disjoint date groups, adding 15 fits and 45 complete score files. All supplementary scores, membership and metrics passed the same independent checks. Five seeds produce 5 distinct date allocations. These grouping comparisons change training composition; paired seed numbers do not imply identical train data.

| source | model | operating_point | recall_file_mean | recall_day_mean | ap_file_mean | ap_day_mean | roc_auc_file_mean | roc_auc_day_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2017 | HGB | fixed | 0.0110 | 0.0143 | 0.3269 | 0.3109 | 0.6940 | 0.7020 |
| 2017 | HGB | source_fpr_1pct | 0.0541 | 0.0404 | 0.3269 | 0.3109 | 0.6940 | 0.7020 |
| 2017 | LR | fixed | 0.2250 | 0.0200 | 0.2925 | 0.2612 | 0.6545 | 0.6371 |
| 2017 | LR | source_fpr_1pct | 0.0065 | 0.0094 | 0.2925 | 0.2612 | 0.6545 | 0.6371 |
| 2017 | RF | fixed | 0.0111 | 0.0285 | 0.3034 | 0.2928 | 0.7112 | 0.6769 |
| 2017 | RF | source_fpr_1pct | 0.0615 | 0.0702 | 0.3034 | 0.2928 | 0.7112 | 0.6769 |

## Evidence files

analysis.json records all audit assertions; score_sha256.json hashes every NPZ. Each NPZ carries sample_id, y and p; sample_id is the zero-based row in samples/<year>.parquet. rows_<year>.parquet records cleaning status, original capture and date. main_summary.csv contains all feature budgets and both operating points; sensitivity_paired.csv and cost_paired_changes.csv preserve seed-level paired changes.

![Precision-recall curves](pr_curves_12.png)

![ROC curves](roc_curves_12.png)
