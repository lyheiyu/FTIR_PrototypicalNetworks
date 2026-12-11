# Independent-resolution protocol V2 / C4、C8 分别划分新协议

**Full run: three tasks × three seeds; 200 episodes; no test-based method changes.**

C4/C8 are one data resource. These are exploratory within-resource transfer evaluations; separate partitions do not establish physical specimen independence or rule out unknown cross-resolution physical overlap.

No cross-file row/IDE joins; no joint-group representative selection. Every native-unique spectrum is assigned a role in its own subset. Original row-local preprocessing and the complete locked 1868-point physical grid are unchanged.

## Included native-unique spectra / 实际纳入数量

| subset | label | included |
| --- | --- | --- |
| c4 | HDPE | 497 |
| c4 | LDPE | 499 |
| c4 | PET | 497 |
| c4 | PP | 497 |
| c4 | PS | 259 |
| c4 | PVC | 400 |
| c8 | HDPE | 497 |
| c8 | LDPE | 299 |
| c8 | PET | 496 |
| c8 | PP | 499 |
| c8 | PS | 299 |
| c8 | PVC | 300 |

## A–F primary final-session Accuracy (%) / 5、10-shot 主指标

Mean repeats and 5/10 shots within each task–seed first, then average the nine units equally. These units and repeated queries are not independent physical specimens.

| method | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| raw_1nn | 93.931 | 95.940 | 83.650 | 79.842 | 95.940 | 93.931 |
| raw_svm | 93.719 | 96.499 | 88.838 | 78.546 | 96.499 | 93.719 |
| PCA64_shrinkage | 96.935 | 98.294 | 89.893 | 85.206 | 97.424 | 96.513 |
| PCA128_shrinkage | 97.248 | 98.077 | 90.606 | 86.391 | 97.457 | 96.794 |
| CE_1nn | 93.073 | 95.423 | 81.404 | 77.269 | 94.306 | 90.883 |
| CE_euclidean | 77.748 | 80.540 | 78.238 | 66.359 | 77.997 | 73.256 |
| CE_full | 90.820 | 92.913 | 82.098 | 79.866 | 92.409 | 90.364 |
| CE_shrinkage | 95.842 | 96.947 | 78.380 | 73.535 | 96.107 | 94.020 |
| EP_euclidean | 87.652 | 88.036 | 75.774 | 66.374 | 83.013 | 73.949 |
| EP_full | 92.185 | 92.321 | 82.282 | 79.360 | 91.940 | 90.343 |
| EP_shrinkage | 95.978 | 97.406 | 81.101 | 77.066 | 95.833 | 95.589 |

A: C4/C4/C4/C4; B: C8/C8/C8/C8; C: C4/C4/C8/C8; D: C8/C8/C4/C4; E: C4/C8/C8/C8; F: C8/C4/C4/C4. Order: encoder, base reference, novel support, query.

E/F use additional labeled target-base references, drawn only from that target subset base-training pool. All query pools remain disjoint from same-subset training, validation and support. Source encoder/PCA/prior fitting never receives target or novel-class fitting data.

## Fixed budget / 训练预算

60 full-data epochs, batch64, Adam .001. EP matches the CE optimizer-update count within each source. C4/C8 sample sizes differ, so cross-source update counts differ. CE selects minimum source-base validation CE; EP selects minimum CE on 20 fixed source-only validation episodes. No test-selected parameters.

## Old versus new / 新旧协议区分

Historical V1 used 2047 jointly connected record groups and one representative per resolution. V2 uses 2649 C4 and 2390 C8 spectra with separate roles and independent draws. new_vs_old_protocol_comparison.csv contains descriptive changes, not a paired-query causal effect: populations, partitions, training sample counts and fitted representations changed. Old results remain untouched.

## Files

- primary_summary.csv: A–F primary Accuracy, Macro-F1, base/novel Accuracy and decision errors.
- primary_method_comparisons.csv: fixed-head CE/EP and fixed-encoder head contrasts.
- summary_by_shot_session.csv: all shots and sessions.
- task_seed_metrics.csv: per-unit means; metric_files.csv locates every detailed metric file.
- partition_counts.csv, data/*_records.csv, data/*_native_dedup_mapping.csv: actual records and roles.
- Per-trial subset folders: saved numeric and namespaced-ID episode lists, CE/EP training histories and frozen feature audits.
- pooled_confusions.npz / pooled_confusion_index.json and figures/: counts and final-session row-normalized figures. Counts are query appearances.
- data_audit.json, experiment_manifest.json, environment.json and source/: configuration, hashes and code snapshots.
