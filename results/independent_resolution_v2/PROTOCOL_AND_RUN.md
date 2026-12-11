# Independent-resolution FTIR experiments V2

This is a separate rerun of the final C4/C8 comparisons. Historical V1 code,
checkpoints, partitions and results are preserved. V2 makes no cross-file identity
join and performs no joint-component representative selection.

## Protocol

- Recompute native exact numeric deduplication from each 3000-row source CSV using
  canonical decimal values with no rounding; require C4=2649 and C8=2390. Check the
  independently recomputed rows against the existing dataset adapter. Every retained
  row is included and receives a namespaced identifier such as `C4:2506`.
- Preserve the complete historical 1868-coordinate physical grid and native
  `max(y)-y -> airPLS -> maxabs -> bounded cubic` preprocessing. A new local cache is
  used. No new signal conversion, grid truncation, interpolation or normalization.
- Split each subset independently, per class and seed: base query
  `max(15, floor(.20*n))`, base validation `max(5, floor(.15*n))`, remaining base
  records train; novel classes have separate floor-half support and remaining query
  pools. Five role sets are mutually disjoint within each subset.
- Keep three tasks, seeds 0/1/2, 4+1+1 arrival order, 15 queries/class, 200 repeats,
  and nested 1/5/10/20-shot supports. Fix 20 base references/class from each reference
  subset's base-training pool. Reference and query records cannot overlap within a
  subset. Every method uses the same saved source-specific draws.
- Preserve V1 numerical random-seed formulas with a C8 offset of 100000 for split
  and evaluation streams. Same numeric row offsets across files have no identity
  meaning. No attempt to make C4/C8 episode indices correspond is made.

## Training budget and model selection

Use the unchanged M1 encoder (47400 parameters), Adam .001, batch64 and 60 full-data
epochs. Unequal independent training sets imply unequal C4/C8 optimizer-update
counts. Within each source, EP uses exactly the same update count as CE:
`60 * ceil(source_training_records / 64)`. Keeping both equal cross-source updates
and 60 complete epochs would require a new sampling/budget rule; V2 does not add one.

CE selects the checkpoint with minimum source-base validation cross entropy.
EP uses the original 4-way 5-support/10-query Euclidean ProtoNet objective and
minimum validation CE over 20 fixed source-only 4-way 5-support/4-query episodes.
There is no early stopping, test-selected configuration or additional model search.

PCA64/PCA128 use randomized SVD, the trial seed and no whitening. Fit each PCA,
encoder and covariance prior only on its own source's base-training records.
Target feature extraction happens after fitting; it does not update source state.

## A–F settings

| Setting | Encoder/PCA source | Base reference subset | Novel support subset | Query subset |
| --- | --- | --- | --- | --- |
| A | C4 | C4 | C4 | C4 |
| B | C8 | C8 | C8 | C8 |
| C | C4 | C4 | C8 | C8 |
| D | C8 | C8 | C4 | C4 |
| E | C4 | C8 | C8 | C8 |
| F | C8 | C4 | C4 | C4 |

Methods: raw-spectrum 1-NN and linear SVM(C=1); PCA64/PCA128 + shrinkage;
CE-M1 + 1-NN/Euclidean/full/shrinkage; EP-M1 + Euclidean/full/shrinkage.
Full covariance uses divisor n and ridge .001; shrinkage uses the same ridge,
tau5 and the frozen source base-training within-class prior. No determinant term.

## Commands

Run from the repository root with the existing TensorFlow environment:

```powershell
$ftirPython = 'C:\Users\31734\anaconda3\envs\fewshotlearning\python.exe'
& $ftirPython -B -m unittest discover -s tests -p test_independent_resolution_v2.py -v
& $ftirPython -B -u run_independent_resolution_v2.py --smoke --output results/independent_resolution_v2_smoke
& $ftirPython -B -u run_independent_resolution_v2.py --validated-smoke results/independent_resolution_v2_smoke --output results/independent_resolution_v2
& $ftirPython -B analyze_independent_resolution_v2.py --output results/independent_resolution_v2
& $ftirPython -B audit_independent_resolution_v2.py --output results/independent_resolution_v2
& $ftirPython -B describe_independent_resolution_v2.py --output results/independent_resolution_v2
```

Smoke uses both complete native-unique subsets, one task/seed, two epochs and two
evaluation episodes. All A–F settings, methods, shots and sessions are exercised.
It checks execution and invariants, not performance. Full training requires matching
code hashes from a completed smoke run. A completed model/feature/evaluation stage
can be reused with the same configuration; interrupted model training restarts that
model. Code/configuration changes require a different versioned output directory and
another validated smoke run. Do not edit sources during a run.

The executed full run also uses `run_independent_resolution_v2_worker.py` for
reserved future trials in disjoint task/seed directories: PP/PS seeds 1/2 and
PET/PVC seeds 0/1/2. These processes call the same validated fitting and evaluation
functions with four TensorFlow intra-op threads and one numerical-library thread.
The main runner handles the HDPE/LDPE trials and PP/PS seed 0, and later reuses
completed stages from the other directories. `runtime_dispatch.json` records this
execution schedule. Do not start another writer for an active worker trial.
Concurrent-run wall-clock costs are descriptive, not a controlled single-process
timing comparison against historical experiments.
The optional per-trial `costs.csv` separates local class registration from cached
query prediction. It excludes preprocessing/feature encoding and does not time the
SVM bank refit, so it is not an end-to-end update-cost benchmark. Classifier refits
are nevertheless performed before prediction as required by the baseline.

## Artifacts and interpretation

- `data_audit.json`, `included_counts.csv`, `data/`: exact counts, native and full
  common grids, original-to-retained mappings, namespaced record manifests and hashes.
- `experiment_manifest.json`, `environment.json`, `source/`: complete settings,
  dependency versions, code snapshots and protected historical artifact hashes.
- Each task/seed/subset: split/episode JSON, a parallel episode manifest with
  namespaced IDs, row-level roles, and CE/EP training/checkpoint provenance.
- Each task/seed: complete metrics, confusion arrays/index, per-class metrics,
  registration checks and independent dense quadratic-form prediction checks.
- `summary_zh_en.md`, `primary_summary.csv`, `primary_method_comparisons.csv`,
  `summary_by_shot_session.csv`, `primary_task_seed_metrics.csv`: A–F summaries.
- `new_vs_old_protocol_comparison.csv`: descriptive old/new protocol contrasts;
  these change populations and fitting sets and are not paired-query causal effects.
- `figures/`, `pooled_confusions.npz`: final-session 5/10-shot confusion figures
  and pooled counts; counts represent query appearances, not independent specimens.
- `independent_audit.json`: independently reconstructed source-specific splits and
  episodes, PCA means/projections, covariance priors, checkpoint selection and
  update budgets; confusion totals and raw-baseline invariance are also checked.
- `RESULTS_CONCLUSIONS_zh.md`, `feature_geometry.csv`,
  `preprocessing_invariance_audit.json`: Chinese result tables, source-training
  feature-scale diagnostics, and exact equality against the historical preprocessing
  cache. The descriptive report does not alter any method or selected model.

Primary reporting averages repeats and 5/10 shots within each task–seed, then gives
equal weight to the nine units. Include base and novel accuracy and directional
decision errors alongside overall Accuracy/Macro-F1.

C4/C8 remain subsets of one data resource. Independent splits neither establish
physical specimen independence nor exclude unknown shared specimens or augmentation
lineages across resolutions. Describe the results as exploratory transfer within
this resource. E/F additionally consume labeled target-base references. No result
is evidence of independent-instrument or independent-specimen generalization.
