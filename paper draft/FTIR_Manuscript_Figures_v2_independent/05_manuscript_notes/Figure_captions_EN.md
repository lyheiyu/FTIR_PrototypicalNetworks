# Figure captions — independent-resolution V2

Saved V2 results only. No new fitting, training or method selection. Error bars are descriptive SD, not independent-specimen confidence intervals.

## Fig01_dataset_audit: Independent native deduplication and actual analysis counts

C4/C8 retain 2649/2390 spectra. All native-unique records enter independent subset-specific partitions. No 2047-group population or 61-group PS selection is used. Sequence identifiers are namespaced records, not verified specimen identities.

Suggested placement: Methods: datasets and duplicate handling.

## Fig02_polymer_spectra: Full-population preprocessed spectra

Medians and 10th–90th percentile bands use all native-unique records separately in each subset, not paired representatives. Descriptive display only; no fitted preprocessing or classifier.

Suggested placement: Methods: preprocessing; optionally supplementary.

## Fig03_frozen_incremental_workflow: Independent-subset frozen 4+1+1 workflow

Each subset has its own base train/validation/query and novel support/query pools. Base references come from the chosen reference subset training pool. No cross-resolution sample correspondence is assumed. Primary results average 5/10 shots.

Suggested placement: Methods: protocol.

## Fig04_conventional_baselines: Conventional baselines

Spectrum 1-NN/SVM and fixed PCA128/EP shrinkage references. All native-unique records use V2 independent partitions. SVM fits all retained permitted exemplars. Error bars: descriptive SD across nine dependent task–seed means; not confidence intervals.

Suggested placement: Results; primary 5/10-shot final session.

## Fig05_frozen_representations: Fixed-shrinkage representation comparison

The same numerical shrinkage rule does not equalize feature scales or relative regularization. PCA and covariance priors fit source base-training records only. Error bars: descriptive SD across nine dependent task–seed means; not confidence intervals.

Suggested placement: Results; primary 5/10-shot final session.

## Fig06_episodic_training_ablation: EP versus CE at fixed inference head

Within each V2 task–seed, compare matching source-specific draws and the fixed head. Descriptive SD over nine units. Training also changes sampling roles and validation objective; this is not a pure-loss causal contrast.

Suggested placement: Results: objective comparison.

## Fig07_EP_distance_head_ablation: Inference heads on the same EP encoder

Euclidean, full class covariance and shrinkage change only the inference head. Full/shrinkage use ridge .001; shrinkage tau5 and a frozen source prior. Novel recall and overall accuracy can move differently. Error bars: descriptive SD across nine dependent task–seed means; not confidence intervals.

Suggested placement: Results; primary 5/10-shot final session.

## Fig08_shot_sensitivity: All prespecified support sizes

Fixed 1/5/10/20-shot nested supports; same queries across shots within a subset/trial. Lines connect observed means and are not fitted curves. Primary reporting remains 5/10-shot.

Suggested placement: Results or supplementary.

## Fig09_incremental_retention: Base and novel accuracy across registration sessions

EP shrinkage, primary-shot averages. First-novel accuracy follows the same class from session 1 to 2. Class states and encoder remain unchanged; changes reflect decision competition. Session 0 has no novel-class accuracy.

Suggested placement: Results: retention.

## Fig10_reference_alignment: Additional target-base references

C→E and D→F keep representations, source priors, novel supports and target queries fixed within each V2 unit. E/F additionally use 20 labeled target-base references per class; source/target banks are independent samples, not specimen-matched replacements. Thin lines show units.

Suggested placement: Results: target-base reference condition.

## Fig11_CM_holdout_hdpe_ldpe: HDPE / LDPE held out: cross-resolution confusion

Prespecified 10-shot C/D panels compare EP full, EP shrinkage and PCA128 shrinkage. Row-normalized percentages pool three seeds. Complete A–F and all eleven methods are available in the confusion supplement.

Suggested placement: Results: polymer confusion; optionally supplementary.

## Fig12_CM_holdout_pp_ps: PP / PS held out: cross-resolution confusion

Prespecified 10-shot C/D panels compare EP full, EP shrinkage and PCA128 shrinkage. Row-normalized percentages pool three seeds. Complete A–F and all eleven methods are available in the confusion supplement.

Suggested placement: Results: polymer confusion; optionally supplementary.

## FigS01_M1_architecture: Unchanged M1 encoder

Same locked M1 architecture for both objectives and both subsets. No architecture or loss redesign in V2.

Suggested placement: Methods: representation learning.

## FigS02_six_settings: A–F data access conditions

E/F use additional labeled target-base references. Representation and prior fitting always remain source-base-training only. Different subsets have independent partitions, not paired row roles.

Suggested placement: Methods: transfer settings.

## FigS03_independent_partitions: Independent per-subset partition counts

Seed 0 counts; counts are the same for other seeds, identities differ. C4/C8 do not inherit shared roles. Base references are drawn from base_train, not an extra disjoint partition. Every retained record receives one role.

Suggested placement: Methods: data splits.

## FigS04_feature_geometry: Source-only feature geometry

Only source base-training features are summarized. A fixed .001 ridge is not the same relative regularization across representations. No rescaling or test-based parameter changes were made.

Suggested placement: Discussion: scale and regularization.

## FigS05_training_budgets: Actual per-source training budgets

Sixty full-data epochs and batch64 are retained. EP matches CE update counts within each source, not necessarily across resolutions with unequal training sizes. This replaces the old timing panel: concurrent V2 timings are not a controlled speed comparison and SVM refit time was not measured.

Suggested placement: Methods and computational context.

## FigS06_database_file_schema: V2 records and manifest schema

Sequence numbers are local to a subset; namespaced identifiers distinguish files. Numeric array indices are not source CSV row numbers and do not imply physical correspondence.

Suggested placement: Reproducibility appendix.

## CE_1nn_10shot: HDPE / LDPE held out: CE-M1 + 1-NN, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_euclidean_10shot: HDPE / LDPE held out: CE-M1 + Euclidean, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_full_10shot: HDPE / LDPE held out: CE-M1 + full Mahalanobis, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_shrinkage_10shot: HDPE / LDPE held out: CE-M1 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_euclidean_10shot: HDPE / LDPE held out: EP-M1 + Euclidean, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_full_10shot: HDPE / LDPE held out: EP-M1 + full Mahalanobis, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_shrinkage_10shot: HDPE / LDPE held out: EP-M1 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA128_shrinkage_10shot: HDPE / LDPE held out: PCA128 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA64_shrinkage_10shot: HDPE / LDPE held out: PCA64 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_1nn_10shot: HDPE / LDPE held out: Spectrum 1-NN, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_svm_10shot: HDPE / LDPE held out: Spectrum SVM, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_1nn_5shot: HDPE / LDPE held out: CE-M1 + 1-NN, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_euclidean_5shot: HDPE / LDPE held out: CE-M1 + Euclidean, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_full_5shot: HDPE / LDPE held out: CE-M1 + full Mahalanobis, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_shrinkage_5shot: HDPE / LDPE held out: CE-M1 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_euclidean_5shot: HDPE / LDPE held out: EP-M1 + Euclidean, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_full_5shot: HDPE / LDPE held out: EP-M1 + full Mahalanobis, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_shrinkage_5shot: HDPE / LDPE held out: EP-M1 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA128_shrinkage_5shot: HDPE / LDPE held out: PCA128 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA64_shrinkage_5shot: HDPE / LDPE held out: PCA64 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_1nn_5shot: HDPE / LDPE held out: Spectrum 1-NN, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_svm_5shot: HDPE / LDPE held out: Spectrum SVM, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_1nn_10shot: PET / PVC held out: CE-M1 + 1-NN, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_euclidean_10shot: PET / PVC held out: CE-M1 + Euclidean, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_full_10shot: PET / PVC held out: CE-M1 + full Mahalanobis, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_shrinkage_10shot: PET / PVC held out: CE-M1 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_euclidean_10shot: PET / PVC held out: EP-M1 + Euclidean, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_full_10shot: PET / PVC held out: EP-M1 + full Mahalanobis, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_shrinkage_10shot: PET / PVC held out: EP-M1 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA128_shrinkage_10shot: PET / PVC held out: PCA128 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA64_shrinkage_10shot: PET / PVC held out: PCA64 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_1nn_10shot: PET / PVC held out: Spectrum 1-NN, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_svm_10shot: PET / PVC held out: Spectrum SVM, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_1nn_5shot: PET / PVC held out: CE-M1 + 1-NN, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_euclidean_5shot: PET / PVC held out: CE-M1 + Euclidean, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_full_5shot: PET / PVC held out: CE-M1 + full Mahalanobis, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_shrinkage_5shot: PET / PVC held out: CE-M1 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_euclidean_5shot: PET / PVC held out: EP-M1 + Euclidean, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_full_5shot: PET / PVC held out: EP-M1 + full Mahalanobis, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_shrinkage_5shot: PET / PVC held out: EP-M1 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA128_shrinkage_5shot: PET / PVC held out: PCA128 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA64_shrinkage_5shot: PET / PVC held out: PCA64 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_1nn_5shot: PET / PVC held out: Spectrum 1-NN, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_svm_5shot: PET / PVC held out: Spectrum SVM, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_1nn_10shot: PP / PS held out: CE-M1 + 1-NN, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_euclidean_10shot: PP / PS held out: CE-M1 + Euclidean, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_full_10shot: PP / PS held out: CE-M1 + full Mahalanobis, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_shrinkage_10shot: PP / PS held out: CE-M1 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_euclidean_10shot: PP / PS held out: EP-M1 + Euclidean, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_full_10shot: PP / PS held out: EP-M1 + full Mahalanobis, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_shrinkage_10shot: PP / PS held out: EP-M1 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA128_shrinkage_10shot: PP / PS held out: PCA128 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA64_shrinkage_10shot: PP / PS held out: PCA64 + shrinkage, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_1nn_10shot: PP / PS held out: Spectrum 1-NN, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_svm_10shot: PP / PS held out: Spectrum SVM, 10-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_1nn_5shot: PP / PS held out: CE-M1 + 1-NN, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_euclidean_5shot: PP / PS held out: CE-M1 + Euclidean, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_full_5shot: PP / PS held out: CE-M1 + full Mahalanobis, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## CE_shrinkage_5shot: PP / PS held out: CE-M1 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_euclidean_5shot: PP / PS held out: EP-M1 + Euclidean, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_full_5shot: PP / PS held out: EP-M1 + full Mahalanobis, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## EP_shrinkage_5shot: PP / PS held out: EP-M1 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA128_shrinkage_5shot: PP / PS held out: PCA128 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## PCA64_shrinkage_5shot: PP / PS held out: PCA64 + shrinkage, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_1nn_5shot: PP / PS held out: Spectrum 1-NN, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.

## raw_svm_5shot: PP / PS held out: Spectrum SVM, 5-shot

Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.

Suggested placement: Complete task-specific confusion supplement.
