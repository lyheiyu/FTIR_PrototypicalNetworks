# Feature Extraction Networks with Covariance-Aware Prototypes for Few-Shot Class-Incremental Identification of FTIR Polymer Spectra

English manuscript revision based on the audited independent-resolution V2 experiments. Prepared 4 December 2026. Author names, affiliations and acknowledgments should be transferred from the author-approved manuscript. This text supersedes the experimental narrative and numerical claims of the October drafts; it does not modify their Word files.

## Abstract

Adding a polymer category to an FTIR classifier can require labelled data and model retraining. We investigate a framework that combines a trainable spectral feature extraction network with prototype-based class registration, allowing new categories to be added after the encoder is frozen. A compact multiscale convolutional encoder produces 128-dimensional embeddings and is trained using either supervised cross-entropy (CE) or episodic Prototypical Network learning (EP). Euclidean, ridge-regularised full Mahalanobis and shrinkage Mahalanobis prototype heads are evaluated using a four-base-class plus two sequential novel-class protocol. The C4 and C8 subsets of FTIR-Plastics are deduplicated and partitioned independently, retaining 2,649 and 2,390 spectra, respectively. Final six-class accuracy, averaged over 5- and 10-shot supports and nine task–seed units, reaches 95.98% and 97.41% for EP with shrinkage in the two within-resolution settings. Cross-resolution accuracy falls to 81.10% and 77.07% with source-resolution base references, and increases to 95.83% and 95.59% when labelled target-resolution base references are supplied without updating the encoder. Episodic training improves on CE under Euclidean inference within each resolution, but its advantage depends on the inference head and transfer condition. PCA with the same shrinkage rule remains a strong baseline and exceeds the neural shrinkage representations in mean overall accuracy. The results support the feasibility of combining learned spectral embeddings with statistical new-class registration, while identifying reference compatibility and representation–metric interaction as constraints on reuse. The transfer evaluation is exploratory within one data resource and does not establish independent-specimen or independent-instrument generalisation.

Keywords: FTIR spectroscopy; polymer identification; few-shot learning; class-incremental learning; feature extraction network; Prototypical Networks; covariance shrinkage.

## 1. Introduction

FTIR spectroscopy provides a basis for identifying polymer materials through their spectral characteristics. Automated classification is useful when many spectra must be assigned to known polymer categories. However, an accurate classifier for a fixed label set does not automatically provide an effective procedure for adding a category from a small number of labelled spectra. A second practical difficulty arises when reference spectra and query spectra have different sampling resolutions. These issues motivate studying both new-class registration and the conditions under which a trained representation can be reused.

Our central approach combines a spectral feature extraction network with prototype-based classification. The network maps a preprocessed spectrum to an embedding. Labelled examples define each class through a mean embedding and, for covariance-aware heads, an estimate of within-class variation. Once representation learning is complete, the encoder is frozen. A newly arriving class is registered by estimating its statistics from a small support set, without gradient updates to the encoder or previously stored class statistics.

This design separates three questions: whether episodic training produces useful features for incremental identification; whether a covariance-aware decision rule improves on Euclidean prototypes; and whether a frozen representation remains usable when reference and query resolutions differ. Supervised training provides a neural representation control. PCA provides a linear representation baseline under the same shrinkage head. Including PCA allows the contribution of the learned network to be assessed rather than assumed.

The study contributes an evaluated neural-feature-plus-prototype framework, matched comparisons of training procedures and prototype heads, and a bidirectional reference-resolution analysis under an independently partitioned C4/C8 protocol. These contributions concern feasibility and conditional behaviour. They do not presume that episodic neural features outperform simpler representations or that interpolation removes domain differences.

## 2. Materials and methods

### 2.1. Data and independent partitions

The experiments use the nominal 4 and 8 cm⁻¹ resolution subsets of FTIR-Plastics, denoted C4 and C8, covering HDPE, LDPE, PET, PVC, PP and PS. Each source contains 3,000 original rows. Exact native numeric deduplication is performed separately in each source, without rounding, retaining 2,649 C4 and 2,390 C8 records. Every retained record is included in the independent-resolution V2 protocol. No cross-file row-number or identifier join, joint record grouping or joint representative selection is used.

Three tasks hold out the pairs HDPE/LDPE, PP/PS and PET/PVC as novel categories. The other four categories are base classes. Each task is evaluated with seeds 0, 1 and 2. Within each subset, base-class records are split per class into a query pool of max(15, floor(0.20n)) records, a validation pool of max(5, floor(0.15n)) records and the remaining training records. Novel-class records are divided into a floor-half support pool and a remaining query pool. The five role sets are mutually disjoint within each subset. Record identifiers are namespaced by source and do not establish physical specimen identity across sources.

### 2.2. Fixed spectral preprocessing

The preserved preprocessing sequence applies max(y) − y, airPLS baseline correction, maximum-absolute normalisation and bounded cubic interpolation onto the existing common 1,868-coordinate physical wavenumber grid. The V2 processed arrays are elementwise identical to the corresponding historical preprocessing cache. No new signal conversion, grid truncation or preprocessing optimisation is introduced.

Interpolation provides a common input axis; it does not establish physical equivalence between resolutions. In particular, airPLS is applied on native sampling points before interpolation, so identical numerical parameters need not represent identical physical smoothing scales. The fixed signal transformation should not be interpreted as a verified conversion between absorbance and transmittance.

### 2.3. Feature extraction network and training

The M1 encoder maps each 1,868-point spectrum to a 128-dimensional embedding. Three parallel one-dimensional convolutional branches use 16 filters and kernel lengths 9, 25 and 49. Their outputs are concatenated, followed by two blocks comprising factor-two max pooling and a 32-filter, length-five convolution. A length-one convolution compresses the channels to eight. Average pooling within 32 ordered contiguous spectral bins, flattening and a 128-unit dense layer preserve coarse spectral position in the final embedding. Convolutional and embedding activations are ReLU. The encoder has 47,400 parameters.

CE trains the encoder with a base-class classification objective. EP trains the same architecture using four-way episodes with five support and ten query examples per class and a Euclidean prototype objective. In each episode, a class prototype is the mean support embedding; query probabilities are obtained from the softmax of negative squared Euclidean distances. The query cross-entropy trains the encoder through these episode-specific prototypes. This is the stage at which the feature extraction network and prototypical learning are combined.

Both procedures use Adam with learning rate 0.001, a budget corresponding to batch size 64 and 60 complete source-training epochs. Within each source and task, EP and CE have the same optimiser-update count, 60 × ceil(Ntrain/64). C4 and C8 may have different update counts because their independently determined training sets differ. CE selects the checkpoint with minimum source-base validation cross-entropy. EP selects the checkpoint with minimum validation cross-entropy over 20 fixed source-only four-way episodes with five support and four query records per class. No test-based checkpoint selection or additional model search is performed.

### 2.4. Frozen prototype classification

After training, the encoder fθ is frozen. For a registered class c with permitted reference or support embeddings zᵢ = fθ(xᵢ), define

μc = (1/nc) Σᵢ zᵢ,

Sc = (1/nc) Σᵢ (zᵢ − μc)(zᵢ − μc)ᵀ.

Euclidean classification selects the class with minimum squared distance to μc. The full Mahalanobis head uses the class covariance Sc + εI. The shrinkage head uses

Σc = αc Sc + (1 − αc) Sbase + εI,

αc = (nc − 1)/(nc − 1 + τ), with τ = 5 and ε = 0.001.

Sbase is the frozen within-class covariance prior fitted only from the encoder source's base-training records. The covariance-aware distance is

dc(z) = (z − μc)ᵀ Σc⁻¹ (z − μc).

Prediction minimises dc without a log-determinant term. All heads use the same selected encoder when comparing inference rules. EP is trained with Euclidean prototypes; full and shrinkage covariance heads are subsequent inference choices, rather than losses jointly optimised during episodic training. Registering a novel category computes only that category's statistics. The encoder and earlier class statistics remain unchanged, although their predictions can change when a new class competes for the same query.

### 2.5. Incremental evaluation and transfer settings

The protocol starts with four base classes, followed by two novel classes registered one at a time (4+1+1). Each base class has 20 fixed labelled references drawn from the selected reference subset's base-training pool. Novel supports use nested 1-, 5-, 10- and 20-shot sets. Evaluation uses 15 queries per class and 200 repeats per task–seed. Within each subset and trial, methods share the saved draws. Query and reference records are disjoint within a subset. No cross-resolution correspondence between episode indices is assumed.

| Setting | Encoder/PCA source | Base references | Novel support | Query |
| --- | --- | --- | --- | --- |
| A | C4 | C4 | C4 | C4 |
| B | C8 | C8 | C8 | C8 |
| C | C4 | C4 | C8 | C8 |
| D | C8 | C8 | C4 | C4 |
| E | C4 | C8 | C8 | C8 |
| F | C8 | C4 | C4 | C4 |

E/F supply additional labelled target-base references while keeping the source encoder and source covariance prior fixed. They therefore have a different target-label budget from C/D. Their reference banks are independently sampled records, not specimen-matched replacements.

### 2.6. Baselines and reporting

Baselines comprise preprocessed-spectrum 1-NN and linear SVM with C = 1; PCA64 and PCA128 with shrinkage; CE features with 1-NN, Euclidean, full and shrinkage heads; and EP features with Euclidean, full and shrinkage heads. PCA uses randomised SVD without whitening and is fitted only on its source base-training records. All learned representations and covariance priors are fitted before target feature extraction. The SVM is refitted on the permitted exemplar bank as classes arrive.

Primary reporting uses the final six-class session. The 200 repeats and 5-/10-shot settings are first averaged within each task–seed, followed by equal weighting of the nine task–seed units. Overall accuracy, Macro-F1, base accuracy, novel accuracy and directional base/novel errors are reported. Repeated query appearances and the nine related task–seed units are not independent physical specimens. Differences are descriptive; no independent-specimen significance claim is made.

## 3. Results

### 3.1. Overall comparison

Table 1 reports the primary accuracy and Macro-F1 results. All values are percentages. Neural prototype classification is effective within each resolution, but linear and raw-spectrum controls remain competitive.

| Method | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| Spectrum 1-NN | 93.93 / 93.78 | 95.94 / 95.86 | 83.65 / 83.33 | 79.84 / 79.34 | 95.94 / 95.86 | 93.93 / 93.78 |
| Spectrum SVM | 93.72 / 93.54 | 96.50 / 96.43 | 88.84 / 88.55 | 78.55 / 76.72 | 96.50 / 96.43 | 93.72 / 93.54 |
| PCA64 + shrinkage | 96.93 / 96.87 | 98.29 / 98.27 | 89.89 / 89.58 | 85.21 / 84.69 | 97.42 / 97.39 | 96.51 / 96.42 |
| PCA128 + shrinkage | 97.25 / 97.19 | 98.08 / 98.04 | 90.61 / 90.38 | 86.39 / 86.04 | 97.46 / 97.42 | 96.79 / 96.71 |
| CE + 1-NN | 93.07 / 92.83 | 95.42 / 95.29 | 81.40 / 80.94 | 77.27 / 76.55 | 94.31 / 94.18 | 90.88 / 90.59 |
| CE + Euclidean | 77.75 / 76.54 | 80.54 / 79.16 | 78.24 / 76.94 | 66.36 / 63.57 | 78.00 / 76.32 | 73.26 / 71.35 |
| CE + full | 90.82 / 90.15 | 92.91 / 92.56 | 82.10 / 81.97 | 79.87 / 79.20 | 92.41 / 92.07 | 90.36 / 89.64 |
| CE + shrinkage | 95.84 / 95.82 | 96.95 / 96.93 | 78.38 / 77.68 | 73.54 / 70.66 | 96.11 / 96.08 | 94.02 / 93.91 |
| EP + Euclidean | 87.65 / 85.83 | 88.04 / 87.03 | 75.77 / 74.36 | 66.37 / 65.34 | 83.01 / 81.90 | 73.95 / 72.02 |
| EP + full | 92.18 / 91.59 | 92.32 / 91.97 | 82.28 / 82.07 | 79.36 / 78.84 | 91.94 / 91.62 | 90.34 / 89.62 |
| EP + shrinkage | 95.98 / 95.91 | 97.41 / 97.36 | 81.10 / 80.64 | 77.07 / 75.51 | 95.83 / 95.78 | 95.59 / 95.46 |

### 3.2. Episodic versus supervised feature learning

With Euclidean inference, EP improves mean overall accuracy over CE by 9.903 and 7.496 percentage points in A and B; the difference is positive in all nine task–seed units in both settings. Thus, episodic learning improves the performance of this particular Euclidean neural-prototype configuration within each resolution. This advantage is not uniform across transfer conditions: the corresponding differences are −2.464 points in C and 0.015 points in D.

With shrinkage inference, EP−CE differences are 0.136, 0.458, 2.722, 3.531, −0.273 and 1.569 points for A–F. With full covariance, differences also vary in sign. The training procedures change episode sampling and checkpoint-selection objectives as well as the training loss. These comparisons assess complete procedures and cannot isolate a pure causal effect of the episodic loss. Overall accuracy alone also does not establish superior recognition of novel categories.

### 3.3. Covariance-aware heads on frozen EP features

Both full and shrinkage Mahalanobis heads improve mean overall accuracy over Euclidean prototypes in every setting. Shrinkage exceeds full covariance by 3.793 and 5.085 points in A/B and by 3.893 and 5.246 points in E/F; each comparison is positive in all nine task–seed units. In C/D, shrinkage instead reduces accuracy relative to full covariance by 1.181 and 2.294 points. The benefit of the source-derived covariance prior therefore depends on the reference/query condition.

### 3.4. Base and novel recognition

Table 2 separates base and novel accuracy for EP with shrinkage. Directional errors are the fractions of base queries assigned to a novel class and novel queries assigned to a base class. These do not include errors between classes within the same group.

| Setting | Base accuracy | Novel accuracy | Base → novel error | Novel → base error |
| --- | --- | --- | --- | --- |
| A | 98.46 | 91.02 | 1.39 | 2.92 |
| B | 99.27 | 93.69 | 0.54 | 2.50 |
| C | 74.58 | 94.14 | 12.39 | 1.73 |
| D | 69.40 | 92.39 | 19.71 | 1.66 |
| E | 97.79 | 91.91 | 0.83 | 4.19 |
| F | 98.63 | 89.51 | 0.67 | 5.37 |

In C/D, high novel accuracy coexists with much lower base accuracy. A support/query-compatible novel class can be recognised well while older categories represented at a different resolution lose queries to newly registered classes. Since stored parameters are fixed, this pattern reflects changes in decision competition rather than evidence of forgetting through encoder updates.

### 3.5. Additional target-base references

For EP with shrinkage, replacing source-base reference banks with labelled target-base banks increases overall accuracy from 81.10% in C to 95.83% in E, and from 77.07% in D to 95.59% in F. Differences computed from unrounded means are 14.732 and 18.523 percentage points. Neither the encoder nor the source covariance prior is updated.

These gains show the importance of compatible reference banks under the tested transfer conditions. They do not imply improvement for every class: novel accuracy decreases from 94.14% to 91.91% and from 92.39% to 89.51%, respectively, while base accuracy recovers. E/F use additional target labels, so the results do not demonstrate label-free adaptation.

### 3.6. PCA representation controls

Under shrinkage, PCA128 exceeds both neural representations in mean overall accuracy in A–F. PCA64 is slightly stronger than PCA128 in B, whereas PCA128 has higher means in the other five settings. Thus, increasing PCA dimensionality is not uniformly beneficial, and the strength of the linear control is not explained simply by comparing a 64-dimensional representation with a 128-dimensional neural embedding.

The same numerical shrinkage formula does not impose equal relative regularisation across feature spaces. Differences in feature scale and geometry remain relevant. The results establish a strong baseline and an unresolved representation-learning challenge, rather than demonstrating that neural features must always be inferior.

## 4. Discussion

### 4.1. Implications for the network-plus-prototype approach

The experiments demonstrate an operational combination of learned spectral features and prototype registration. The encoder is trained once on base classes and subsequently supports adding categories from a small labelled support set. The high A/B accuracy of EP with shrinkage supports the feasibility of this design under within-resolution conditions. This property does not establish superior accuracy or exclusive update efficiency: frozen PCA prototypes and nearest-neighbour memories can also accept new classes without retraining a feature network.

The evidence supports studying the interaction between representation learning and prototype classification. Within-resolution Euclidean results favour EP over CE, while covariance-aware inference changes the size and direction of that advantage. A network trained for Euclidean episodic distances is not automatically optimal for a subsequent class-specific covariance rule. Future work could test better alignment between training and inference, but such improvements have not been evaluated in the present study.

### 4.2. Reference compatibility and covariance regularisation

With five support examples, empirical covariance has rank at most four, far below the 128-dimensional embedding dimension. Regularisation is therefore necessary for inversion. A base-training prior can stabilise estimation, consistent with the gains over full covariance in A/B and E/F. In mixed-reference C/D conditions, the same source prior is associated with poorer overall accuracy than the full head. This pattern is consistent with reference and feature-distribution mismatch, but the experiment does not isolate a unique mechanism.

Supplying target-base references produces a large overall recovery with fixed network parameters. This suggests that reference-library maintenance deserves explicit attention alongside network design. However, different reference banks, additional target labels and changed class competition are part of the intervention; it should not be described as a cost-free or specimen-paired correction.

### 4.3. Scope and limitations

C4 and C8 are subsets of one resource. Independent record partitions do not verify independent physical specimens and cannot exclude unknown specimen overlap or augmentation lineages across resolutions. Cross-resolution results therefore describe exploratory transfer within this resource, rather than external instrument, laboratory or specimen validation. Common-grid interpolation also does not remove all effects of native sampling and preprocessing.

The nine task–seed units reuse related data, and repeated episodes reuse query records. They support descriptive comparisons without establishing independent-population uncertainty. Equal dimensionality and identical numerical ridge values do not equalise representation geometry or effective regularisation. Source training sizes also lead to unequal C4/C8 update counts despite retaining 60 epochs and matching CE/EP updates within each source.

The six-class experiments do not establish performance on environmental mixtures, unknown polymers, heavily weathered particles or independent field samples. The V2 evaluation does not provide an augmentation ablation, so no gain is attributed to EMSA. Interpolation is a fixed harmonisation step, not an experimentally established superior denoiser or replacement for smoothing.

Computational records cover local class registration and cached-feature query prediction. They exclude preprocessing/encoding and SVM refitting time; concurrent execution also prevents treating wall-clock values as a controlled historical speed comparison. No end-to-end speedup or labelling-cost reduction is claimed.

## 5. Conclusion

This study combines a spectral feature extraction network with prototype-based classification for few-shot class-incremental FTIR polymer identification. Episodic training learns an embedding from base classes, after which new categories are registered through class statistics without encoder retraining. In the independent-resolution V2 evaluation, EP with shrinkage achieves 95.98% and 97.41% within-resolution accuracy at the final six-class session. Covariance-aware heads improve on Euclidean prototypes in all six settings, while the additional benefit of shrinkage depends on reference/query compatibility.

Cross-resolution evaluation exposes a separation between successful novel-class recognition and weaker recognition of earlier classes. Additional labelled target-base references restore overall accuracy to 95.83% and 95.59% with the source encoder held fixed. Nevertheless, episodic training does not consistently outperform CE across inference heads, and PCA with shrinkage remains a stronger mean overall-accuracy baseline. The supported contribution is a feasible neural-feature-plus-prototype framework and an empirical account of its conditions for reuse. Demonstrating a consistent advantage for learned features and validating transfer on independently acquired specimens remain open tasks.

## Figure placement and provenance

Use the audited V2 figure package, `FTIR_Manuscript_Figures_v2_independent`, with its existing English captions: Fig01 and Fig03 for data and workflow; Fig05–07 for representations, training and heads; Fig09–10 for retention and reference alignment; and Fig11/12 for selected confusions. Figure numbers are working identifiers. Do not mix V1 figures or counts with this revision.

Numerical sources: `../results/independent_resolution_v2/primary_summary.csv`, `primary_method_comparisons.csv` and `RESULTS_CONCLUSIONS_zh.md`. Protocol source: `../INDEPENDENT_RESOLUTION_V2_RUN.md`. The saved `independent_audit.json` reports passed status, 36 checked training models, source-only fitting, aggregation checks and unverified physical-specimen independence. No new training or statistical significance testing was performed for this revision.

## References carried forward from the existing manuscript

The entries below are retained from the existing project manuscript and have not undergone a new literature or bibliographic verification. Final citation placement and journal formatting remain editorial work.

Snell, J., Swersky, K., and Zemel, R. (2017). Prototypical networks for few-shot learning. Advances in Neural Information Processing Systems, 30.

Villegas-Camacho, O., Alejo-Eleuterio, R., Francisco-Valencia, I., Granda-Gutiérrez, E., Martínez-Gallegos, S., and Illescas, J. (2024). FTIR-Plastics: A Fourier Transform Infrared Spectroscopy dataset for the six most prevalent industrial plastic polymers. Data in Brief, 55, 110612.

De Maesschalck, R., Jouan-Rimbaud, D., and Massart, D. L. (2000). The Mahalanobis distance. Chemometrics and Intelligent Laboratory Systems, 50, 1–18.

Renner, G., Nellessen, A., Schwiers, A., Wenzel, M., Schmidt, T. C., and Schram, J. (2019). Data preprocessing and evaluation used in the microplastics identification process: A critical review and practical guide. TrAC Trends in Analytical Chemistry, 111, 229–238.

Zhang, Z. M., Chen, S., and Liang, Y. Z. (2010). Baseline correction using adaptive iteratively reweighted penalized least squares. Analyst, 135, 1138–1146.
