# Sugarcane-PK Phenotyping — Python & MATLAB

Implementation for **Expert-guided RGB phenotyping for machine-vision identification of five Pakistani sugarcane varieties**.

Centre for AI and Big Data (CAID), Namal University, Mianwali, Pakistan.

Dataset: [Sugarcane-PK v1.0](https://doi.org/10.5281/zenodo.18619387). Five varieties, 7,361 RGB images, acquired February–August 2025 from 20 farms with support from 20 experts. The video is excluded.

## Implementation

| Stage | Paper-aligned implementation |
|---|---|
| Acquisition | Expert-verified bud, internode, leaf, cross-section, stalk and field views |
| Image processing | Lab luminance enhancement, gamma 0.9, bilateral smoothing and unsharp mask |
| Handcrafted descriptors | HOG 1,764; uniform-pattern LBP 59; SFTA-style 24; fusion 1,847 |
| Deep descriptors | Frozen ImageNet ResNet-50, 224×224 inputs, 2,048 global-average-pooled features |
| PCA | Training-only scaling and PCA; 32 components for fusion and ResNet-50; individual descriptors use a documented 95%-variance reconstruction default |
| Classifiers | Linear SVM, cosine KNN (k=5), LDA; all 15 configurations |
| Evaluation | Single 70:30 holdout, no cross-validation; accuracy, macro-P/R/F1, confusion matrices, predictions, conditional bootstrap intervals |

**Historical reconstruction:** retains all input images, generates separate seeded partitions for each representation, sharing its partition among its three classifiers. With the original archive, the split is 5,153/2,208. Original split IDs and seeds were not recovered. Historical results are maintained in the reference folder with the two corrected matrix-derived rows; they are not generated results.

**Validation (default):** rehashes source files, excludes all cross-label exact-hash groups, keeps one lexically first representative per other hash and generates one shared stratified split for all 15 configurations. The metadata audit predicts 6,500 retained and 4,550/1,950 development/test records if actual bytes match the V1 manifest. Counts are generated, not hard-coded. This controls exact-content duplication only, not near-duplicates, plant/farm dependence or label correctness.

Both implementations are dimension-matched reconstructions, not recovered original source. Unknown original settings and seeds are documented as reconstruction choices. No corrected accuracy is supplied.

## Algorithm flow

```mermaid
flowchart TD
 A["Zenodo V1: image manifest and bytes"] --> B{"Experiment profile"}
 B -->|Historical| C["All records; separate 70:30 splits"]
 B -->|Validation| D["Hash curation; one shared 70:30 split"]
 C --> E["Per-image RGB preprocessing"]
 D --> E
 E --> F["CPU: HOG / LBP / SFTA / fusion"]
 E --> G["GPU: frozen ResNet-50"]
 F --> H["Train-only scaler and PCA"]
 G --> H
 H --> I["SVM / KNN / LDA"]
 I --> J["Held-out predictions, metrics and audit"]
```

## HPC working

Designed for CAID's PakSupercomputer CPU–GPU environment and SLURM scheduling. CPU resources process images, handcrafted descriptors, PCA and classical classifiers; a CUDA GPU accelerates fixed ResNet-50 extraction. Partition manifests, cached features, metadata, predictions, per-view metrics, model artifacts and confusion matrices are saved for reproducibility.

- Python: python -m sugarcane run --data-root DATA --out-dir outputs/validation --protocol validation
- MATLAB: addpath('matlab'); run_paper("DATA","outputs/matlab","validation")
- SLURM job examples support Python and MATLAB.
- Use a common split manifest to compare Python and MATLAB on identical test IDs.

See [implementation details](IMPLEMENTATION.md) and [validation status](TESTING.md). The previous Python implementation was reported operational at CAID; this updated release has not yet been executed on the full corpus or CAID HPC.
