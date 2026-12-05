# Implementation record

## Runtime
Python 3.10–3.13: install project dependencies with pip install -e '.[deep]'; optional UMAP with .[viz]. PyTorch/torchvision versions must support cluster CUDA; obtain ImageNet weights once for offline use. MATLAB R2023b or newer recommended, with Computer Vision, Image Processing, Statistics and Machine Learning, Deep Learning, and Deep Learning Toolbox Model for ResNet-50 Network. Parallel Computing Toolbox is required for GPU inference. No dataset or network weights redistributed.

## Dataset manifest and reproducibility
Use the extracted root containing image paths and metadata/samples.csv (or an explicit manifest with relative_path,variety). All five labels are required. Provide an independently reviewed curated manifest using --manifest (MATLAB Manifest) if quality, near-duplicate, or biological-group decisions are available. Neither implementation automatically resolves cross-label conflicts by majority vote. Recorded SHA-256 is checked when present. Validation removes identical bytes; historical retains them and records overlap. The deposited 70:15:15 split is not the original experimental 70:30 assignment. Seed 42 is a new deterministic choice (historical 42–46 by representation), not a recovered original seed. Python and MATLAB have different RNGs; share the manifest to compare identical IDs.

### Python stages

```sh
python -m sugarcane prepare --data-root DATA --out-dir outputs/validation --protocol validation --strict-paper
python -m sugarcane extract --data-root DATA --out-dir outputs/validation --device cuda
python -m sugarcane benchmark --out-dir outputs/validation
python -m sugarcane audit --data-root DATA --out-dir outputs/audit
```

Audit blur/exposure and perceptual-hash flags are suggestions for manual review, not proof of quality. --handcrafted-only runs 12 configurations without a deep model. --raw disables enhancement; it is not an expert-guidance/plant-mask ablation. --variance controls the 95% individual-descriptor PCA reconstruction default. Fusion/deep use 32 components (capped by sample rank for small smoke tests). --bootstrap 0 disables intervals. Optional visualize, measure, descriptor-figure and compare commands are retained.

### MATLAB stages

```matlab
addpath('matlab');
R = run_paper("DATA","outputs/matlab","validation",Device="gpu",StrictPaper=true);
R2 = run_paper("DATA","outputs/matlab_shared","validation",SharedSplit="outputs/validation/split_manifest.csv");
R3 = run_paper("DATA","outputs/matlab_cpu","historical",Deep=false,Device="cpu");
```

MATLAB independently supports data loading, hashing, preparation, feature extraction, PCA, classification, metrics and ROC export. To consume its split in Python, copy the generated split_manifest.csv into a new output directory, then run Python extract and benchmark (do not run prepare again). Both check actual bytes during extraction. MATLAB does not apply optional Python geometry annotations; use already-curated images for shared evaluations.

## Descriptor and model choices
HOG: 64×64 dimension-compatible reconstruction (8-pixel cells, 2×2 blocks, 1-cell overlap, 9 orientation bins, 7×7 blocks ×36 = 1,764). LBP: 58 uniform 8-bit patterns (at most two circular transitions), enumerated by ascending binary code, plus one non-uniform bin; normalized histogram. SFTA-style: 32 gray levels, four multi-Otsu thresholds (quantiles for low diversity), four above-threshold masks plus four lower/intermediate bands, each contributing boundary box-counting dimension, mean intensity and occupied fraction. Original SFTA settings, exact preprocessing and individual PCA counts are unverified. Native MATLAB and scikit-image HOG, Otsu, resize and pretrained implementations can differ. MATLAB uses ECOC one-vs-all linear SVM and pseudolinear LDA for rank deficiency; Python uses LinearSVC and SVD LDA. Both apply scaling and PCA to training data only. Exact historical model recovery is not claimed.

## Outputs and interpretation
- curation_log.csv, split_manifest.csv, split_audit.csv: audit decisions and cross-partition hash counts.
- features.npz / features.mat: feature cache, aligned to manifest.
- results/run_metadata.json: actual run options and software versions.
- results/table5_all_results.csv, table4_descriptive_test_best.csv, view_metrics.csv (when view labels exist).
- Each configuration directory: predictions with test IDs, scores, counts and normalized percentages, class metrics, ROC/AUC, serialized model.
- Test-best rows are descriptive, not development-selected models.
- Bootstrap intervals assume independent images and may understate uncertainty due to acquisition correlations. Scores are not necessarily calibrated probabilities.
- Historical reference metrics are never used to train, select, tune or synthesize results. The corrected benchmark must be run before publication.

## Scope
No ViT, ESRGAN, ACO–SSA, five-fold CV, synthetic paper accuracy, or new architecture is added. Exact hash-controlled validation is an optional reviewer-facing re-evaluation of the same 15 configurations. Plant/session independence requires actual group identifiers and reviewed group-disjoint partitioning; it is not claimed here.
