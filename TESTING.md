# Release validation

## Executed successfully in the current workspace
- Python compilation of all modules and test files.
- CLI help.
- Two core unit tests (test_holdout_core.py), including synthetic manifests with same-label and cross-label exact duplicates, both experiment protocols, training-only PCA, 32-component fusion/deep defaults, bootstrap metrics, predictions and all 15 classifier paths in each mode (30 synthetic classifier evaluations).

## Not executed in the current workspace
- Full Python image-extraction smoke tests: OpenCV and scikit-image unavailable, dependency installation attempted but blocked by package availability. Torch/torchvision and pretrained weights also unavailable.
- MATLAB smoke test: no MATLAB executable/license available here.
- Full 7,361-image benchmark and CAID HPC jobs: not executed for this release.

Run all Python tests after installing dependencies:
    python -m unittest discover -s tests -v

Run MATLAB synthetic tests with installed toolboxes:
    matlab -batch "addpath('matlab'); test_paper"

The synthetic tests do not validate sugarcane accuracy, numerical parity between languages, or biological independence. The historical paper reference table is kept separate from generated outputs.
