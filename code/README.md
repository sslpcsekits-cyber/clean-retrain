# CLEAN-Retrain reference implementation

Safety kernel for drift-triggered retraining: paired replay (Stage A), dual-context
gate (Stage B), canonical baseline invariant (Stage C). Companion code for the paper
"A Design and Evaluation Protocol for Preventing Silent Fault Absorption in Automated MLOps".

```
clean_retrain/   core library (no AWS dependency)
tests/           48 unit tests (library, controller, simulator, loaders): python -m unittest discover tests
examples/        synthetic pipeline + B0-vs-CLEAN smoke demo (synthetic; not paper results)
aws/             Lambda, Processing entrypoints, Step Functions ASL, Pipelines template
```

Quick start:
```
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scikit-learn
python -m unittest discover tests -v
python examples/demo_b0_vs_clean.py
```
Follow the step-by-step setup guide shared with this repository for calibration and AWS deployment.

AWS demo (see the "Run on AWS" tab of the run guide):
```
aws/cloudformation.yaml        one stack: KMS, S3, ECR, DynamoDB, IAM, Lambda, SNS, Step Functions
aws/demo/                      demo pipeline image, compare image, prepare_demo.py
aws/retrain/                   Part 2: train.py, my_features.py, prepare_retrain.py (SageMaker Pipelines)
```
See CHANGELOG.md for v1.1 fixes.

Route 2 (evaluation protocol, runs in Colab): see experiments/README_ROUTE2.md and ../notebooks/CLEAN_Retrain_Route2.ipynb.
