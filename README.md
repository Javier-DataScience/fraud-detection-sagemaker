# Fraud Detection – Machine Learning Engineer Project (SageMaker)

## Problem
Credit card fraud detection with highly imbalanced data.
Goal: maximize fraud recall while controlling false positives.

## Dataset
Credit Card Fraud Detection dataset (OpenML).
- Numerical features only
- Target: Class (0 = normal, 1 = fraud)
- Strong class imbalance

## Project Structure

    mle_sagemaker_project/
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── notebooks/
    ├── src/
    │   ├── data.py
    │   ├── train.py
    │   └── evaluate.py
    ├── models/
    │   └── model.pkl
    └── README.md

## Modeling
- Model: LightGBM
- Imbalance handling: scale_pos_weight
- Metrics:
  - PR-AUC (primary)
  - ROC-AUC (secondary)

## Training
Run:
    python src/train.py

## Evaluation
Run:
    python src/evaluate.py

## Notes (MLE Perspective)
- Reproducible train/validation/test split
- Training logic isolated in scripts
- Ready for SageMaker Training Jobs and pipelines
