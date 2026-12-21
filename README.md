# PCA-Based Anomaly Detection on Fashion-MNIST

## Overview

This project implements a reconstruction-based anomaly detection system using **Principal Component Analysis (PCA)** on the Fashion-MNIST dataset.

The model is trained exclusively on images belonging to the **Sneaker** class, which is defined as the normal class. Images from the remaining nine categories are treated as anomalies. PCA learns a low-dimensional representation of normal samples, and reconstruction error is used as the anomaly score.

The project investigates two PCA implementations (Covariance Eigendecomposition and Singular Value Decomposition), compares their numerical results, selects the optimal number of principal components, and evaluates anomaly detection performance using multiple metrics.

**Academic Context:** This work is one of the projects completed as part of the **Mathematical Foundations of Machine Learning** course during the **5th semester** of the Bachelor's degree in Mathematics and Applications at **Amirkabir University of Technology**.

## Files

- `FashionMNIST_PCA_Based_Anomaly_Detection.ipynb`: Complete implementation, experiments, visualizations, and evaluation.
- `requirements.txt`: Python dependencies.

## Methodology

The anomaly detection pipeline consists of the following stages:

1. **Dataset Preparation:** Loading and preprocessing Fashion-MNIST images, including normalization and flattening each 28 × 28 image into a 784-dimensional vector.
2. **One-Class Learning:** Using Sneaker (class 7) as the only normal category for model training.
3. **PCA Implementation:** Implementing PCA through both covariance matrix eigendecomposition and SVD.
4. **Numerical Comparison:** Comparing eigenvalues and principal directions obtained from the two implementations.
5. **Component Selection:** Selecting the number of principal components based on validation ROC-AUC.
6. **Anomaly Scoring:** Reconstructing input images and calculating their mean squared reconstruction error (MSE).
7. **Threshold Calibration:** Setting the anomaly threshold using the 95th percentile of reconstruction errors from normal calibration samples.
8. **Model Evaluation:** Assessing the model using ROC-AUC, Average Precision, Precision, Recall, F1-score, and confusion matrix analysis.
9. **Baseline Comparison:** Comparing PCA-based anomaly detection against a mean-distance baseline.

## Experimental Results

The selected PCA model uses **100 principal components** and achieves the following results on the held-out test partition:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9872 |
| Average Precision | 0.9986 |
| Anomaly Precision | 0.9976 |
| Anomaly Recall | 0.9216 |
| Anomaly F1-score | 0.9581 |
| Accuracy | 0.9274 |
| Selected Components | 100 |
| Anomaly Threshold | 0.00696773 |

### Confusion Matrix

| | Predicted Normal | Predicted Anomaly |
|---|---:|---:|
| Actual Normal | 490 | 10 |
| Actual Anomaly | 353 | 4,147 |

The results demonstrate strong anomaly-ranking performance. However, visually similar categories, particularly Sandal and Ankle boot, are more difficult to distinguish from the normal Sneaker class.

### Baseline Comparison

| Model | Test ROC-AUC |
|---|---:|
| Mean-Distance Baseline | 0.9833 |
| PCA Reconstruction Error | **0.9872** |

PCA achieves an absolute ROC-AUC improvement of approximately 0.0039 over the baseline.

## Dataset and Experimental Protocol

Fashion-MNIST consists of 70,000 grayscale images across ten clothing categories, with each image having a resolution of 28 × 28 pixels.

The dataset is divided into the following partitions:

| Partition | Samples | Purpose |
|---|---:|---|
| PCA Training | 4,800 | Learning the normal-class subspace |
| Threshold Calibration | 1,200 | Calibrating the anomaly threshold |
| Validation | 5,000 | Selecting the number of components |
| Final Test | 5,000 | Evaluating final performance |

Only normal Sneaker images are used to fit PCA. Binary labels are used for validation and evaluation, not for learning the PCA representation.

The validation and final test partitions are separate stratified subsets of the official Fashion-MNIST test split. The final test partition is not used for model selection or threshold calibration.

## Setup

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

jupyter lab
```

Open `FashionMNIST_PCA_Based_Anomaly_Detection.ipynb` and execute the cells sequentially.

The Fashion-MNIST dataset is downloaded automatically through `torchvision` and cached in the local `data/` directory during the first execution.

## Technologies

- Python
- NumPy
- Pandas
- PyTorch
- Torchvision
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Important Notes

- The experiment uses a fixed random seed of `42` for reproducibility.
- The anomaly threshold is calibrated using normal training samples only.
- Average Precision should be interpreted alongside ROC-AUC and class-specific metrics because anomalies represent 90% of the validation and test partitions.
- The model is a dataset-specific experimental baseline. Its performance should not be assumed to generalize directly to real-world anomaly detection applications.
- Numerical results and execution times may vary slightly across hardware and software environments.

## License

This project is released under the MIT License.