# 👟 Fashion-MNIST PCA-Based Anomaly Detection

> A one-class anomaly detection project using Principal Component Analysis (PCA) to identify anomalous fashion images through reconstruction error.

**Course Project:** Mathematical Foundations of Machine Learning  
**Program:** B.Sc. in Mathematics and Applications  
**Institution:** Amirkabir University of Technology

---

## 📌 Project Overview

This project implements a PCA-based anomaly detection system using the **Fashion-MNIST dataset**.

The main objective is to investigate whether Principal Component Analysis can learn the underlying structure of a normal image class and identify images from other classes as anomalies.

Unlike conventional multi-class classification, the model is trained exclusively on normal samples. It learns a low-dimensional representation of normal images and detects anomalies based on their reconstruction errors.

In this project:

- **Normal Class:** Sneaker (Class 7)
- **Anomaly Classes:** All remaining nine Fashion-MNIST classes
- **Dimensionality Reduction:** Principal Component Analysis
- **Anomaly Score:** PCA Reconstruction Error
- **Detection Strategy:** Threshold-based anomaly detection

The project combines mathematical foundations of PCA, covariance matrix eigendecomposition, Singular Value Decomposition (SVD), one-class learning, reconstruction-based anomaly detection, threshold calibration, and quantitative model evaluation.

### Experimental Setup

| Component | Configuration |
|---|---|
| Dataset | Fashion-MNIST |
| Image Representation | 28 × 28 grayscale |
| Flattened Features | 784 |
| Normal Category | Sneaker (label 7) |
| Anomaly Categories | The other nine classes |
| Learning Paradigm | One-class anomaly detection |
| PCA Implementations | Covariance Eigendecomposition and SVD |
| Anomaly Score | Mean Squared Reconstruction Error |
| Selected Components | 100 |
| Threshold | 95th percentile of normal calibration errors |
| Random Seed | 42 |

---

## 🖼️ Project Visualizations

The following figures summarize the main stages and results of the project.

### 1. Dataset Inspection

![Fashion-MNIST Samples](reports/figures/fashion_mnist_samples.png)

### 2. PCA Representation and Reconstruction

**Cumulative Explained Variance**

![Explained Variance](reports/figures/explained_variance.png)

**Original and PCA-Reconstructed Images**

![PCA Reconstruction](reports/figures/pca_reconstruction.png)

### 3. Model Selection and Anomaly Scoring

**Validation Performance Across Candidate Component Counts**

![Component Selection](reports/figures/component_selection.png)

**Reconstruction Error Distributions**

![Reconstruction Error Distribution](reports/figures/reconstruction_error_distribution.png)

### 4. Model Evaluation

**Validation ROC Curve**

![Validation ROC Curve](reports/figures/validation_roc_curve.png)

**Final Test Confusion Matrix**

![Test Confusion Matrix](reports/figures/test_confusion_matrix.png)

**Class-wise Anomaly Detection Rate**

![Class-wise Detection Rate](reports/figures/classwise_detection_rate.png)

### 5. Comparative Analysis

**PCA versus Mean-Distance Baseline**

![Baseline Comparison](reports/figures/baseline_comparison.png)

**Precision-Recall Tradeoff**

![Precision-Recall Tradeoff](reports/figures/precision_recall_tradeoff.png)

---

## 🎯 Project Objectives

The project was designed around the following objectives.

### 1. Understand the Mathematical Foundations of PCA

- Understand the role of dimensionality reduction.
- Study covariance matrix eigendecomposition.
- Understand eigenvalues and eigenvectors.
- Investigate the relationship between PCA and SVD.
- Analyze explained variance and reconstruction quality.

### 2. Implement One-Class Learning

- Select one Fashion-MNIST class as the normal class.
- Fit the PCA model exclusively on normal samples.
- Treat the remaining classes as anomalies.
- Avoid using anomaly samples during PCA fitting.

### 3. Detect Anomalies Using Reconstruction Error

- Project images into the PCA subspace.
- Reconstruct images using selected principal components.
- Calculate reconstruction errors.
- Use reconstruction error as a continuous anomaly score.

### 4. Select Components and Calibrate the Threshold

- Evaluate different numbers of principal components.
- Select the number of components using validation performance.
- Estimate the anomaly detection threshold using normal calibration samples.
- Control the false positive rate through percentile-based calibration.

### 5. Evaluate and Compare the Model

Evaluate the proposed method using:

- ROC-AUC
- Average Precision
- Precision
- Recall
- F1-score
- Accuracy
- Confusion Matrix

Compare PCA reconstruction error against a simple mean-distance baseline.

---

## 📦 Dataset

The project uses the **Fashion-MNIST dataset**, a benchmark dataset for image classification and machine learning research.

### Dataset Information

| Property | Description |
|---|---|
| Dataset | Fashion-MNIST |
| Image Dimensions | 28 × 28 pixels |
| Flattened Dimensions | 784 |
| Number of Classes | 10 |
| Normal Class | Sneaker |
| Normal Label | 7 |
| Anomaly Classes | Remaining 9 classes |
| Normal Training Samples | 6,000 |
| Official Test Samples | 10,000 |

Each image is represented as a grayscale matrix with dimensions of 28 × 28 pixels.

Before applying PCA, every image is flattened into a 784-dimensional feature vector:

\[
X \in \mathbb{R}^{n \times 784}
\]

where \(n\) represents the number of images.

### Data Preparation

The dataset is divided into separate subsets to ensure that model fitting, threshold calibration, model selection, and final evaluation are performed independently.

#### Normal Training Data

The official training dataset contains 6,000 Sneaker images selected as normal samples.

These samples are divided into:

| Subset | Samples | Purpose |
|---|---:|---|
| PCA Training | 4,800 | Fit PCA |
| Normal Calibration | 1,200 | Calibrate anomaly threshold |
| Total | 6,000 | Normal training data |

#### Validation and Final Test Data

The official test dataset contains 10,000 images. It is stratified into two subsets:

| Subset | Total Samples | Normal | Anomaly |
|---|---:|---:|---:|
| Validation | 5,000 | 500 | 4,500 |
| Final Test | 5,000 | 500 | 4,500 |

The validation set is used for selecting the number of principal components.

The final test set is reserved for evaluating the selected model.

**Random State:**

```python
random_state = 42
```

The PCA model is never fitted on anomaly examples, and the threshold is calibrated exclusively using normal observations.

> **Evaluation Protocol Note:** Both validation and final-test subsets are derived from the official Fashion-MNIST test split. The final-test subset is independent of component selection and threshold calibration, but it is not the entire untouched official test set.

---

## 🧠 Mathematical Foundations

### 1. Principal Component Analysis

Principal Component Analysis is a dimensionality reduction technique that transforms high-dimensional data into a lower-dimensional representation while preserving as much variance as possible.

Given a dataset:

\[
X \in \mathbb{R}^{n \times d}
\]

where:

- \(n\) is the number of observations.
- \(d\) is the number of features.

The first step is centering the data:

\[
X_c = X - \mu
\]

where \(\mu\) is the feature-wise mean vector.

The covariance matrix is then calculated:

\[
C = \frac{1}{n-1}X_c^T X_c
\]

PCA obtains the principal directions by solving the eigenvalue problem:

\[
Cv_i = \lambda_i v_i
\]

where:

- \(\lambda_i\) represents the eigenvalue.
- \(v_i\) represents the corresponding eigenvector.

The eigenvectors are sorted according to descending eigenvalues. The eigenvectors associated with the largest eigenvalues define the principal subspace.

### 2. Dimensionality Reduction

For a selected number of components \(k\), the projection matrix is:

\[
W_k = [v_1,v_2,\ldots,v_k]
\]

The low-dimensional representation is:

\[
Z = X_c W_k
\]

where:

\[
Z \in \mathbb{R}^{n \times k}
\]

This transformation reduces the original 784-dimensional representation to \(k\) dimensions.

### 3. Reconstruction

The original data can be approximately reconstructed from the reduced representation:

\[
\hat{X}_c = ZW_k^T
\]

The reconstructed observations in the original feature space are:

\[
\hat{X} = \hat{X}_c + \mu
\]

The reconstruction error measures how well the PCA subspace represents an observation.

### 4. Reconstruction Error as an Anomaly Score

For an observation \(x_i\), the reconstruction error is calculated as:

\[
E(x_i) =
\frac{1}{d}
\sum_{j=1}^{d}
(x_{ij}-\hat{x}_{ij})^2
\]

A smaller reconstruction error indicates that the observation is well represented by the learned normal subspace.

A larger reconstruction error suggests that the observation differs from the learned normal structure.

Therefore, the anomaly score is defined as:

\[
S(x) = E(x)
\]

The final decision rule is:

\[
\hat{y}(x)=
\begin{cases}
0 & E(x)\leq \tau\\
1 & E(x)>\tau
\end{cases}
\]

where \(\tau\) is the anomaly detection threshold.

---

## ⚙️ PCA Implementations

Two mathematical approaches are implemented to obtain the principal components.

### 1. Covariance Matrix Eigendecomposition

The covariance matrix is calculated from centered training data:

\[
C = \frac{1}{n-1}X_c^T X_c
\]

Then, its eigenvalues and eigenvectors are computed.

The eigenvectors corresponding to the largest eigenvalues are selected as principal components.

This implementation demonstrates the direct mathematical definition of PCA.

### 2. Singular Value Decomposition (SVD)

SVD decomposes the centered data matrix as:

\[
X_c = U\Sigma V^T
\]

The right singular vectors in \(V\) represent the principal directions.

The relationship between singular values and covariance eigenvalues is:

\[
\lambda_i = \frac{\sigma_i^2}{n-1}
\]

SVD provides an alternative computational approach to PCA without explicitly constructing the covariance matrix.

### 3. Numerical Comparison

The two implementations are compared through:

- Eigenvalue comparison
- Principal direction alignment
- Numerical consistency

#### Numerical Results

| Metric | Result |
|---|---:|
| Relative Eigenvalue Error (Top 50) | \(2.771 \times 10^{-15}\) |
| Mean Absolute Component Alignment | 1.000 |
| Minimum Component Alignment | 1.000 |

The results demonstrate strong numerical agreement between the covariance eigendecomposition and SVD implementations.

---

## 📊 Explained Variance Analysis

Explained variance measures how much of the total variance in the original dataset is preserved by each principal component.

The explained variance ratio of component \(i\) is:

\[
r_i =
\frac{\lambda_i}
{\sum_{j=1}^{d}\lambda_j}
\]

The cumulative explained variance is:

\[
R_k = \sum_{i=1}^{k}r_i
\]

### Explained Variance Results

| Target Variance | Required Components |
|---|---:|
| 90% | 79 |
| 95% | 139 |

These results illustrate the trade-off between dimensionality reduction and information preservation.

Explained variance is informative for dimensionality reduction, but the final component count for anomaly detection is selected separately using validation performance.

---

## 🎯 Model Selection

Different numbers of principal components were evaluated to identify a suitable dimensionality for anomaly detection.

### Candidate Components

```python
component_candidates = [
    5, 10, 20, 30, 50, 75,
    100, 150, 200, 300, 500
]
```

Each candidate model was evaluated on the validation dataset.

ROC-AUC was used as the main criterion for selecting the number of components.

### Selected Configuration

| Parameter | Value |
|---|---:|
| Selected Components | 100 |
| Validation ROC-AUC | 0.9866 |
| Validation Average Precision | 0.9985 |

The selected PCA model uses 100 principal components.

---

## 🎚️ Threshold Calibration

After fitting PCA, the anomaly detection threshold must be determined.

Instead of selecting an arbitrary threshold, the project uses the reconstruction errors of normal calibration samples.

The threshold is defined as the 95th percentile of normal calibration reconstruction errors:

\[
\tau = Q_{0.95}(E_{\text{normal}})
\]

### Calibration Results

| Metric | Value |
|---|---:|
| Calibration Samples | 1,200 |
| Calibration Percentile | 95% |
| Reconstruction Error Threshold | 0.00696773 |
| Empirical Calibration FPR | 5% |

This approach establishes a threshold based exclusively on normal observations.

The 5% empirical false-positive rate is measured on the calibration sample and does not guarantee the same rate on unseen data.

---

## 📈 Model Evaluation

The selected model is evaluated on the independent final-test partition.

### 1. Overall Performance

| Metric | Result |
|---|---:|
| ROC-AUC | **0.9872** |
| Average Precision | **0.9986** |
| Anomaly Precision | **0.9976** |
| Anomaly Recall | **0.9216** |
| Anomaly F1-Score | **0.9581** |
| Accuracy | **0.9274** |

ROC-AUC and Average Precision evaluate the ranking quality of continuous anomaly scores.

Precision, recall, F1-score, and accuracy are calculated after applying the calibrated threshold.

The high anomaly precision indicates that images flagged as anomalous are rarely normal Sneakers in this test partition.

The lower anomaly recall shows that some anomalous images are still assigned scores below the threshold.

### 2. Confusion Matrix

With anomaly treated as the positive class, the final test confusion matrix is:

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 490 | 10 |
| Anomaly | 353 | 4,147 |

Therefore:

- **True Negatives (TN):** 490
- **False Positives (FP):** 10
- **False Negatives (FN):** 353
- **True Positives (TP):** 4,147

The model correctly accepts 490 of the 500 normal images and detects 4,147 of the 4,500 anomalous images.

### 3. Class-wise Detection Analysis

Detection performance varies across anomaly categories.

| Fashion-MNIST Category | Detected as Anomaly |
|---|---:|
| Coat | 100.0% |
| Pullover | 100.0% |
| Trouser | 100.0% |
| Shirt | 100.0% |
| Dress | 100.0% |
| T-shirt/top | 99.6% |
| Bag | 99.4% |
| Ankle boot | 74.6% |
| Sandal | 55.8% |
| Sneaker (normal) | 2.0% |

Sandal and Ankle boot are the most difficult anomaly categories in this experiment.

Their visual structures are more similar to Sneakers than those of most other categories, resulting in greater overlap with the normal reconstruction-error distribution.

### 4. Baseline Comparison

To evaluate the usefulness of PCA reconstruction error, a simple mean-distance baseline is also implemented.

The baseline is based on the root mean squared pixel distance from the normal-class mean image.

| Method | Validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| Mean-Distance Baseline | 0.9790 | 0.9833 |
| PCA Reconstruction (100 Components) | **0.9866** | **0.9872** |

The absolute test ROC-AUC improvement is approximately:

\[
0.9872 - 0.9833 = 0.0039
\]

Although the improvement is relatively small, PCA provides stronger anomaly ranking performance than the mean-distance baseline on this split.

---

## 🧩 One-Class Learning Approach

A central aspect of this project is the use of one-class learning.

Unlike conventional supervised classification, the PCA model does not learn a decision boundary between all ten Fashion-MNIST classes.

Instead, it learns the structure of a single normal category.

The training and detection process follows these steps:

1. Select Sneaker images as normal samples.
2. Fit PCA using only normal training observations.
3. Reconstruct normal and anomalous images using the learned PCA subspace.
4. Calculate reconstruction errors.
5. Calibrate the threshold using normal calibration observations.
6. Classify observations according to their reconstruction errors.
7. Evaluate the final model on unseen test observations.

This approach demonstrates how a model can identify patterns that differ from the learned normal structure without requiring labeled anomaly samples during model fitting.

---

## 📓 Notebook Structure

The Jupyter Notebook is organized as a sequential experimental workflow.

1. **Environment Setup:** Import dependencies and initialize random seeds.
2. **Dataset Loading and Exploration:** Load Fashion-MNIST, inspect labels, and visualize representative samples.
3. **Data Preparation:** Flatten images into 784-dimensional vectors and create fitting, calibration, validation, and test subsets.
4. **PCA Mathematical Implementation:** Calculate principal directions using covariance eigendecomposition and SVD.
5. **Numerical Verification:** Compare eigenvalues and principal directions from both implementations.
6. **Explained Variance Analysis:** Calculate individual and cumulative explained variance.
7. **Reconstruction and Scoring:** Project and reconstruct observations and calculate per-image reconstruction errors.
8. **Baseline Implementation:** Calculate distance from the normal-class mean image.
9. **Model Selection:** Compare candidate component counts using validation ROC-AUC and Average Precision.
10. **Threshold Calibration:** Estimate the 95th-percentile threshold from normal calibration errors.
11. **Final Evaluation:** Report ranking metrics, threshold-based metrics, and the confusion matrix.
12. **Diagnostic Analysis:** Inspect class-wise detection rates and misclassified examples.
13. **Comparative Analysis:** Compare PCA with the mean-distance baseline and examine precision-recall operating points.

---

## 🛠️ Technologies

| Technology | Role |
|---|---|
| Python | Core implementation |
| NumPy | Array operations and numerical computation |
| Pandas | Experimental result tables |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| PyTorch / torchvision | Fashion-MNIST loading and tensor support |
| scikit-learn | Data splitting and evaluation metrics |
| Jupyter Notebook | Experiment development and documentation |

---

## 🧠 Machine Learning and Mathematical Concepts

This project demonstrates practical understanding of:

- Unsupervised Learning
- One-Class Learning
- Anomaly Detection
- Principal Component Analysis
- Covariance Matrix
- Eigenvalues and Eigenvectors
- Singular Value Decomposition
- Dimensionality Reduction
- Explained Variance
- Reconstruction Error
- Threshold Calibration
- ROC-AUC
- Precision-Recall Analysis
- Confusion Matrix
- False Positive Rate
- Model Selection
- Numerical Stability

---

## 🔬 Engineering Highlights

### 1. No Anomaly Leakage During Training

PCA is fitted exclusively on normal training observations.

Anomaly samples are not used to learn the principal subspace.

### 2. Independent Threshold Calibration

The anomaly threshold is calculated using a separate normal calibration subset rather than the PCA fitting data.

### 3. Validation-Based Model Selection

The number of principal components is selected using validation performance.

The final test set is not used for selecting the model configuration.

### 4. Independent PCA Implementations

Both covariance eigendecomposition and SVD are implemented and numerically compared.

### 5. Reproducibility

The experimental data splitting uses:

```python
random_state = 42
```

### 6. Baseline Comparison

The proposed PCA method is compared against a mean-distance baseline to provide a reference for evaluating its effectiveness.

---

## ⚠️ Limitations and Future Work

### Limitations

- **Single Normal Category:** The model is designed around Sneaker images. Its performance may differ significantly when another class is selected as the normal category.
- **Linear Subspace Assumption:** PCA captures linear relationships in the data and may not represent more complex nonlinear image structures.
- **Visual Similarity:** Anomalous images that are visually similar to normal images may still have relatively low reconstruction errors and remain undetected.
- **Threshold Sensitivity:** Changing the calibration percentile affects the balance between false positives and false negatives.
- **Dataset Scope:** Fashion-MNIST is a relatively simple benchmark. These results do not necessarily generalize to more complex real-world anomaly detection applications.
- **Evaluation Protocol:** Validation and final testing are derived from the official test split. A stricter benchmark could reserve the complete official test set for one final evaluation and conduct model selection using only training-derived data.

### Potential Extensions

- Compare PCA with Kernel PCA and other nonlinear representations.
- Implement Autoencoder-based anomaly detection.
- Evaluate alternative normal categories.
- Compare additional anomaly scoring functions.
- Study threshold calibration under different target false-positive rates.
- Perform sensitivity analysis over component count and calibration percentile.
- Compare against methods such as One-Class SVM and Isolation Forest.
- Investigate the relationship between reconstruction error and visual similarity.

These are proposed extensions and are not part of the current implementation.

---

## 📁 Repository Structure

```text
fashion-mnist-pca-anomaly-detection/
│
├── FashionMNIST_PCA_Based_Anomaly_Detection.ipynb
│
├── reports/
│   └── figures/
│       ├── fashion_mnist_samples.png
│       ├── explained_variance.png
│       ├── pca_reconstruction.png
│       ├── component_selection.png
│       ├── reconstruction_error_distribution.png
│       ├── validation_roc_curve.png
│       ├── test_confusion_matrix.png
│       ├── classwise_detection_rate.png
│       ├── baseline_comparison.png
│       └── precision_recall_tradeoff.png
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Installation and Execution

### Requirements

- Python 3.10 or later
- pip
- JupyterLab or Jupyter Notebook

### 1. Clone the Repository

```bash
git clone https://github.com/AradCharon/fashion-mnist-pca-anomaly-detection.git
cd fashion-mnist-pca-anomaly-detection
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU-enabled PyTorch installations, install the build that matches your CUDA environment by following the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

### 4. Launch the Notebook

```bash
jupyter lab
```

Open `FashionMNIST_PCA_Based_Anomaly_Detection.ipynb` and run the cells in order.

The notebook downloads Fashion-MNIST automatically through `torchvision` and stores the dataset in the local `data/` directory.

The dataset is intentionally excluded from version control, while the generated project figures are included under `reports/figures/`.

---

## 📜 License

This project is released under the **MIT License**.

See the `LICENSE` file for details.

The Fashion-MNIST dataset is provided separately and remains subject to its own terms of use.

---

## 👨‍💻 Author

**Arad Shafiee**

B.Sc. Student in Mathematics and Applications | Computer Science

**Academic Interests:**

- Artificial Intelligence
- Machine Learning
- Data Mining
- Algorithms
- Software Engineering

GitHub: [@AradCharon](https://github.com/AradCharon)

---

## ⭐ Repository

[AradCharon/fashion-mnist-pca-anomaly-detection](https://github.com/AradCharon/fashion-mnist-pca-anomaly-detection)

---

> 👟 **Fashion-MNIST PCA-Based Anomaly Detection**
>
> Mathematical Foundations • PCA • One-Class Learning • Anomaly Detection • Machine Learning