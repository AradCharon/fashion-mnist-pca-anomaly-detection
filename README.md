# 👟 Fashion-MNIST PCA-Based Anomaly Detection

> A one-class anomaly detection project using Principal Component Analysis (PCA) to identify anomalous fashion images through reconstruction error.

**Course Project — Mathematical Foundations of Machine Learning**  
**5th Semester, B.Sc. in Mathematics and Applications**  
**Amirkabir University of Technology**

---

## 📌 Project Overview

This project implements a PCA-based anomaly detection system using the **Fashion-MNIST dataset**.

The main objective is to investigate whether Principal Component Analysis can learn the underlying structure of a normal image class and identify images from other classes as anomalies.

Unlike conventional classification, the model is trained exclusively on normal samples. It learns a low-dimensional representation of normal images and detects anomalies based on their reconstruction errors.

In this project:

- 👟 **Normal Class:** Sneaker (Class 7)
- 🚨 **Anomaly Classes:** All remaining nine Fashion-MNIST classes
- 🧮 **Dimensionality Reduction:** Principal Component Analysis
- 📏 **Anomaly Score:** PCA Reconstruction Error
- 🎯 **Detection Strategy:** Threshold-based anomaly detection

The project combines:

- Mathematical foundations of PCA
- Covariance matrix eigendecomposition
- Singular Value Decomposition (SVD)
- One-class learning
- Reconstruction-based anomaly detection
- Threshold calibration
- Model evaluation and comparison

---

## 🖼️ Project Preview

The following visualizations summarize the main stages and results of the project.

### 👕 Fashion-MNIST Samples

![Fashion-MNIST Samples](reports/figures/fashion_mnist_samples.png)

### 📊 Explained Variance

![Explained Variance](reports/figures/explained_variance.png)

### 🔄 PCA Reconstruction

![PCA Reconstruction](reports/figures/pca_reconstruction.png)

### 🎯 Component Selection

![Component Selection](reports/figures/component_selection.png)

### 📈 Reconstruction Error Distribution

![Reconstruction Error Distribution](reports/figures/reconstruction_error_distribution.png)

### 📉 ROC Curve

![Validation ROC Curve](reports/figures/validation_roc_curve.png)

### 🧩 Confusion Matrix

![Test Confusion Matrix](reports/figures/test_confusion_matrix.png)

### 📊 Class-wise Detection Rate

![Class-wise Detection Rate](reports/figures/classwise_detection_rate.png)

### ⚖️ Baseline Comparison

![Baseline Comparison](reports/figures/baseline_comparison.png)

### 🔍 Precision-Recall Tradeoff

![Precision Recall Tradeoff](reports/figures/precision_recall_tradeoff.png)

---

# 🎯 Project Objectives

The project was designed around the following objectives.

### 1. 🧮 Understand the Mathematical Foundations of PCA

- Understand the role of dimensionality reduction.
- Study covariance matrix eigendecomposition.
- Understand eigenvalues and eigenvectors.
- Investigate the relationship between PCA and SVD.
- Analyze explained variance and reconstruction quality.

### 2. 👟 Implement One-Class Learning

- Select one Fashion-MNIST class as the normal class.
- Train the PCA model exclusively on normal samples.
- Treat the remaining classes as anomalies.
- Avoid using anomaly samples during PCA fitting.

### 3. 🔄 Detect Anomalies Using Reconstruction Error

- Project images into the PCA subspace.
- Reconstruct images using selected principal components.
- Calculate reconstruction errors.
- Use reconstruction error as an anomaly score.

### 4. 🎚️ Select Components and Calibrate the Threshold

- Evaluate different numbers of principal components.
- Select the number of components using validation performance.
- Estimate the anomaly detection threshold using normal calibration samples.
- Control the false positive rate through percentile-based calibration.

### 5. 📈 Evaluate and Compare the Model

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

# 📦 Dataset

The project uses the **Fashion-MNIST dataset**, a standard benchmark dataset for image classification and machine learning research.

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
| Training Samples | 6,000 normal images |
| Official Test Samples | 10,000 images |

Each image is represented as a grayscale matrix with dimensions of 28 × 28 pixels.

Before applying PCA, every image is flattened into a 784-dimensional feature vector.

Therefore, the original representation is:

\[
X \in \mathbb{R}^{n \times 784}
\]

where \(n\) represents the number of images.

---

## 🧹 Data Preparation

The dataset is divided into separate subsets to ensure that model fitting, threshold calibration, model selection, and final evaluation are performed independently.

### Normal Training Data

The official training dataset contains 6,000 Sneaker images selected as normal samples.

These samples are divided into:

| Subset | Samples | Purpose |
|---|---:|---|
| PCA Training | 4,800 | Fit PCA |
| Normal Calibration | 1,200 | Calibrate anomaly threshold |
| Total | 6,000 | Normal training data |

### Validation and Test Data

The official test dataset contains 10,000 images.

It is divided into two stratified subsets:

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

This experimental design prevents anomaly samples from influencing PCA fitting or threshold calibration.

---

# 🧠 Mathematical Foundations

## 1. Principal Component Analysis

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

The eigenvectors are sorted according to descending eigenvalues.

The eigenvectors associated with the largest eigenvalues define the principal subspace.

## 2. Dimensionality Reduction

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

## 3. Reconstruction

The original data can be approximately reconstructed from the reduced representation:

\[
\hat{X}_c = ZW_k^T
\]

The reconstructed observations in the original feature space are:

\[
\hat{X} = \hat{X}_c + \mu
\]

The reconstruction error measures how well the PCA subspace represents an observation.

## 4. Reconstruction Error as an Anomaly Score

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

# ⚙️ PCA Implementations

Two mathematical approaches are implemented to obtain the principal components.

## 1. Covariance Matrix Eigendecomposition

The covariance matrix is calculated from centered training data:

\[
C = \frac{1}{n-1}X_c^T X_c
\]

Then, its eigenvalues and eigenvectors are computed.

The eigenvectors corresponding to the largest eigenvalues are selected as principal components.

This implementation demonstrates the direct mathematical definition of PCA.

## 2. Singular Value Decomposition (SVD)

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

## 3. Numerical Comparison

The two implementations are compared through:

- Eigenvalue comparison
- Principal direction alignment
- Numerical consistency

### Numerical Results

| Metric | Result |
|---|---:|
| Relative Eigenvalue Error (Top 50) | \(2.771 \times 10^{-15}\) |
| Mean Absolute Component Alignment | 1.000 |
| Minimum Component Alignment | 1.000 |

The results demonstrate strong numerical agreement between the covariance eigendecomposition and SVD implementations.

---

# 📊 Explained Variance Analysis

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

---

# 🎯 Model Selection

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

# 🎚️ Threshold Calibration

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

---

# 📈 Model Evaluation

The selected model is evaluated on the independent final test dataset.

## 1. Overall Performance

<badge color="success">Final Test Results</badge>

| Metric | Result |
|---|---:|
| ROC-AUC | **0.9872** |
| Average Precision | **0.9986** |
| Anomaly Precision | **0.9976** |
| Anomaly Recall | **0.9216** |
| Anomaly F1-Score | **0.9581** |
| Accuracy | **0.9274** |

The model achieves strong ranking performance and identifies most anomalous samples.

The high precision indicates that most samples classified as anomalies are actually anomalies.

The recall value indicates that some anomalous samples are still classified as normal.

## 2. Confusion Matrix

The final test confusion matrix is:

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 490 | 10 |
| Anomaly | 353 | 4,147 |

Therefore:

- True Negatives (TN): 490
- False Positives (FP): 10
- False Negatives (FN): 353
- True Positives (TP): 4,147

The model correctly identifies 4,147 anomalous images while producing only 10 false positives.

## 3. Class-wise Detection Analysis

The anomaly category contains nine different Fashion-MNIST classes.

Evaluating class-wise detection rates helps investigate whether the model detects all anomaly categories equally well.

Different classes may produce different reconstruction error distributions because some classes are visually more similar to Sneakers than others.

This analysis provides additional insight beyond the overall evaluation metrics.

## 4. Baseline Comparison

To evaluate the usefulness of PCA reconstruction error, a simple mean-distance baseline is also implemented.

### ROC-AUC Comparison

| Method | ROC-AUC |
|---|---:|
| Mean-Distance Baseline | 0.9833 |
| PCA Reconstruction Error | **0.9872** |

The PCA-based approach improves ROC-AUC by:

\[
0.9872 - 0.9833 = 0.0039
\]

Although the improvement is relatively small, PCA provides a stronger anomaly ranking performance on the final test set.

---

# 🧩 One-Class Learning Approach

A central aspect of this project is the use of one-class learning.

Unlike conventional supervised classification, the PCA model does not learn a decision boundary between all ten Fashion-MNIST classes.

Instead, it learns the structure of a single normal category.

The training process follows these steps:

1. Select Sneaker images as normal samples.
2. Fit PCA using only normal training observations.
3. Reconstruct normal and anomalous images using the learned PCA subspace.
4. Calculate reconstruction errors.
5. Calibrate the threshold using normal calibration observations.
6. Classify observations according to their reconstruction errors.
7. Evaluate the final model on unseen test observations.

This approach demonstrates how a model can identify previously unseen patterns without requiring labeled anomaly samples during training.

---

# 🏗️ Project Architecture

The project is organized around a reproducible Jupyter Notebook workflow.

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

# 📓 Notebook Structure

The notebook follows a sequential experimental workflow.

### 1. Dataset Loading and Exploration

- Load Fashion-MNIST.
- Inspect image dimensions and labels.
- Visualize representative samples.
- Identify the normal and anomaly classes.

### 2. Data Preparation

- Flatten images into 784-dimensional vectors.
- Separate normal and anomaly observations.
- Create training, calibration, validation, and test subsets.
- Apply reproducible data splitting.

### 3. PCA Mathematical Implementation

- Center the training data.
- Construct the covariance matrix.
- Perform eigendecomposition.
- Implement PCA using SVD.
- Compare numerical results.

### 4. Explained Variance Analysis

- Calculate explained variance ratios.
- Calculate cumulative explained variance.
- Determine the number of components required for different variance levels.

### 5. Component Selection

- Evaluate multiple component configurations.
- Calculate validation reconstruction errors.
- Compare validation ROC-AUC.
- Select the final number of components.

### 6. Threshold Calibration

- Calculate reconstruction errors for normal calibration observations.
- Determine the 95th percentile threshold.
- Estimate the empirical false positive rate.

### 7. Final Evaluation

- Calculate test reconstruction errors.
- Generate anomaly predictions.
- Calculate classification metrics.
- Analyze the confusion matrix.
- Evaluate class-wise detection performance.

### 8. Baseline Comparison

- Implement a mean-distance baseline.
- Compare ROC-AUC results.
- Analyze the performance difference.

---

# 🛠️ Technologies

| Technology | Purpose |
|---|---|
| 🐍 Python | Core programming language |
| 🔢 NumPy | Numerical computation |
| 🐼 Pandas | Data manipulation |
| 📊 Matplotlib | Data visualization |
| 🎨 Seaborn | Statistical visualization |
| 🤖 Scikit-learn | PCA, dataset handling, and evaluation |
| 📓 Jupyter Notebook | Interactive experimentation |

---

# 🧠 Machine Learning and Mathematical Concepts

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

# 🔬 Engineering Highlights

### 1. 🛡️ No Anomaly Leakage During Training

PCA is fitted exclusively on normal training observations.

Anomaly samples are not used to learn the principal subspace.

### 2. 🎚️ Independent Threshold Calibration

The anomaly threshold is calculated using a separate normal calibration subset rather than the PCA fitting data.

### 3. 📊 Validation-Based Model Selection

The number of principal components is selected using validation performance.

The final test set is not used for selecting the model configuration.

### 4. 🧮 Independent PCA Implementations

Both covariance eigendecomposition and SVD are implemented and numerically compared.

### 5. 🔁 Reproducibility

The experimental data splitting uses:

```python
random_state = 42
```

### 6. 📈 Baseline Comparison

The proposed PCA method is compared against a mean-distance baseline to provide a reference for evaluating its effectiveness.

---

# ⚠️ Limitations

The current implementation has several limitations.

### 1. Single Normal Class

The model is designed around Sneaker images.

Its performance may differ significantly when another class is selected as the normal category.

### 2. Reconstruction Error Limitations

Anomalous images that are visually similar to normal images may still have relatively low reconstruction errors.

Consequently, some anomalies may remain undetected.

### 3. Linear Dimensionality Reduction

PCA captures linear relationships in the data.

More complex nonlinear structures may require alternative dimensionality reduction or anomaly detection methods.

### 4. Threshold Sensitivity

The detection performance depends on the selected threshold.

Changing the calibration percentile affects the balance between false positives and false negatives.

### 5. Dataset Scope

The experiments are conducted on Fashion-MNIST.

The results do not necessarily generalize to more complex image datasets or real-world anomaly detection applications.

---

# 🚀 Future Roadmap

Possible future improvements include:

- 🔍 Comparing PCA with Kernel PCA.
- 🧠 Implementing Autoencoder-based anomaly detection.
- 📊 Comparing different normal classes.
- 🎚️ Investigating alternative threshold calibration methods.
- ⚖️ Comparing additional anomaly scoring techniques.
- 📈 Evaluating performance under different contamination levels.
- 🧪 Performing more extensive sensitivity analysis.
- 🔬 Investigating the relationship between reconstruction error and visual similarity.

These items are potential extensions and are not part of the current implementation.

---

# 📁 Generated Reports

Selected experimental figures are intended to be stored in:

```text
reports/figures/
```

The figures cover:

- Dataset visualization
- Explained variance
- PCA reconstruction
- Component selection
- Reconstruction error distributions
- Validation ROC curve
- Final confusion matrix
- Class-wise detection rates
- Baseline comparison
- Precision-recall tradeoff

---

# 🎯 Final Conclusion

This project demonstrates a complete PCA-based anomaly detection workflow using Fashion-MNIST.

By learning the underlying structure of normal Sneaker images, the model identifies anomalous observations through reconstruction error.

The final model uses 100 principal components and a threshold calibrated at the 95th percentile of normal calibration errors.

On the independent test dataset, the proposed method achieves:

```text
ROC-AUC          = 0.9872
Average Precision = 0.9986
Precision         = 0.9976
Recall            = 0.9216
F1-Score          = 0.9581
Accuracy          = 0.9274
```

The numerical comparison also demonstrates strong agreement between covariance eigendecomposition and SVD implementations.

Overall, the project provides a practical demonstration of how mathematical concepts such as eigenvalue decomposition, singular value decomposition, and dimensionality reduction can be applied to an unsupervised anomaly detection problem.

---

# 📜 License

This project is released under the **MIT License**.

See the `LICENSE` file for details.

The Fashion-MNIST dataset is provided separately under its respective dataset licensing terms.

---

# 👨‍💻 Author

**Arad Shafiee**

Mathematics & Computer Science Student

Interested in:

* Artificial Intelligence
* Machine Learning
* Data Mining
* Software Engineering
* Algorithms

GitHub: [@AradCharon](https://github.com/AradCharon)

---

# ⭐ Repository

[AradCharon/fashion-mnist-pca-anomaly-detection](https://github.com/AradCharon/fashion-mnist-pca-anomaly-detection)

---

> 👟 **Fashion-MNIST PCA-Based Anomaly Detection**
>
> Mathematical Foundations • PCA • One-Class Learning • Anomaly Detection • Machine Learning
