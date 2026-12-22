# Fashion-MNIST Anomaly Detection with PCA

A reconstruction-based, one-class anomaly detection study using Principal Component Analysis (PCA) on Fashion-MNIST. The model is fitted exclusively on **Sneaker** images and identifies observations from the remaining nine categories as anomalies based on their PCA reconstruction error.

**Course project:** Mathematical Foundations of Machine Learning  
**Program:** B.Sc. in Mathematics and Applications  
**Institution:** Amirkabir University of Technology

---

## Project Overview

This project investigates whether a low-dimensional linear subspace learned from a single normal image category can be used to detect images from other categories without training a conventional multi-class classifier.

The experiment defines **Sneaker (class 7)** as the normal category. PCA is fitted only on normal training images. At inference time, each image is projected onto the learned principal subspace and reconstructed. The mean squared reconstruction error is used as a continuous anomaly score: images with larger errors are considered less consistent with the learned normal structure.

The workflow covers the mathematical formulation of PCA, two numerical implementations, model selection, threshold calibration, quantitative evaluation, class-wise analysis, and comparison with a simple baseline.

### Experimental setup

| Component | Configuration |
|---|---|
| Dataset | Fashion-MNIST |
| Image representation | 28 × 28 grayscale; 784 flattened features |
| Normal category | Sneaker (label 7) |
| Anomaly categories | The other nine Fashion-MNIST classes |
| Learning paradigm | One-class, reconstruction-based anomaly detection |
| PCA implementations | Covariance eigendecomposition and SVD |
| Anomaly score | Per-image mean squared reconstruction error |
| Selected number of components | 100 |
| Threshold | 95th percentile of normal calibration errors |
| Random seed | 42 |

---

## Project Visualizations

The figures below are generated from the executed notebook and illustrate the dataset, PCA representation, model-selection process, and evaluation results.

### 1. Dataset inspection

**Representative Fashion-MNIST samples**

![Representative Fashion-MNIST samples](reports/figures/fashion_mnist_samples.png)

### 2. PCA representation and reconstruction

**Cumulative explained variance**

![Cumulative explained variance](reports/figures/explained_variance.png)

**Original and PCA-reconstructed images**

![PCA reconstruction examples](reports/figures/pca_reconstruction.png)

### 3. Model selection and anomaly scoring

**Validation performance across candidate component counts**

![Component selection](reports/figures/component_selection.png)

**Reconstruction-error distributions**

![Reconstruction error distributions](reports/figures/reconstruction_error_distribution.png)

### 4. Evaluation

**Validation ROC curve**

![Validation ROC curve](reports/figures/validation_roc_curve.png)

**Final test confusion matrix**

![Final test confusion matrix](reports/figures/test_confusion_matrix.png)

**Anomaly detection rate by Fashion-MNIST category**

![Class-wise anomaly detection rate](reports/figures/classwise_detection_rate.png)

### 5. Comparative analysis

**PCA versus the mean-distance baseline**

![Baseline comparison](reports/figures/baseline_comparison.png)

**Precision–recall operating points across thresholds**

![Precision-recall trade-off](reports/figures/precision_recall_tradeoff.png)

---

## Installation and Execution

### Requirements

- Python 3.10 or later
- pip
- JupyterLab or Jupyter Notebook

### 1. Clone the repository

```bash
git clone https://github.com/AradCharon/fashion-mnist-pca-anomaly-detection.git
cd fashion-mnist-pca-anomaly-detection
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\\Scripts\\activate
```

On macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU-enabled PyTorch installations, install the build that matches your CUDA environment by following the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

### 4. Launch the notebook

```bash
jupyter lab
```

Open `FashionMNIST_PCA_Based_Anomaly_Detection.ipynb` and run the cells in order.

The notebook downloads Fashion-MNIST automatically through `torchvision` and stores the dataset in the local `data/` directory. The dataset is intentionally excluded from version control; the generated project figures are included under `reports/figures/`.

## Dataset and Experimental Protocol

Fashion-MNIST consists of 70,000 grayscale images across ten balanced clothing categories. Each image has a spatial resolution of 28 × 28 pixels and is represented as a 784-dimensional vector after flattening and scaling pixel intensities to the range [0, 1].

The official training split provides 6,000 Sneaker images. These normal observations are partitioned into a PCA fitting subset and an independent calibration subset. The official test split is stratified into validation and final-test partitions.

| Partition | Total samples | Normal | Anomaly | Purpose |
|---|---:|---:|---:|---|
| PCA fitting | 4,800 | 4,800 | 0 | Estimate the normal PCA subspace |
| Threshold calibration | 1,200 | 1,200 | 0 | Calibrate the decision threshold |
| Validation | 5,000 | 500 | 4,500 | Select the number of components |
| Final test | 5,000 | 500 | 4,500 | Final evaluation |

The PCA model is never fitted on anomaly examples. The threshold is calibrated exclusively from normal observations. Validation data is used to select the component count, while the final test partition is held out from those selection steps.

**Reproducibility:** Python, NumPy, and PyTorch random seeds are initialized to `42`; the data splits use `random_state=42`.

> **Evaluation protocol note:** The official Fashion-MNIST test split is divided into validation and final-test subsets in this experiment. The final-test subset is independent of component selection and threshold calibration, but it is not the entire untouched official test set.

---

## Methodology

### 1. Principal Component Analysis

Let the normal fitting matrix be \(X \in \mathbb{R}^{n \times d}\), where \(n\) is the number of fitting observations and \(d=784\) is the number of pixel features.

The feature-wise mean is subtracted to obtain the centered matrix:

\[
X_c = X - \mu
\]

PCA identifies orthogonal directions that explain the largest variance in the centered normal observations. In the covariance formulation, the sample covariance matrix is:

\[
C = \frac{1}{n-1}X_c^\top X_c
\]

Its eigenvectors are the principal directions, ordered by descending eigenvalue.

For \(k\) selected components, let \(W_k\) contain the first \(k\) principal directions. An observation is projected into the reduced-dimensional representation and reconstructed as:

\[
Z = X_c W_k
\]

\[
\hat X = ZW_k^\top + \mu
\]

### 2. Anomaly score

The anomaly score is the per-observation mean squared reconstruction error:

\[
E(x_i)=\frac{1}{d}\sum_{j=1}^{d}
(x_{ij}-\hat{x}_{ij})^2
\]

A low error indicates that the observation is well represented by the subspace learned from normal Sneaker images. A high error indicates a greater deviation from that learned structure.

The threshold-based decision rule is:

\[
\hat y(x)=
\begin{cases}
0 & E(x)\leq \tau\\
1 & E(x)>\tau
\end{cases}
\]

where 0 denotes normal and 1 denotes anomaly.

### 3. PCA implementations

Two formulations are implemented and compared:

- **Covariance eigendecomposition:** computes the covariance matrix and obtains its eigenvalues and eigenvectors.
- **Singular Value Decomposition (SVD):** decomposes the centered data matrix as \(X_c=U\Sigma V^\top\); the right singular vectors provide the principal directions.

The eigenvalues of the covariance matrix are related to the singular values by:

\[
\lambda_i=\frac{\sigma_i^2}{n-1}
\]

The implementations agree numerically: the relative eigenvalue error for the top 50 components is \(2.771\times10^{-15}\), the mean absolute component alignment is 1.000, and the minimum alignment is 1.000.

### 4. Explained variance

The cumulative explained-variance analysis gives the following dimensionality requirements:

| Cumulative variance target | Components required |
|---|---:|
| 90% | 79 |
| 95% | 139 |

Explained variance describes how much of the variance in the normal fitting data is retained. It is informative for dimensionality reduction, but the component count for anomaly detection is selected separately using validation performance.

### 5. Component selection

The notebook evaluates the following candidate values:

`[5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500]`

The selected configuration is the candidate with the highest validation ROC-AUC.

| Metric | Result |
|---|---:|
| Selected components | **100** |
| Validation ROC-AUC | **0.9866** |
| Validation Average Precision | **0.9985** |

### 6. Threshold calibration

The anomaly threshold is set to the 95th percentile of reconstruction errors on the 1,200 normal calibration observations:

\[
\tau=Q_{0.95}(E_{\mathrm{normal}})
\]

| Calibration quantity | Result |
|---|---:|
| Calibration observations | 1,200 |
| Percentile | 95th |
| Threshold | **0.00696773** |
| Empirical calibration false-positive rate | **5.0%** |

This calibration targets a 5% false-positive rate on the normal calibration sample. It does not guarantee the same false-positive rate on unseen data.

---

## Results

### Final test performance

The selected model is evaluated on the independent 5,000-image final-test partition.

| Metric | Result |
|---|---:|
| ROC-AUC | **0.9872** |
| Average Precision | **0.9986** |
| Anomaly precision | **0.9976** |
| Anomaly recall | **0.9216** |
| Anomaly F1-score | **0.9581** |
| Accuracy | **0.9274** |

ROC-AUC and Average Precision evaluate the ranking quality of the continuous anomaly scores. Precision, recall, F1-score, and accuracy are calculated after applying the calibrated threshold.

The high anomaly precision indicates that images flagged as anomalous are rarely normal Sneakers in this test partition. The lower anomaly recall shows that some anomalous images are still assigned scores below the threshold.

### Confusion matrix

With anomaly treated as the positive class, the final test confusion matrix is:

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 490 | 10 |
| Anomaly | 353 | 4,147 |

- **True negatives:** 490
- **False positives:** 10
- **False negatives:** 353
- **True positives:** 4,147

The model correctly accepts 490 of the 500 normal images and detects 4,147 of the 4,500 anomalous images.

### Class-wise detection

Detection performance varies across anomaly categories. The observed detection rates are:

| Fashion-MNIST category | Detected as anomaly |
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

Sandal and Ankle boot are the most difficult anomaly categories in this experiment. Their visual structures are more similar to Sneakers than those of most other categories, resulting in greater overlap with the normal reconstruction-error distribution.

### Baseline comparison

The PCA reconstruction score is compared with a simple baseline based on the root mean squared pixel distance from the normal-class mean image.

| Method | Validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| Mean-distance baseline | 0.9790 | 0.9833 |
| PCA reconstruction (100 components) | **0.9866** | **0.9872** |

The absolute test ROC-AUC improvement is approximately **0.0039**. This indicates a modest but measurable improvement in anomaly ranking over the mean-distance baseline on this split.

---

## Implementation Workflow

The Jupyter Notebook is organized as a reproducible sequence of experiments:

1. **Environment setup:** import dependencies and initialize random seeds.
2. **Dataset loading and inspection:** load Fashion-MNIST, inspect labels, and visualize representative samples.
3. **Data partitioning:** separate normal fitting, normal calibration, validation, and final-test observations.
4. **PCA implementation:** calculate principal directions using covariance eigendecomposition and SVD.
5. **Numerical verification:** compare eigenvalues and principal directions from both implementations.
6. **Explained-variance analysis:** calculate individual and cumulative explained variance.
7. **Reconstruction and scoring:** project and reconstruct observations and calculate per-image reconstruction errors.
8. **Baseline implementation:** calculate distance from the normal-class mean image.
9. **Model selection:** compare candidate component counts using validation ROC-AUC and Average Precision.
10. **Threshold calibration:** estimate the 95th-percentile threshold from normal calibration errors.
11. **Final evaluation:** report ranking metrics, threshold-based metrics, and the confusion matrix.
12. **Diagnostic analysis:** inspect class-wise detection rates and misclassified examples.
13. **Comparative analysis:** compare PCA with the mean-distance baseline and examine the precision–recall operating points.

---

## Technologies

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

## Repository Structure

```text
fashion-mnist-pca-anomaly-detection/
│
├── FashionMNIST_PCA_Based_Anomaly_Detection.ipynb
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
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Limitations and Future Work

### Limitations

- **Single normal category:** the experiment models only the Sneaker category; results may differ for other choices of normal class.
- **Linear subspace assumption:** PCA captures linear structure and may not represent more complex image manifolds.
- **Visual similarity:** anomalies that resemble Sneakers can receive relatively low reconstruction errors and remain undetected.
- **Threshold dependence:** changing the calibration percentile changes the trade-off between false positives and false negatives.
- **Dataset scope:** Fashion-MNIST is a relatively simple benchmark; these results should not be interpreted as evidence of performance on more complex real-world imagery.
- **Evaluation protocol:** validation and final testing are derived from the official test split. A stricter benchmark could reserve the complete official test set for one final evaluation and conduct model selection using only training-derived data.

### Potential extensions

- Compare PCA with Kernel PCA and other nonlinear representations.
- Implement autoencoder-based anomaly detection.
- Evaluate alternative normal categories.
- Compare additional anomaly scoring functions.
- Study threshold calibration under different target false-positive rates.
- Perform sensitivity analysis over component count and calibration percentile.
- Compare against methods such as One-Class SVM and Isolation Forest.

These are proposed extensions and are not part of the current implementation.

---

## Conclusion

This project presents an interpretable one-class anomaly detection pipeline based on PCA reconstruction error. By fitting the principal subspace exclusively on normal Sneaker images, the method identifies observations that are poorly represented by the learned normal structure.

The selected model uses 100 principal components and a threshold calibrated at the 95th percentile of normal reconstruction errors. On the held-out test partition, it achieves a ROC-AUC of 0.9872, Average Precision of 0.9986, and anomaly F1-score of 0.9581. It also outperforms the implemented mean-distance baseline in test ROC-AUC.

The results demonstrate the usefulness of PCA as a mathematically transparent baseline for reconstruction-based anomaly detection, while also showing how visual similarity between normal and anomalous categories can limit threshold-based detection.

---

## Author

**Arad Shafiee**  
B.Sc. Student in Mathematics and Applications | Computer Science

**Academic interests:** Artificial Intelligence, Machine Learning, Data Mining, Algorithms, and Software Engineering.

- GitHub: [@AradCharon](https://github.com/AradCharon)

## License

This project is distributed under the MIT License. See the `LICENSE` file for details.

The Fashion-MNIST dataset is provided separately and remains subject to its own terms of use.
