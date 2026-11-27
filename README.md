# Machine Learning Assignment 2 – Adult Census Income Classification
**Course:** Machine Learning  
**Student ID:** 2026CT05152

---

## 1. Problem Statement

The objective of this project is to build and evaluate machine learning classification models to predict whether an individual's annual income exceeds **$50,000** based on demographic and employment-related attributes from the Adult Census Income dataset.

This is a binary classification problem:

- `<=50K` is encoded as `0`.
- `>50K` is encoded as `1`.

Five classification algorithms are trained and evaluated on the same dataset. Their performance is compared using Accuracy, AUC, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).

## 2. Dataset Description

**Dataset:** Adult Census Income (Adult)  
**Source:** [UCI Machine Learning Repository – Adult](https://archive.ics.uci.edu/dataset/2/adult)  
**Input file used:** `adult.csv`

The dataset contains demographic and employment-related information, including age, work class, education, marital status, occupation, relationship, race, sex, capital gain, capital loss, hours worked per week, and native country.

| Dataset property | Description |
|---|---|
| Original number of records | 32,561 |
| Number of attributes | 14 features + 1 target |
| Target variable | `income` |
| Classification type | Binary classification |
| Classes | `<=50K` and `>50K` |
| Records after duplicate removal | 32,537 |
| Features used for modelling | 14 |

### Target class distribution

| Income class | Encoded value | Records |
|---|---:|---:|
| `<=50K` | 0 | 24,698 |
| `>50K` | 1 | 7,839 |

The target distribution is approximately **75.91%** for `<=50K` and **24.09%** for `>50K`, indicating class imbalance. Stratified splitting was therefore used to preserve the class proportions in the training and testing sets.

## 3. GitHub Repository Link

**Repository:** [https://github.com/2026ct05152/ML-Assignment-2-Adult-Income-Classification](https://github.com/2026ct05152/ML-Assignment-2-Adult-Income-Classification)

## 4. Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the dataset and assigned descriptive column names.
2. Treated `?` as a missing-value marker.
3. Identified missing values in `workclass`, `occupation`, and `native-country`.
4. Removed duplicate records. The dataset contained 24 duplicate rows, leaving 32,537 records.
5. Cleaned and encoded the target variable:
   - `<=50K` → `0`
   - `>50K` → `1`
6. Separated the 14 input features from the `income` target.
7. Split the data into training and testing sets using an 80:20 ratio, `random_state=42`, and stratification.
8. Identified six numerical features and eight categorical features.
9. Built preprocessing pipelines:
   - **Numerical features:** median imputation followed by standard scaling.
   - **Categorical features:** most-frequent imputation followed by one-hot encoding with `handle_unknown="ignore"`.
10. Used a `ColumnTransformer` to apply the appropriate transformations to each feature type.

The preprocessing transformer was fitted only on the training data and then applied to the test data to avoid data leakage.

| Split | Records | Processed features |
|---|---:|---:|
| Training set | 26,029 | 105 |
| Testing set | 6,508 | 105 |

## 5. Models Used and Evaluation

The following five models were implemented using the same preprocessed training and testing data:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier (Ensemble)

### Model configurations

| Model | Configuration |
|---|---|
| Logistic Regression | `max_iter=1000`, `random_state=42` |
| Decision Tree | `random_state=42` |
| KNN | `n_neighbors=5` |
| Gaussian Naive Bayes | Default `GaussianNB()` configuration |
| Random Forest | `n_estimators=200`, `random_state=42`, `n_jobs=-1` |

### Evaluation metrics

- **Accuracy:** Proportion of total predictions that are correct.
- **AUC:** Area under the ROC curve; measures the model's ability to distinguish between the two classes.
- **Precision:** Proportion of positive predictions that are actually positive.
- **Recall:** Proportion of actual positive cases correctly identified.
- **F1 Score:** Harmonic mean of precision and recall.
- **MCC:** Matthews Correlation Coefficient; a balanced measure that considers all four confusion-matrix outcomes.

### Model comparison

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8569 | **0.9099** | 0.7437 | 0.6199 | 0.6762 | 0.5893 |
| Decision Tree | 0.8207 | 0.7539 | 0.6286 | 0.6250 | 0.6268 | 0.5088 |
| KNN | 0.8379 | 0.8653 | 0.6778 | 0.6237 | 0.6496 | 0.5452 |
| Gaussian Naive Bayes | 0.5361 | 0.7492 | 0.3369 | **0.9560** | 0.4983 | 0.3300 |
| Random Forest (Ensemble) | **0.8619** | 0.9092 | **0.7451** | 0.6486 | **0.6935** | **0.6073** |

*Values are reported from the executed assignment notebook and rounded to four decimal places.*

### Graphical representation

The following visualizations compare the performance of all five classification models. Both graph files are available in the repository's `Graphs/` directory.

#### Comparison of classification metrics

![Comparison of Classification Models](Graphs/metric_comparison.png)

#### ROC curve comparison

![ROC Curve Comparison of Five ML Models](Graphs/roc_comparison.png)

### Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Achieved a strong AUC of 0.9099, the highest among the evaluated models. It also produced good accuracy and precision. |
| Decision Tree | Produced an accuracy of 0.8207. Its AUC, F1 Score, and MCC were lower than those of Logistic Regression and Random Forest in this experiment. |
| KNN | Achieved moderate performance, with an accuracy of 0.8379 and an AUC of 0.8653. |
| Gaussian Naive Bayes | Achieved the highest recall of 0.9560, but its precision was 0.3369 and accuracy was 0.5361, indicating many false-positive predictions. |
| Random Forest (Ensemble) | Achieved the highest accuracy, precision, F1 Score, and MCC, providing the strongest overall balance across the evaluated metrics. |

### Overall Winner

**Random Forest Classifier** is the overall best-performing model in this experiment. It achieved the highest accuracy (0.8619), precision (0.7451), F1 Score (0.6935), and MCC (0.6073). Logistic Regression achieved a marginally higher AUC (0.9099 compared with 0.9092 for Random Forest), while Gaussian Naive Bayes achieved the highest recall (0.9560). Considering the combined results, Random Forest provides the best overall balance.

## 6. Repository Structure

```text
ML-Assignment-2-Adult-Income-Classification/
- README.md
- requirements.txt
- MLAssignment_2_2026CT05152.ipynb
- test_data.csv
- model_comparison.csv
- model/
  - Logistic_Regression.py
  - Decision_Tree.py
  - KNN.py
  - Naive_Bayes.py
  - Random_Forest.py
  - Logistic_Regression.pkl
  - Decision_Tree.pkl
  - KNN.pkl
  - Naive_Bayes.pkl
  - Random_Forest.pkl
  - preprocessor.pkl
- Graphs/
  - metric_comparison.png
  - roc_comparison.png
- Screenshots/
  - virtual_lab_dataset_inspection.jpeg
  - virtual_lab_roc_comparison.jpeg
```

## 7. Execution Instructions

1. Clone or download the GitHub repository.
2. Install the required Python packages using `pip install -r requirements.txt`.
3. Place the `adult.csv` dataset in the location expected by the notebook.
4. Open `MLAssignment_2_2026CT05152.ipynb` in Jupyter Notebook or Google Colab.
5. Run all notebook cells in sequence.
6. The notebook performs data preprocessing, trains the five classifiers, evaluates their performance, generates visualizations, and saves the model artifacts.

The saved `.pkl` classifier files can be loaded with `joblib`. The fitted preprocessing object is saved separately as `model/preprocessor.pkl`; raw input data must be transformed with this preprocessor before being passed to the classifiers.

## 8. Requirements

The project uses the following Python libraries:

```text
numpy
pandas
scikit-learn
matplotlib
seaborn
joblib
```

## 9. BITS Virtual Lab Execution Screenshots

The following screenshots show the assignment notebook being executed in the BITS Virtual Lab environment.

### Dataset inspection

![BITS Virtual Lab – Dataset inspection](Screenshots/virtual_lab_dataset_inspection.jpeg)

### ROC curve comparison

![BITS Virtual Lab – ROC curve comparison](Screenshots/virtual_lab_roc_comparison.jpeg)
