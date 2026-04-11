# Credit-Card-Default-Prediction-
# 💳 Credit Card Default Prediction (End-to-End ML Pipeline)

## 📌 Overview

This project implements a **production-ready machine learning pipeline** to predict the probability of credit card default using customer financial and behavioral data.

It covers the full ML lifecycle—from **data preprocessing and feature engineering** to **model training, evaluation, and persistence**—with a modular and scalable codebase.

---

## 🚀 Key Highlights

* Designed and implemented a **production-grade ML pipeline** for credit default prediction on imbalanced financial data

* Addressed **class imbalance using SMOTE**, improving minority class (default) detection and reducing false negatives

* Performed robust **data preprocessing and feature engineering**:

  * Missing value handling
  * Outlier detection using IQR
  * Feature scaling and transformation

* Trained and benchmarked multiple models:

  * Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost

* Achieved **~0.78 ROC-AUC with XGBoost**, outperforming other models in ranking defaulters vs non-defaulters

* Prioritized **recall and ROC-AUC over accuracy** to align with business risk (minimizing missed defaulters)

* Built a **modular and scalable codebase** (`src/` architecture) with clear separation of data, training, and evaluation layers

* Delivered a **production-ready design** with reusable components and pipeline orchestration (`main.py`)

---

## 🏗️ Project Structure

```
credit-card-default-prediction/
│
├── data/
│   ├── raw/                # Original dataset
│   ├── processed/          # Cleaned data
│
├── notebooks/
│   └── EDA_and_modeling.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
│
├── models/
│   └── model.pkl           # Saved trained model
│
├── reports/
│   └── model_performance.md
│
├── requirements.txt
├── README.md
├── .gitignore
└── main.py
```

---

## ⚙️ Tech Stack

* **Programming:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn
* **ML Models:** Random Forest, Logistic Regression, XGBoost, CatBoost
* **Visualization:** Matplotlib, Seaborn
* **Version Control:** Git, GitHub

---

## 🔄 ML Pipeline Workflow

1. **Data Ingestion**

   * Load raw financial dataset

2. **Data Preprocessing**

   * Handle missing values
   * Detect and remove outliers (IQR method)
   * Encode categorical variables

3. **Feature Engineering**

   * Feature scaling using StandardScaler
   * Feature selection (if applicable)

4. **Handling Imbalanced Data**

   * Applied **SMOTE** to balance classes

5. **Model Training**

   * Trained multiple models and compared performance

6. **Model Evaluation**

   * Metrics: Accuracy, Precision, Recall, F1-score

7. **Model Saving**

   * Serialized trained model using `joblib`

---

## 📊 Results

## 📊 Model Performance (Advanced Evaluation)

Models were evaluated using ROC-AUC to handle class imbalance:

- XGBoost achieved the highest ROC-AUC of **0.779**
- LightGBM closely followed with **0.776**
- Random Forest showed strong performance at **0.758**
- Logistic Regression and MLP underperformed (~0.708)

📌 Key Insight:
Tree-based ensemble methods significantly outperform linear and neural models for structured financial data.

📌 Business Impact:
Model selection prioritized **high recall and strong ranking ability (ROC-AUC)** to minimize false negatives (missed defaulters), which are critical in financial risk assessment.

---

## ▶️ How to Run the Project

### 1. Clone Repository

```bash
git clone https://github.com/your-username/credit-card-default-prediction.git
cd credit-card-default-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Pipeline

```bash
python main.py
```

---

## 📦 Requirements

Example:

```
pandas
numpy
scikit-learn
xgboost
catboost
imbalanced-learn
joblib
```

---

## 📈 Future Improvements

* Deploy model using **Flask / FastAPI**
* Add **Docker containerization**
* Implement **CI/CD pipeline**
* Hyperparameter tuning using **Optuna**
* Add **model monitoring & drift detection**

---

## 🤝 Contribution

Contributions are welcome. Feel free to fork the repo and submit a pull request.

---

## 📬 Contact

For queries or collaboration:

* LinkedIn: [Your Profile]
* Email: [your-email@example.com](mailto:your-email@example.com)

---

## ⭐ If you found this useful

Give this repo a star ⭐ — it helps visibility!
