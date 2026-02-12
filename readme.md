# 🏎️ F1 Performance Analytics – ML Competition Project

## 📌 Overview
This project was built as part of a competitive machine learning challenge focused on Formula 1 race data.  
The objective was to build **three separate predictive models** using the same dataset but different target variables.

The project emphasizes **clean preprocessing pipelines, proper train-test handling, and leakage-free modeling**.

---

## 🧠 Problem Statement

Using historical F1 race data, we:

- Performed deep structural inspection of the dataset
- Cleaned and optimized features
- Engineered robust preprocessing pipelines
- Built multiple regression models

---

## 🔧 Data Preprocessing Pipeline

A structured and leakage-safe preprocessing workflow was implemented:

### 1️⃣ Dropped Useless Columns
Removed non-informative and redundant features.

### 2️⃣ Missing Value Handling
- `SimpleImputer (median)` for numeric features
- `SimpleImputer (most_frequent)` for categorical features

### 3️⃣ Logical Inconsistencies Fix
Corrected unrealistic or invalid race statistics.

### 4️⃣ Power Transformation
Applied **Yeo-Johnson transformation** to reduce skewness.

### 5️⃣ Outlier Detection & Capping
Used **IQR method**:
- Outliers were capped (not removed)
- Capping thresholds learned only from training data

### 6️⃣ Feature Scaling
Applied `StandardScaler` after transformation and outlier handling.

### 7️⃣ Categorical Encoding
Used `OneHotEncoder(handle_unknown='ignore')`

---

## 🏗️ Pipeline Architecture

```python
PowerTransform → Outlier Capping → Scaling
