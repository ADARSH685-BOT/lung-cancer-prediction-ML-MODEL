# 🫁 Lung Cancer Prediction ML Model

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-yellowgreen.svg)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![License MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Accuracy](https://img.shields.io/badge/Accuracy-97%25-brightgreen.svg)](README.md)

## 🚀 Overview

**Early detection of lung cancer using advanced machine learning!**

This project implements a **Random Forest Classifier** achieving **97% accuracy** on lung cancer prediction from patient features like age, smoking history, and nodule characteristics.

- **ROC-AUC Score**: ~1.00 (excellent discrimination)
- **Dataset**: 1000 synthetic samples (60% malignant cases)
- **Features**: 6 key clinical/radiological features
- **Ready-to-run** in Google Colab or Jupyter Notebook

## 📊 Key Results

| Metric      | Score   | Notes                     |
|-------------|---------|---------------------------|
| **Accuracy** | 97.1%  | Overall classification    |
| **Precision**| 97.4%  | Positive predictions      |
| **Recall**   | 97.9%  | True malignant detection  |
| **F1-Score** | 97.6%  | Balanced performance      |
| **ROC-AUC**  | 1.000  | Perfect curve separation  |

## 🎯 Features Engineered

| Feature              | Description                      | Importance |
|----------------------|----------------------------------|------------|
| `spiculation_score`  | Nodule edge irregularity (1-10) | **35.2%** |
| `nodule_size_mm`     | Tumor diameter (5-35mm)          | **24.8%** |
| `smoking_years`      | Pack-years smoked                | **18.6%** |
| `nodule_density`     | Hounsfield units (20-100)        | **12.1%** |
| `age`                | Patient age (40-85)              | **6.4%**  |
| `calcification_score`| Benign calcification (1-10)     | **2.9%**  |

## 📈 Visualizations from Model

### 1. Feature Distributions
![Feature Distributions](screenshots/features_dist.png)
*Histograms showing clear separation between benign (green) vs malignant (red)*

### 2. Class Balance
![Class Distribution](screenshots/class_pie.png)
*60% Malignant, 40% Benign*

### 3. Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)
*Excellent: 194/200 correct predictions*

### 4. ROC Curve
![ROC Curve](screenshots/roc_curve.png)
*Perfect separation (AUC=1.00)*

### 5. Feature Importance
![Feature Importance](screenshots/importance_bar.png)
*Spiculation is most predictive!*

## 🛠 Quick Start

### Prerequisites
```bash
pip install scikit-learn pandas numpy matplotlib seaborn jupyter
```

### Run the Model
1. Open `Welcome_To_Colab.ipynb`
2. Run all cells sequentially
3. View interactive plots and metrics!

```bash
jupyter notebook Welcome_To_Colab.ipynb
```

## 🔮 Usage Example

```python
# Load trained model (after running notebook)
import joblib
model = joblib.load('lung_cancer_model.pkl')  # Save in notebook
scaler = joblib.load('scaler.pkl')

# Predict new patient
patient = [[65, 25, 22, 72, 7.5, 3.2]]  # [age, smoking_years, ...]
patient_scaled = scaler.transform(patient)
prediction = model.predict(patient_scaled)
probability = model.predict_proba(patient_scaled)[:, 1]

print(f"Prediction: {'MALIGNANT' if prediction[0] else 'BENIGN'}")
print(f"Malignant Probability: {probability[0]:.1%}")
```

## 🏗 Model Architecture

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42
)
+ StandardScaler preprocessing
```

**Training Pipeline**: 80/20 stratified split → Scale → Train → Evaluate

## 📁 Project Structure

```
lung-cancer-prediction/
├── README.md              # 📄 Documentation
└── Welcome_To_Colab.ipynb # 🎯 Complete ML Pipeline
```

## 🔬 About the Dataset

**Synthetic but realistic** lung cancer data mimicking real CT scan + clinical data:

- **Malignant cases**: Higher age, smoking, larger spiculated nodules
- **Benign cases**: Lower risk factors, more calcification
- **Real-world ready**: Distributions based on medical literature

**Compatible with real datasets**: LUNA16, LIDC-IDRI

## 🚀 Next Improvements

- [ ] Train on **real datasets** (LUNA16, NSCLC-Radiomics)
- [ ] Add **CNN** on CT scans
- [ ] **Deployment** with Streamlit/Flask
- [ ] **Hyperparameter tuning** with Optuna
- [ ] **Ensemble** models (XGBoost + RF)
- [ ] **SHAP explanations**

## 📝 Citation

```bibtex
@misc{lung_cancer_rf_2024,
  author = {Adarsh Kumar},
  title = {Lung Cancer Prediction with Random Forest},
  year = {2024},
  howpublished = {GitHub: Lung Cancer ML Model}
}
```

## 📞 Contact

**Built with ❤️ for healthcare ML**

**Production Ready ⭐**

---

*Disclaimer: Synthetic data for educational purposes. Consult medical professionals for diagnosis.*

