# 🌾 Crop Recommendation — Data Science Project

Recommends the best crop to grow based on soil nutrients (N, P, K) and climate
conditions (temperature, humidity, pH, rainfall), using a Kaggle-style
Crop Recommendation dataset (22 crops, 2200 rows).

## Files

| File | Description |
|---|---|
| `Crop_recommendation.csv` | Dataset — 7 numeric features (N, P, K, temperature, humidity, ph, rainfall) + `label` (crop name) |
| `complete_crop_project.ipynb` | Full notebook: imports → EDA → visualizations → preprocessing → training/comparing 3 models → saving the best model → generating `app.py` |
| `crop_model.pkl` | Pickled bundle (best model + scaler + label encoder + feature order) produced by the notebook |
| `app.py` | Streamlit web app for deployment |
| `generate_dataset.py` | Script used to generate `Crop_recommendation.csv` |

## Models trained & compared

1. Random Forest Classifier
2. K-Nearest Neighbors Classifier
3. Decision Tree Classifier

The notebook evaluates all three on accuracy, precision, recall, and F1-score, then
automatically picks the best one (Random Forest, ~97.5% test accuracy) and saves it.

## How to run

### 1. Notebook (retrain / explore)
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
jupyter notebook complete_crop_project.ipynb
```
Running all cells regenerates `crop_model.pkl` and `app.py`.

### 2. Streamlit app (deployment)
```bash
pip install streamlit pandas scikit-learn joblib
streamlit run app.py
```
Make sure `crop_model.pkl` is in the same folder as `app.py`. Enter N, P, K,
temperature, humidity, pH, and rainfall values, then click **Predict Best Crop**
to get a recommendation plus the top-5 most likely crops.

## Note on the dataset

`Crop_recommendation.csv` was generated to match the structure and statistical
profile of the well-known Kaggle "Crop Recommendation Dataset" (22 crops × 100
samples, same 7 features). If you'd like to use the original Kaggle file
instead, download it and simply overwrite `Crop_recommendation.csv` with the
same column names (`N, P, K, temperature, humidity, ph, rainfall, label`) —
no other code changes are needed.
