# 🏠 CaliEstate AI — California House Price Prediction

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://project-house-price-prediction.streamlit.app)

> **Live App:** https://project-house-price-prediction.streamlit.app

An end-to-end Machine Learning project and production-ready **Streamlit** web application for **California House Price Prediction**, built on the classic 1990 U.S. Census California Housing dataset (`20,640` block groups). It combines **Regression**, **Classification**, and **Unsupervised Clustering** inside an architectural glassmorphism UI with Dark & Light themes.

---

## ✨ Key Highlights

- **Price Valuation (Regression):** Compares 6 algorithms (*Gradient Boosting*, *Random Forest*, *Decision Tree*, *Linear*, *Ridge*, and *Lasso*). **Gradient Boosting Regressor** achieves **R² = 0.8400** and **RMSE ≈ $45,785**.
- **Market Tiering (Classification):** Categorizes properties into balanced **Low**, **Medium**, and **High** tertiles across 4 classifiers (*Gradient Boosting*, *Random Forest*, *Logistic Regression*, *KNN*). **Gradient Boosting Classifier** achieves **83.3% accuracy** and **0.833 weighted F1**.
- **Market Segmentation (Clustering):** Groups California block groups into **5 distinct real-estate segments** using **K-Means (K = 5)** on standardized location & property features with interactive geospatial and 2D PCA visualizations.
- **Self-Healing ML Pipeline:** Automatically loads exported `.joblib` artifacts from `models/`, and seamlessly retrains & caches them via `@st.cache_resource` if any artifact is missing or mismatched.
- **Architectural Glassmorphism UI:** Full-width top navigation bar, 5 one-click California city presets, custom color-coded sliders, counterfactual feature impact breakdown, interactive Carto maps, and instant **Dark / Light Mode** switching.

---

## 📁 Project Structure

```text
House-Price-Prediction/
├── House_Price_Prediction.ipynb   # End-to-end EDA, Regression, Classification & Clustering notebook
├── app.py                         # Production Streamlit web application (CaliEstate AI)
├── requirements.txt               # Clean dependencies for local & Streamlit Cloud deployment
├── README.md                      # Project documentation
└── models/                        # Exported ML artifacts (.joblib)
    ├── reg_scaler.joblib
    ├── best_reg_model.joblib
    ├── cls_scaler.joblib
    ├── best_cls_model.joblib
    ├── cluster_scaler.joblib
    ├── kmeans_model.joblib
    └── metadata.joblib
```

---

## 🧠 Machine Learning Pipeline

1. **Dataset:** `sklearn.datasets.fetch_california_housing(as_frame=True)` (`20,640` rows, 8 numerical features, target `MedHouseVal` in `$100,000`s).
2. **Outlier Capping (Winsorization):** Caps extreme anomalies in `AveRooms`, `AveBedrms`, `AveOccup`, and `Population` at their **99th percentile** thresholds.
3. **Domain Feature Engineering (`add_engineered_features`):**
   - `BedroomsRatio = AveBedrms / (AveRooms + 1e-5)`
   - `RoomsPerPerson = AveRooms / (AveOccup + 1e-5)`
   - `DistToSF = sqrt((Latitude - 37.7749)^2 + (Longitude + 122.4194)^2)`
   - `DistToLA = sqrt((Latitude - 34.0522)^2 + (Longitude + 118.2437)^2)`
4. **Leakage-Free Scaling:** `StandardScaler` is fitted strictly on the 80% training split before transforming test/inference inputs.

### 📊 Benchmark Summary

| Task | Best Model | Key Metrics |
| :--- | :--- | :--- |
| **Regression** | `GradientBoostingRegressor` | **R²:** `0.8400` · **RMSE:** `0.4578` (~$45,785) · **MAE:** `0.3004` (~$30,041) |
| **Classification** | `GradientBoostingClassifier` | **Accuracy:** `83.26%` · **Weighted F1:** `0.8333` |
| **Clustering** | `KMeans (K = 5)` | **Silhouette:** `0.2421` · **Davies-Bouldin:** `1.3989` |

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/AhmedShaban0/House-Price-Prediction.git
cd House-Price-Prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```

---

## 📚 References

- Pace, R. Kelley and Ronald Barry, *Sparse Spatial Autoregressions*, Statistics and Probability Letters, 33 (1997) 291–297.
- [Scikit-learn California Housing Dataset Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
