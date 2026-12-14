import os
import re
import math
import joblib
import sklearn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    silhouette_score,
    davies_bouldin_score,
)

# ---------------------------------------------------------------------------
# Page Configuration (MUST be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CaliEstate AI — House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def render_html(html_str: str):
    """Strip leading indentation and blank lines so Streamlit never parses HTML/SVG as code blocks."""
    cleaned = re.sub(r"^\s+", "", html_str, flags=re.MULTILINE)
    cleaned = re.sub(r"\n+", "\n", cleaned).strip()
    st.markdown(cleaned, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants & Presets
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
REQUIRED_ARTIFACTS = [
    "reg_scaler.joblib",
    "best_reg_model.joblib",
    "cls_scaler.joblib",
    "best_cls_model.joblib",
    "cluster_scaler.joblib",
    "kmeans_model.joblib",
    "metadata.joblib",
]

CA_MEDIAN_PRICE = 206855  # Dataset mean/reference benchmark ($206,855)

CITY_PRESETS = {
    "San Francisco Bay": {
        "MedInc": 8.32,
        "HouseAge": 38.0,
        "AveRooms": 6.45,
        "AveBedrms": 1.06,
        "Population": 920.0,
        "AveOccup": 2.42,
        "Latitude": 37.78,
        "Longitude": -122.42,
    },
    "Los Angeles Coast": {
        "MedInc": 6.85,
        "HouseAge": 34.0,
        "AveRooms": 5.90,
        "AveBedrms": 1.08,
        "Population": 1350.0,
        "AveOccup": 2.68,
        "Latitude": 34.02,
        "Longitude": -118.49,
    },
    "San Diego": {
        "MedInc": 5.40,
        "HouseAge": 24.0,
        "AveRooms": 5.85,
        "AveBedrms": 1.05,
        "Population": 1480.0,
        "AveOccup": 2.75,
        "Latitude": 32.72,
        "Longitude": -117.16,
    },
    "Sacramento": {
        "MedInc": 3.85,
        "HouseAge": 26.0,
        "AveRooms": 5.45,
        "AveBedrms": 1.07,
        "Population": 1280.0,
        "AveOccup": 2.72,
        "Latitude": 38.58,
        "Longitude": -121.49,
    },
    "Central Valley": {
        "MedInc": 2.55,
        "HouseAge": 29.0,
        "AveRooms": 4.95,
        "AveBedrms": 1.09,
        "Population": 1650.0,
        "AveOccup": 3.35,
        "Latitude": 36.74,
        "Longitude": -119.79,
    },
}

MAJOR_HUBS = [
    {"name": "San Francisco", "lat": 37.7749, "lon": -122.4194},
    {"name": "Sacramento", "lat": 38.5816, "lon": -121.4944},
    {"name": "Los Angeles", "lat": 34.0522, "lon": -118.2437},
    {"name": "San Diego", "lat": 32.7157, "lon": -117.1611},
]

CLUSTER_COLORS = ["#10B981", "#38BDF8", "#F59E0B", "#6366F1", "#EC4899"]


# ---------------------------------------------------------------------------
# Feature Engineering (Exact Match with House_Price_Prediction.ipynb)
# ---------------------------------------------------------------------------
def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["BedroomsRatio"] = data["AveBedrms"] / (data["AveRooms"] + 1e-5)
    data["RoomsPerPerson"] = data["AveRooms"] / (data["AveOccup"] + 1e-5)
    data["DistToSF"] = np.sqrt(
        (data["Latitude"] - 37.7749) ** 2 + (data["Longitude"] + 122.4194) ** 2
    )
    data["DistToLA"] = np.sqrt(
        (data["Latitude"] - 34.0522) ** 2 + (data["Longitude"] + 118.2437) ** 2
    )
    return data


def _describe_cluster(row: pd.Series) -> tuple[str, str]:
    """Generate a domain-accurate title & description from cluster centroid stats."""
    inc = row["MedInc"]
    age = row["HouseAge"]
    lat = row["Latitude"]
    occ = row["AveOccup"]
    val = row["MedHouseVal"]

    if inc >= 5.5 or val >= 2.8:
        return (
            "Affluent Coastal & Estate Enclaves",
            "High-income suburban and coastal districts with spacious multi-room homes and premium valuations.",
        )
    if occ >= 3.5 or val <= 1.55:
        return (
            "Dense Urban Value Corridors",
            "Higher-occupancy urban and inland blocks with compact floorplans and accessible entry prices.",
        )
    if lat >= 36.5 and age <= 25:
        return (
            "Northern California Growth Suburbs",
            "Newer Northern California and Bay-adjacent suburban tracts with generous room counts.",
        )
    if lat >= 36.5 and age > 25:
        return (
            "Established Bay & NorCal Neighborhoods",
            "Mature Northern California residential blocks featuring classic housing stock and moderate density.",
        )
    return (
        "Southern California Metro Core",
        "Mid-tier Southern California metro neighborhoods balancing coastal access, age, and household size.",
    )


# ---------------------------------------------------------------------------
# Self-Healing Training & Artifact Loader (@st.cache_resource)
# ---------------------------------------------------------------------------
def _artifacts_complete() -> bool:
    if not os.path.isdir(MODELS_DIR):
        return False
    return all(os.path.isfile(os.path.join(MODELS_DIR, f)) for f in REQUIRED_ARTIFACTS)


def train_and_save_all_artifacts() -> dict:
    """Fetch California Housing dataset, run full notebook pipeline, save .joblib files."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    california = fetch_california_housing(as_frame=True)
    df = california.frame.copy()

    # 1. Outlier Capping (99th percentile Winsorization)
    df_clean = df.copy()
    outlier_cols = ["AveRooms", "AveBedrms", "AveOccup", "Population"]
    caps = {}
    for col in outlier_cols:
        upper_cap = float(df_clean[col].quantile(0.99))
        caps[col] = upper_cap
        df_clean[col] = np.clip(df_clean[col], a_min=None, a_max=upper_cap)

    # 2. Feature Engineering
    df_fe = add_engineered_features(df_clean)

    # 3. Regression Pipeline
    X = df_fe.drop(columns=["MedHouseVal"])
    y = df_fe["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg_scaler = StandardScaler()
    X_train_sc = reg_scaler.fit_transform(X_train)
    X_test_sc = reg_scaler.transform(X_test)

    reg_models = {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=20, random_state=42, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0, random_state=42),
        "Lasso Regression": Lasso(alpha=0.01, random_state=42),
    }

    reg_results = []
    trained_reg = {}
    for name, model in reg_models.items():
        model.fit(X_train_sc, y_train)
        pred = model.predict(X_test_sc)
        mae = float(mean_absolute_error(y_test, pred))
        mse = float(mean_squared_error(y_test, pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, pred))
        trained_reg[name] = model
        reg_results.append(
            {"Model": name, "MAE": mae, "MSE": mse, "RMSE": rmse, "R2 Score": r2}
        )

    reg_results.sort(key=lambda r: r["R2 Score"], reverse=True)
    best_reg_name = reg_results[0]["Model"]
    best_reg_model = trained_reg[best_reg_name]
    best_reg_rmse = reg_results[0]["RMSE"]
    best_reg_r2 = reg_results[0]["R2 Score"]

    # Ablation Study: Removing MedInc (GBR + Ridge)
    X_tr_no_inc = X_train.drop(columns=["MedInc"])
    X_te_no_inc = X_test.drop(columns=["MedInc"])
    sc_abl = StandardScaler()
    X_tr_no_inc_sc = sc_abl.fit_transform(X_tr_no_inc)
    X_te_no_inc_sc = sc_abl.transform(X_te_no_inc)

    abl_gbr = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42
    )
    abl_gbr.fit(X_tr_no_inc_sc, y_train)
    abl_gbr_pred = abl_gbr.predict(X_te_no_inc_sc)
    abl_gbr_r2 = float(r2_score(y_test, abl_gbr_pred))
    abl_gbr_rmse = float(np.sqrt(mean_squared_error(y_test, abl_gbr_pred)))

    abl_ridge = Ridge(alpha=10.0, random_state=42)
    abl_ridge.fit(X_tr_no_inc_sc, y_train)
    abl_ridge_pred = abl_ridge.predict(X_te_no_inc_sc)
    ridge_base_r2 = next(r["R2 Score"] for r in reg_results if r["Model"] == "Ridge Regression")
    ridge_base_rmse = next(r["RMSE"] for r in reg_results if r["Model"] == "Ridge Regression")
    abl_ridge_r2 = float(r2_score(y_test, abl_ridge_pred))
    abl_ridge_rmse = float(np.sqrt(mean_squared_error(y_test, abl_ridge_pred)))

    # 4. Classification Pipeline
    price_tiers, bin_edges = pd.qcut(
        df_fe["MedHouseVal"], q=3, labels=["Low", "Medium", "High"], retbins=True
    )
    df_fe["PriceCategory"] = price_tiers

    X_cls = df_fe.drop(columns=["MedHouseVal", "PriceCategory"])
    y_cls = df_fe["PriceCategory"]
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    cls_scaler = StandardScaler()
    X_tr_c_sc = cls_scaler.fit_transform(X_tr_c)
    X_te_c_sc = cls_scaler.transform(X_te_c)

    cls_models = {
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=150, max_depth=20, random_state=42, n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN (k=11)": KNeighborsClassifier(n_neighbors=11, n_jobs=-1),
    }

    labels_order = ["Low", "Medium", "High"]
    cls_results = []
    trained_cls = {}
    confusion_matrices = {}
    for name, clf in cls_models.items():
        clf.fit(X_tr_c_sc, y_tr_c)
        pred_c = clf.predict(X_te_c_sc)
        trained_cls[name] = clf
        cm = confusion_matrix(y_te_c, pred_c, labels=labels_order)
        confusion_matrices[name] = cm.tolist()
        cls_results.append(
            {
                "Model": name,
                "Accuracy": float(accuracy_score(y_te_c, pred_c)),
                "Precision": float(precision_score(y_te_c, pred_c, average="weighted")),
                "Recall": float(recall_score(y_te_c, pred_c, average="weighted")),
                "F1-Score": float(f1_score(y_te_c, pred_c, average="weighted")),
            }
        )

    cls_results.sort(key=lambda r: r["F1-Score"], reverse=True)
    best_cls_name = cls_results[0]["Model"]
    best_cls_model = trained_cls[best_cls_name]

    # 5. Clustering Pipeline
    cluster_features = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveOccup",
        "Latitude",
        "Longitude",
    ]
    X_cluster_raw = df_fe[cluster_features].copy()
    cluster_scaler = StandardScaler()
    X_cluster_sc = cluster_scaler.fit_transform(X_cluster_raw)

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_cluster_sc)
    df_fe["Cluster"] = cluster_labels

    sil_score = float(
        silhouette_score(X_cluster_sc, cluster_labels, sample_size=5000, random_state=42)
    )
    dbi_score = float(davies_bouldin_score(X_cluster_sc, cluster_labels))

    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_cluster_sc)

    cluster_profile_df = (
        df_fe.groupby("Cluster")[cluster_features + ["MedHouseVal"]].mean().round(2)
    )
    cluster_profile_df["Count"] = df_fe["Cluster"].value_counts()

    cluster_profiles = {}
    for cid, row in cluster_profile_df.iterrows():
        title, desc = _describe_cluster(row)
        cluster_profiles[int(cid)] = {
            "id": int(cid),
            "title": title,
            "description": desc,
            "avg_value": float(row["MedHouseVal"]),
            "med_inc": float(row["MedInc"]),
            "house_age": float(row["HouseAge"]),
            "ave_rooms": float(row["AveRooms"]),
            "ave_occup": float(row["AveOccup"]),
            "latitude": float(row["Latitude"]),
            "longitude": float(row["Longitude"]),
            "count": int(row["Count"]),
        }

    # Sample 3,500 stratified points for ultra-fast interactive cluster & EDA maps
    sample_idx = df_fe.sample(n=3500, random_state=42).index
    cluster_sample = pd.DataFrame(
        {
            "Latitude": df_fe.loc[sample_idx, "Latitude"].values,
            "Longitude": df_fe.loc[sample_idx, "Longitude"].values,
            "Cluster": df_fe.loc[sample_idx, "Cluster"].values,
            "MedHouseVal": df_fe.loc[sample_idx, "MedHouseVal"].values,
            "MedInc": df_fe.loc[sample_idx, "MedInc"].values,
            "PC1": pca_coords[sample_idx, 0],
            "PC2": pca_coords[sample_idx, 1],
        }
    ).to_dict(orient="list")

    # EDA statistics & correlations
    corr_series = (
        df_fe.drop(columns=["PriceCategory", "Cluster"])
        .corr(numeric_only=True)["MedHouseVal"]
        .drop("MedHouseVal")
        .sort_values()
    )
    capped_count = int((df["MedHouseVal"] >= 5.0).sum())
    capped_pct = float(capped_count / len(df) * 100.0)
    hist_counts, hist_edges = np.histogram(df["MedHouseVal"], bins=45)

    feature_medians = {col: float(X[col].median()) for col in X.columns}

    metadata = {
        "sklearn_version": sklearn.__version__,
        "feature_columns": list(X.columns),
        "cluster_features": cluster_features,
        "outlier_caps": caps,
        "best_reg_model_name": best_reg_name,
        "best_cls_model_name": best_cls_name,
        "price_tier_bins": [float(b) for b in bin_edges],
        "best_reg_r2": best_reg_r2,
        "best_reg_rmse": best_reg_rmse,
        "reg_comparison": reg_results,
        "cls_comparison": cls_results,
        "confusion_matrices": confusion_matrices,
        "ablation": {
            "gbr_base_r2": best_reg_r2,
            "gbr_no_inc_r2": abl_gbr_r2,
            "gbr_base_rmse": best_reg_rmse,
            "gbr_no_inc_rmse": abl_gbr_rmse,
            "ridge_base_r2": ridge_base_r2,
            "ridge_no_inc_r2": abl_ridge_r2,
            "ridge_base_rmse": ridge_base_rmse,
            "ridge_no_inc_rmse": abl_ridge_rmse,
        },
        "silhouette_score": sil_score,
        "davies_bouldin_index": dbi_score,
        "pca_explained_var": [float(v) for v in pca.explained_variance_ratio_],
        "cluster_profiles": cluster_profiles,
        "cluster_sample": cluster_sample,
        "correlations": {k: float(v) for k, v in corr_series.items()},
        "eda": {
            "total_blocks": int(len(df)),
            "capped_count": capped_count,
            "capped_pct": capped_pct,
            "mean_price": float(df["MedHouseVal"].mean() * 100000),
            "median_price": float(df["MedHouseVal"].median() * 100000),
            "hist_counts": hist_counts.tolist(),
            "hist_edges": hist_edges.tolist(),
        },
        "feature_medians": feature_medians,
        "feature_importances": {
            col: float(imp)
            for col, imp in zip(X.columns, best_reg_model.feature_importances_)
        },
    }

    # Save all 7 required .joblib files
    joblib.dump(reg_scaler, os.path.join(MODELS_DIR, "reg_scaler.joblib"))
    joblib.dump(best_reg_model, os.path.join(MODELS_DIR, "best_reg_model.joblib"))
    joblib.dump(cls_scaler, os.path.join(MODELS_DIR, "cls_scaler.joblib"))
    joblib.dump(best_cls_model, os.path.join(MODELS_DIR, "best_cls_model.joblib"))
    joblib.dump(cluster_scaler, os.path.join(MODELS_DIR, "cluster_scaler.joblib"))
    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans_model.joblib"))
    joblib.dump(metadata, os.path.join(MODELS_DIR, "metadata.joblib"))

    return {
        "reg_scaler": reg_scaler,
        "best_reg_model": best_reg_model,
        "cls_scaler": cls_scaler,
        "best_cls_model": best_cls_model,
        "cluster_scaler": cluster_scaler,
        "kmeans_model": kmeans,
        "metadata": metadata,
    }


def _retrain_inference_models_only(existing_meta: dict) -> dict:
    """Fast self-healing path when sklearn version differs between local & cloud."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    california = fetch_california_housing(as_frame=True)
    df_clean = california.frame.copy()
    for col in ["AveRooms", "AveBedrms", "AveOccup", "Population"]:
        df_clean[col] = np.clip(df_clean[col], a_min=None, a_max=df_clean[col].quantile(0.99))
    df_fe = add_engineered_features(df_clean)

    X = df_fe.drop(columns=["MedHouseVal"])
    y = df_fe["MedHouseVal"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    reg_scaler = StandardScaler()
    X_train_sc = reg_scaler.fit_transform(X_train)
    best_reg_model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42
    ).fit(X_train_sc, y_train)

    price_tiers = pd.qcut(df_fe["MedHouseVal"], q=3, labels=["Low", "Medium", "High"])
    X_tr_c, _, y_tr_c, _ = train_test_split(
        X, price_tiers, test_size=0.2, random_state=42, stratify=price_tiers
    )
    cls_scaler = StandardScaler()
    X_tr_c_sc = cls_scaler.fit_transform(X_tr_c)
    best_cls_model = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42
    ).fit(X_tr_c_sc, y_tr_c)

    cluster_features = existing_meta["cluster_features"]
    cluster_scaler = StandardScaler()
    X_cl_sc = cluster_scaler.fit_transform(df_fe[cluster_features])
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10).fit(X_cl_sc)

    existing_meta["sklearn_version"] = sklearn.__version__
    joblib.dump(reg_scaler, os.path.join(MODELS_DIR, "reg_scaler.joblib"))
    joblib.dump(best_reg_model, os.path.join(MODELS_DIR, "best_reg_model.joblib"))
    joblib.dump(cls_scaler, os.path.join(MODELS_DIR, "cls_scaler.joblib"))
    joblib.dump(best_cls_model, os.path.join(MODELS_DIR, "best_cls_model.joblib"))
    joblib.dump(cluster_scaler, os.path.join(MODELS_DIR, "cluster_scaler.joblib"))
    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans_model.joblib"))
    joblib.dump(existing_meta, os.path.join(MODELS_DIR, "metadata.joblib"))

    return {
        "reg_scaler": reg_scaler,
        "best_reg_model": best_reg_model,
        "cls_scaler": cls_scaler,
        "best_cls_model": best_cls_model,
        "cluster_scaler": cluster_scaler,
        "kmeans_model": kmeans,
        "metadata": existing_meta,
    }


@st.cache_resource(show_spinner="Initializing CaliEstate AI models & spatial index...")
def load_artifacts() -> dict:
    if not _artifacts_complete():
        return train_and_save_all_artifacts()

    try:
        metadata = joblib.load(os.path.join(MODELS_DIR, "metadata.joblib"))
        if "reg_comparison" not in metadata or "cluster_profiles" not in metadata:
            return train_and_save_all_artifacts()
        if metadata.get("sklearn_version") != sklearn.__version__:
            return _retrain_inference_models_only(metadata)

        return {
            "reg_scaler": joblib.load(os.path.join(MODELS_DIR, "reg_scaler.joblib")),
            "best_reg_model": joblib.load(os.path.join(MODELS_DIR, "best_reg_model.joblib")),
            "cls_scaler": joblib.load(os.path.join(MODELS_DIR, "cls_scaler.joblib")),
            "best_cls_model": joblib.load(os.path.join(MODELS_DIR, "best_cls_model.joblib")),
            "cluster_scaler": joblib.load(os.path.join(MODELS_DIR, "cluster_scaler.joblib")),
            "kmeans_model": joblib.load(os.path.join(MODELS_DIR, "kmeans_model.joblib")),
            "metadata": metadata,
        }
    except Exception:
        return train_and_save_all_artifacts()


# ---------------------------------------------------------------------------
# Inference & Counterfactual Feature Impact
# ---------------------------------------------------------------------------
def run_prediction(inputs: dict, artifacts: dict) -> dict:
    meta = artifacts["metadata"]
    caps = meta["outlier_caps"]
    feat_cols = meta["feature_columns"]
    clust_cols = meta["cluster_features"]

    raw_df = pd.DataFrame(
        [
            {
                "MedInc": inputs["MedInc"],
                "HouseAge": inputs["HouseAge"],
                "AveRooms": min(inputs["AveRooms"], caps["AveRooms"]),
                "AveBedrms": min(inputs["AveBedrms"], caps["AveBedrms"]),
                "Population": min(inputs["Population"], caps["Population"]),
                "AveOccup": min(inputs["AveOccup"], caps["AveOccup"]),
                "Latitude": inputs["Latitude"],
                "Longitude": inputs["Longitude"],
            }
        ]
    )
    fe_df = add_engineered_features(raw_df)

    # 1. Regression
    reg_vec = artifacts["reg_scaler"].transform(fe_df[feat_cols])
    pred_100k = float(artifacts["best_reg_model"].predict(reg_vec)[0])
    pred_100k = max(0.15, min(5.00, pred_100k))
    pred_usd = pred_100k * 100000.0

    # 2. Classification
    cls_vec = artifacts["cls_scaler"].transform(fe_df[feat_cols])
    cls_model = artifacts["best_cls_model"]
    pred_tier = str(cls_model.predict(cls_vec)[0])
    probs_arr = cls_model.predict_proba(cls_vec)[0]
    tier_probs = {str(c): float(p) for c, p in zip(cls_model.classes_, probs_arr)}

    # 3. Clustering
    clust_vec = artifacts["cluster_scaler"].transform(fe_df[clust_cols])
    pred_cluster = int(artifacts["kmeans_model"].predict(clust_vec)[0])

    # 4. Counterfactual Feature Impact Breakdown vs CA Median ($206,855)
    medians = meta["feature_medians"]
    base_row = pd.DataFrame([{c: medians[c] for c in feat_cols}])
    groups = {
        "Median Income": ["MedInc"],
        "Coastal Proximity": ["Latitude", "Longitude", "DistToSF", "DistToLA"],
        "Living Space": ["AveRooms", "AveBedrms", "BedroomsRatio", "RoomsPerPerson"],
        "House Age": ["HouseAge"],
        "Neighborhood Density": ["Population", "AveOccup"],
    }

    raw_impacts = {}
    for gname, cols in groups.items():
        cf = fe_df[feat_cols].copy()
        for c in cols:
            cf[c] = base_row[c].values[0]
        cf_pred = float(
            artifacts["best_reg_model"].predict(
                artifacts["reg_scaler"].transform(cf)
            )[0]
        )
        raw_impacts[gname] = (pred_100k - cf_pred) * 100000.0

    # Scale smoothly so impacts align proportionally with delta from CA_MEDIAN_PRICE
    total_delta = pred_usd - CA_MEDIAN_PRICE
    raw_sum = sum(raw_impacts.values())
    if abs(raw_sum) > 1e-3 and abs(total_delta) > 1e-3:
        scale = total_delta / raw_sum
        if 0.35 <= scale <= 2.5:
            impacts = {k: v * scale for k, v in raw_impacts.items()}
        else:
            impacts = raw_impacts
    else:
        impacts = raw_impacts

    return {
        "pred_100k": pred_100k,
        "pred_usd": pred_usd,
        "pred_tier": pred_tier,
        "tier_probs": tier_probs,
        "pred_cluster": pred_cluster,
        "engineered": {
            "BedroomsRatio": float(fe_df["BedroomsRatio"].iloc[0]),
            "RoomsPerPerson": float(fe_df["RoomsPerPerson"].iloc[0]),
            "DistToSF": float(fe_df["DistToSF"].iloc[0]),
            "DistToLA": float(fe_df["DistToLA"].iloc[0]),
        },
        "impacts": impacts,
    }


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state():
    defaults = {
        "theme": "dark",
        "active_tab": "Price Prediction",
        "active_preset": "San Francisco Bay",
        "cluster_filter": "All Clusters",
        "cm_model": "Gradient Boosting Classifier",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    preset = CITY_PRESETS["San Francisco Bay"]
    for k, v in preset.items():
        if f"inp_{k}" not in st.session_state:
            st.session_state[f"inp_{k}"] = float(v)


def apply_preset(city_name: str):
    st.session_state["active_preset"] = city_name
    for k, v in CITY_PRESETS[city_name].items():
        st.session_state[f"inp_{k}"] = float(v)


# ---------------------------------------------------------------------------
# Theme & Atmospheric CSS Injection
# ---------------------------------------------------------------------------
def get_palette(theme: str) -> dict:
    if theme == "light":
        return {
            "bg": "#F8FAFC",
            "bg_grid": "rgba(15, 23, 42, 0.045)",
            "surface": "rgba(255, 255, 255, 0.85)",
            "surface_solid": "#FFFFFF",
            "surface_hover": "rgba(255, 255, 255, 0.96)",
            "border": "rgba(15, 23, 42, 0.09)",
            "border_strong": "rgba(15, 23, 42, 0.16)",
            "text": "#0F172A",
            "text_secondary": "#334155",
            "muted": "#64748B",
            "emerald": "#059669",
            "emerald_soft": "rgba(5, 150, 105, 0.12)",
            "sky": "#0284C7",
            "sky_soft": "rgba(2, 132, 199, 0.12)",
            "amber": "#D97706",
            "amber_soft": "rgba(217, 119, 6, 0.12)",
            "indigo": "#4F46E5",
            "indigo_soft": "rgba(79, 70, 229, 0.12)",
            "rose": "#E11D48",
            "svg_stroke": "rgba(15, 23, 42, 0.06)",
            "glow_1": "rgba(16, 185, 129, 0.09)",
            "glow_2": "rgba(56, 189, 248, 0.10)",
            "glow_3": "rgba(245, 158, 11, 0.07)",
            "shadow": "0 12px 32px rgba(15, 23, 42, 0.06)",
            "map_style": "carto-positron",
            "plotly_template": "plotly_white",
            "plotly_grid": "rgba(15, 23, 42, 0.08)",
            "pill_bg": "rgba(15, 23, 42, 0.045)",
            "pill_active_bg": "#0F172A",
            "pill_active_text": "#FFFFFF",
            "nav_bg": "rgba(255, 255, 255, 0.86)",
        }
    return {
        "bg": "#080C14",
        "bg_grid": "rgba(148, 163, 184, 0.055)",
        "surface": "rgba(15, 23, 42, 0.72)",
        "surface_solid": "#0F172A",
        "surface_hover": "rgba(30, 41, 59, 0.85)",
        "border": "rgba(148, 163, 184, 0.14)",
        "border_strong": "rgba(148, 163, 184, 0.24)",
        "text": "#F1F5F9",
        "text_secondary": "#CBD5E1",
        "muted": "#94A3B8",
        "emerald": "#10B981",
        "emerald_soft": "rgba(16, 185, 129, 0.14)",
        "sky": "#38BDF8",
        "sky_soft": "rgba(56, 189, 248, 0.14)",
        "amber": "#F59E0B",
        "amber_soft": "rgba(245, 158, 11, 0.14)",
        "indigo": "#6366F1",
        "indigo_soft": "rgba(99, 102, 241, 0.15)",
        "rose": "#FB7185",
        "svg_stroke": "rgba(148, 163, 184, 0.065)",
        "glow_1": "rgba(16, 185, 129, 0.13)",
        "glow_2": "rgba(56, 189, 248, 0.12)",
        "glow_3": "rgba(245, 158, 11, 0.08)",
        "shadow": "0 18px 42px rgba(0, 0, 0, 0.42)",
        "map_style": "carto-darkmatter",
        "plotly_template": "plotly_dark",
        "plotly_grid": "rgba(148, 163, 184, 0.12)",
        "pill_bg": "rgba(148, 163, 184, 0.08)",
        "pill_active_bg": "linear-gradient(135deg, #10B981 0%, #0EA5E9 100%)",
        "pill_active_text": "#041016",
        "nav_bg": "rgba(11, 17, 30, 0.80)",
    }


def inject_css_and_atmosphere(p: dict):
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {{
        --bg: {p["bg"]};
        --surface: {p["surface"]};
        --border: {p["border"]};
        --text: {p["text"]};
        --muted: {p["muted"]};
        --emerald: {p["emerald"]};
        --sky: {p["sky"]};
        --amber: {p["amber"]};
        --indigo: {p["indigo"]};
    }}

    /* Hide default Streamlit chrome completely */
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    footer,
    #MainMenu {{
        display: none !important;
        visibility: hidden !important;
    }}

    html, body, [data-testid="stAppViewContainer"], .stApp {{
        background-color: {p["bg"]} !important;
        color: {p["text"]} !important;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    /* Subtle architectural blueprint grid + ambient radial glows */
    [data-testid="stAppViewContainer"] {{
        background-image:
            radial-gradient(ellipse 55% 42% at 10% 8%, {p["glow_1"]} 0%, transparent 65%),
            radial-gradient(ellipse 50% 40% at 90% 10%, {p["glow_2"]} 0%, transparent 65%),
            radial-gradient(ellipse 45% 38% at 85% 92%, {p["glow_3"]} 0%, transparent 65%),
            linear-gradient({p["bg_grid"]} 1px, transparent 1px),
            linear-gradient(90deg, {p["bg_grid"]} 1px, transparent 1px) !important;
        background-size: 100% 100%, 100% 100%, 100% 100%, 48px 48px, 48px 48px !important;
        background-attachment: fixed !important;
    }}

    .block-container {{
        max-width: 1420px !important;
        padding-top: 1.15rem !important;
        padding-bottom: 3rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        position: relative;
        z-index: 2;
    }}

    /* Floating architectural SVG watermarks */
    .arch-watermarks {{
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }}
    .arch-wm {{
        position: absolute;
        color: {p["svg_stroke"]};
    }}
    .arch-wm-villa {{ top: 90px; left: -24px; width: 320px; }}
    .arch-wm-bridge {{ top: 75px; right: -20px; width: 360px; }}
    .arch-wm-key {{ bottom: 24px; left: 18px; width: 250px; }}
    .arch-wm-compass {{ bottom: 20px; right: 24px; width: 230px; }}

    /* Typography helpers */
    .mono {{
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums;
    }}

    /* Top Navigation Bar */
    .topbar-shell {{
        background: {p["nav_bg"]};
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid {p["border"]};
        border-radius: 20px;
        padding: 0.65rem 1.15rem;
        margin-bottom: 1.25rem;
        box-shadow: {p["shadow"]};
    }}
    .brand-wrap {{
        display: flex;
        align-items: center;
        gap: 0.72rem;
    }}
    .brand-icon {{
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: linear-gradient(135deg, #10B981 0%, #0EA5E9 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.30);
        flex-shrink: 0;
    }}
    .brand-title {{
        font-size: 1.08rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {p["text"]};
        line-height: 1.1;
    }}
    .brand-sub {{
        font-size: 0.72rem;
        color: {p["muted"]};
        font-weight: 500;
        margin-top: 1px;
    }}
    .status-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.42rem 0.78rem;
        border-radius: 999px;
        background: {p["emerald_soft"]};
        border: 1px solid rgba(16, 185, 129, 0.32);
        color: {p["emerald"]};
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        white-space: nowrap;
    }}
    .status-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: {p["emerald"]};
        box-shadow: 0 0 8px {p["emerald"]};
        display: inline-block;
    }}

    /* Frosted Glass Cards */
    .glass-card {{
        background: {p["surface"]};
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid {p["border"]};
        border-radius: 24px;
        padding: 1.4rem 1.5rem;
        box-shadow: {p["shadow"]};
        margin-bottom: 1.1rem;
    }}

    .hero-card {{
        position: relative;
        background: {p["surface"]};
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-radius: 24px;
        padding: 1.65rem 1.8rem;
        box-shadow: {p["shadow"]};
        margin-bottom: 1.1rem;
        border: 1.5px solid transparent;
        background-clip: padding-box;
    }}
    .hero-card::before {{
        content: "";
        position: absolute;
        inset: -1.5px;
        border-radius: 25px;
        padding: 1.5px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.65) 0%, rgba(56, 189, 248, 0.55) 55%, rgba(99, 102, 241, 0.35) 100%);
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
    }}

    .card-heading {{
        font-size: 0.95rem;
        font-weight: 700;
        color: {p["text"]};
        margin-bottom: 0.25rem;
        letter-spacing: -0.01em;
    }}
    .card-sub {{
        font-size: 0.80rem;
        color: {p["muted"]};
        margin-bottom: 0.9rem;
    }}

    /* Hero Valuation Typography */
    .hero-price {{
        font-family: 'JetBrains Mono', monospace;
        font-size: clamp(2.3rem, 3.8vw, 3.25rem);
        font-weight: 700;
        letter-spacing: -0.03em;
        color: {p["text"]};
        line-height: 1.08;
        margin: 0.35rem 0 0.65rem 0;
    }}
    .badge-row {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.55rem;
        margin-bottom: 1.1rem;
    }}
    .pill-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.30rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }}
    .pill-emerald {{ background: {p["emerald_soft"]}; color: {p["emerald"]}; border: 1px solid rgba(16,185,129,0.28); }}
    .pill-sky {{ background: {p["sky_soft"]}; color: {p["sky"]}; border: 1px solid rgba(56,189,248,0.28); }}
    .pill-amber {{ background: {p["amber_soft"]}; color: {p["amber"]}; border: 1px solid rgba(245,158,11,0.30); }}
    .pill-indigo {{ background: {p["indigo_soft"]}; color: {p["indigo"]}; border: 1px solid rgba(99,102,241,0.30); }}
    .pill-rose {{ background: rgba(244,63,94,0.13); color: {p["rose"]}; border: 1px solid rgba(244,63,94,0.28); }}

    /* Engineered feature mini pills */
    .eng-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.65rem;
        padding-top: 0.95rem;
        border-top: 1px solid {p["border"]};
    }}
    .eng-pill {{
        background: {p["pill_bg"]};
        border: 1px solid {p["border"]};
        border-radius: 14px;
        padding: 0.55rem 0.72rem;
    }}
    .eng-label {{
        font-size: 0.70rem;
        color: {p["muted"]};
        font-weight: 600;
        margin-bottom: 0.18rem;
    }}
    .eng-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.90rem;
        font-weight: 700;
        color: {p["text"]};
    }}

    /* Classification Probability Bars */
    .prob-row {{
        margin-bottom: 0.72rem;
    }}
    .prob-header {{
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        margin-bottom: 0.28rem;
        color: {p["text_secondary"]};
        font-weight: 600;
    }}
    .prob-track {{
        width: 100%;
        height: 8px;
        border-radius: 999px;
        background: {p["pill_bg"]};
        overflow: hidden;
    }}
    .prob-fill {{
        height: 100%;
        border-radius: 999px;
        transition: width 0.45s cubic-bezier(0.22, 1, 0.36, 1);
    }}

    /* Slider Header Labels + Value Pills */
    .slider-meta {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 0.35rem;
        margin-bottom: -0.35rem;
    }}
    .slider-name {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {p["text_secondary"]};
    }}
    .slider-val-pill {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.16rem 0.56rem;
        border-radius: 999px;
    }}
    .slider-hints {{
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.67rem;
        color: {p["muted"]};
        margin-top: -0.45rem;
        margin-bottom: 0.45rem;
    }}

    /* Hide native slider label & min/max ticks to use our clean architectural header */
    [data-testid="stSlider"] > label {{
        display: none !important;
    }}
    [data-testid="stSliderTickBar"] {{
        display: none !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] {{
        padding-top: 0.45rem !important;
        padding-bottom: 0.35rem !important;
    }}

    /* Global Emerald slider styling (replaces Streamlit default red) + glowing ring thumb */
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {{
        background: {p["bg"]} !important;
        border: 3px solid #10B981 !important;
        box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.24), 0 3px 8px rgba(0, 0, 0, 0.32) !important;
        width: 19px !important;
        height: 19px !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]:hover {{
        transform: scale(1.16);
        box-shadow: 0 0 0 6px rgba(16, 185, 129, 0.34), 0 4px 12px rgba(0, 0, 0, 0.42) !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div {{
        background-color: {p["pill_bg"]} !important;
        height: 6px !important;
        border-radius: 999px !important;
    }}
    [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child {{
        background: linear-gradient(90deg, #059669, #10B981) !important;
        height: 6px !important;
        border-radius: 999px !important;
    }}
    [data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
        color: {p["emerald"]} !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.72rem !important;
    }}

    /* Category-colored slider overrides via adjacent sibling :has() */
    div[data-testid="stElementContainer"]:has(.slider-sky) + div[data-testid="stElementContainer"] [data-baseweb="slider"] div[role="slider"],
    div.element-container:has(.slider-sky) + div.element-container [data-baseweb="slider"] div[role="slider"] {{
        border-color: #0EA5E9 !important;
        box-shadow: 0 0 0 4px rgba(14, 165, 233, 0.24), 0 3px 8px rgba(0, 0, 0, 0.32) !important;
    }}
    div[data-testid="stElementContainer"]:has(.slider-sky) + div[data-testid="stElementContainer"] [data-baseweb="slider"] > div > div > div:first-child,
    div.element-container:has(.slider-sky) + div.element-container [data-baseweb="slider"] > div > div > div:first-child {{
        background: linear-gradient(90deg, #0284C7, #38BDF8) !important;
    }}
    div[data-testid="stElementContainer"]:has(.slider-sky) + div[data-testid="stElementContainer"] [data-testid="stSliderThumbValue"] {{
        color: #38BDF8 !important;
    }}

    div[data-testid="stElementContainer"]:has(.slider-amber) + div[data-testid="stElementContainer"] [data-baseweb="slider"] div[role="slider"],
    div.element-container:has(.slider-amber) + div.element-container [data-baseweb="slider"] div[role="slider"] {{
        border-color: #F59E0B !important;
        box-shadow: 0 0 0 4px rgba(245, 158, 11, 0.24), 0 3px 8px rgba(0, 0, 0, 0.32) !important;
    }}
    div[data-testid="stElementContainer"]:has(.slider-amber) + div[data-testid="stElementContainer"] [data-baseweb="slider"] > div > div > div:first-child,
    div.element-container:has(.slider-amber) + div.element-container [data-baseweb="slider"] > div > div > div:first-child {{
        background: linear-gradient(90deg, #D97706, #F59E0B) !important;
    }}
    div[data-testid="stElementContainer"]:has(.slider-amber) + div[data-testid="stElementContainer"] [data-testid="stSliderThumbValue"] {{
        color: #F59E0B !important;
    }}

    div[data-testid="stElementContainer"]:has(.slider-indigo) + div[data-testid="stElementContainer"] [data-baseweb="slider"] div[role="slider"],
    div.element-container:has(.slider-indigo) + div.element-container [data-baseweb="slider"] div[role="slider"] {{
        border-color: #6366F1 !important;
        box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.26), 0 3px 8px rgba(0, 0, 0, 0.32) !important;
    }}
    div[data-testid="stElementContainer"]:has(.slider-indigo) + div[data-testid="stElementContainer"] [data-baseweb="slider"] > div > div > div:first-child,
    div.element-container:has(.slider-indigo) + div.element-container [data-baseweb="slider"] > div > div > div:first-child {{
        background: linear-gradient(90deg, #4F46E5, #818CF8) !important;
    }}
    div[data-testid="stElementContainer"]:has(.slider-indigo) + div[data-testid="stElementContainer"] [data-testid="stSliderThumbValue"] {{
        color: #818CF8 !important;
    }}

    /* Streamlit Buttons — refined pill & CTA styling */
    div.stButton > button {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 600 !important;
        border-radius: 12px !important;
        border: 1px solid {p["border"]} !important;
        background: {p["pill_bg"]} !important;
        color: {p["text_secondary"]} !important;
        padding: 0.44rem 0.9rem !important;
        font-size: 0.82rem !important;
        transition: all 0.18s ease !important;
    }}
    div.stButton > button:hover {{
        border-color: {p["border_strong"]} !important;
        background: {p["surface_hover"]} !important;
        color: {p["text"]} !important;
    }}
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #10B981 0%, #0EA5E9 100%) !important;
        color: #041016 !important;
        border: none !important;
        font-weight: 700 !important;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.28) !important;
    }}
    div.stButton > button[kind="primary"]:hover {{
        filter: brightness(1.06);
        box-shadow: 0 10px 28px rgba(14, 165, 233, 0.34) !important;
    }}

    /* Styled Glass Data Table */
    .glass-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
    }}
    .glass-table th {{
        text-align: left;
        padding: 0.68rem 0.8rem;
        color: {p["muted"]};
        font-weight: 600;
        border-bottom: 1px solid {p["border"]};
        font-size: 0.76rem;
    }}
    .glass-table td {{
        padding: 0.72rem 0.8rem;
        border-bottom: 1px solid {p["border"]};
        color: {p["text_secondary"]};
    }}
    .glass-table tr.best-row td {{
        background: {p["emerald_soft"]};
        color: {p["text"]};
        font-weight: 600;
    }}
    .glass-table td.num, .glass-table th.num {{
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
    }}

    /* KPI / Metric cards */
    .kpi-card {{
        background: {p["surface"]};
        backdrop-filter: blur(16px);
        border: 1px solid {p["border"]};
        border-radius: 20px;
        padding: 1.2rem 1.35rem;
        box-shadow: {p["shadow"]};
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.78rem;
        color: {p["muted"]};
        font-weight: 600;
        margin-bottom: 0.3rem;
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.55rem;
        font-weight: 700;
        color: {p["text"]};
        letter-spacing: -0.02em;
    }}
    .kpi-note {{
        font-size: 0.76rem;
        color: {p["muted"]};
        margin-top: 0.25rem;
    }}

    /* Cluster Profile Cards */
    .cluster-card {{
        background: {p["surface"]};
        backdrop-filter: blur(16px);
        border: 1px solid {p["border"]};
        border-radius: 20px;
        padding: 1.1rem 1.2rem;
        box-shadow: {p["shadow"]};
        height: 100%;
    }}
    .cluster-card-active {{
        border-color: {p["emerald"]};
        box-shadow: 0 0 0 1px {p["emerald"]}, {p["shadow"]};
    }}

    /* Ablation Callout */
    .ablation-callout {{
        background: linear-gradient(135deg, {p["amber_soft"]} 0%, {p["surface"]} 68%);
        border: 1px solid rgba(245, 158, 11, 0.34);
        border-radius: 22px;
        padding: 1.35rem 1.6rem;
        margin-top: 0.8rem;
    }}

    /* Selectbox styling */
    [data-testid="stSelectbox"] label {{
        color: {p["muted"]} !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
    }}

    @media (max-width: 900px) {{
        .eng-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        .block-container {{ padding-left: 1rem !important; padding-right: 1rem !important; }}
    }}
    </style>

    <div class="arch-watermarks" aria-hidden="true">
        <!-- 1. Modern Coastal Villa Wireframe -->
        <svg class="arch-wm arch-wm-villa" viewBox="0 0 320 200" fill="none" stroke="currentColor" stroke-width="1.2">
            <path d="M24 165 L296 165" />
            <path d="M44 165 L44 92 L162 42 L276 92 L276 165" />
            <path d="M92 165 L92 108 L228 108 L228 165" />
            <rect x="112" y="122" width="44" height="43" />
            <rect x="172" y="122" width="38" height="24" />
            <path d="M162 42 L162 108 M44 92 L276 92" stroke-dasharray="4 4" />
            <circle cx="248" cy="54" r="18" stroke-dasharray="3 3" />
        </svg>

        <!-- 2. Golden Gate Bridge Silhouette -->
        <svg class="arch-wm arch-wm-bridge" viewBox="0 0 380 180" fill="none" stroke="currentColor" stroke-width="1.2">
            <path d="M10 135 L370 135" />
            <path d="M108 155 L108 32 M122 155 L122 32 M108 55 L122 55 M108 85 L122 85 M108 112 L122 112" />
            <path d="M258 155 L258 32 M272 155 L272 32 M258 55 L272 55 M258 85 L272 85 M258 112 L272 112" />
            <path d="M10 112 Q60 112 115 36 Q190 135 265 36 Q320 112 370 112" />
            <path d="M145 78 L145 135 M168 102 L168 135 M190 110 L190 135 M212 102 L212 135 M235 78 L235 135" stroke-dasharray="2 3" />
        </svg>

        <!-- 3. Real Estate Key + Rising Price Line -->
        <svg class="arch-wm arch-wm-key" viewBox="0 0 260 160" fill="none" stroke="currentColor" stroke-width="1.3">
            <circle cx="62" cy="96" r="26" />
            <circle cx="62" cy="96" r="10" />
            <path d="M88 96 L186 96 L186 112 M162 96 L162 110" />
            <path d="M24 142 L78 124 L126 106 L174 68 L232 34" stroke-dasharray="4 3" />
            <path d="M222 34 L232 34 L232 44" />
        </svg>

        <!-- 4. Architectural Location Compass -->
        <svg class="arch-wm arch-wm-compass" viewBox="0 0 220 220" fill="none" stroke="currentColor" stroke-width="1.2">
            <circle cx="110" cy="110" r="82" stroke-dasharray="5 5" />
            <circle cx="110" cy="110" r="54" />
            <path d="M110 18 L122 98 L202 110 L122 122 L110 202 L98 122 L18 110 L98 98 Z" />
            <circle cx="110" cy="110" r="6" />
        </svg>
    </div>
    """
    render_html(css)


# ---------------------------------------------------------------------------
# Top Navigation Bar
# ---------------------------------------------------------------------------
def render_topbar(meta: dict, p: dict):
    r2_val = meta["best_reg_r2"]
    is_dark = st.session_state["theme"] == "dark"

    with st.container():
        c_brand, c_nav, c_right = st.columns([2.4, 5.2, 2.4], vertical_alignment="center")

        with c_brand:
            render_html(
                """
                <div class="brand-wrap">
                    <div class="brand-icon">
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#041016" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M3 10.5L12 3l9 7.5"></path>
                            <path d="M5 9.5V20a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9.5"></path>
                            <path d="M9 21V13h6v8"></path>
                        </svg>
                    </div>
                    <div>
                        <div class="brand-title">CaliEstate AI</div>
                        <div class="brand-sub">California Valuation Engine</div>
                    </div>
                </div>
                """
            )

        with c_nav:
            tabs = [
                "Price Prediction",
                "Model Benchmarks",
                "Property Clusters",
                "Data Explorer (EDA)",
            ]
            t_cols = st.columns(len(tabs), gap="small")
            for idx, tab_name in enumerate(tabs):
                is_active = st.session_state["active_tab"] == tab_name
                with t_cols[idx]:
                    if st.button(
                        tab_name,
                        key=f"nav_{tab_name}",
                        type="primary" if is_active else "secondary",
                        width="stretch",
                    ):
                        st.session_state["active_tab"] = tab_name
                        st.rerun()

        with c_right:
            r1, r2 = st.columns([1.35, 1.0], vertical_alignment="center")
            with r1:
                render_html(
                    f"""
                    <div style="display:flex; justify-content:flex-end;">
                        <span class="status-badge">
                            <span class="status-dot"></span>
                            GBR · R² {r2_val:.2f}
                        </span>
                    </div>
                    """
                )
            with r2:
                toggle_label = "☀️ Light" if is_dark else "🌙 Dark"
                if st.button(toggle_label, key="theme_toggle", width="stretch"):
                    st.session_state["theme"] = "light" if is_dark else "dark"
                    st.rerun()

    render_html(
        f'<div style="height:1px; background:{p["border"]}; margin: 0.45rem 0 1.15rem 0;"></div>'
    )


# ---------------------------------------------------------------------------
# Styled Slider Helper
# ---------------------------------------------------------------------------
def render_styled_slider(
    label: str,
    state_key: str,
    min_val: float,
    max_val: float,
    step: float,
    fmt_fn,
    color_class: str,
    pill_bg: str,
    pill_color: str,
    min_hint: str,
    max_hint: str,
):
    current_val = float(st.session_state[state_key])
    render_html(
        f"""
        <div class="slider-meta {color_class}">
            <span class="slider-name">{label}</span>
            <span class="slider-val-pill" style="background:{pill_bg}; color:{pill_color};">{fmt_fn(current_val)}</span>
        </div>
        """
    )
    val = st.slider(
        label=label,
        min_value=min_val,
        max_value=max_val,
        step=step,
        key=state_key,
        label_visibility="collapsed",
    )
    render_html(
        f"""
        <div class="slider-hints">
            <span>{min_hint}</span>
            <span>{max_hint}</span>
        </div>
        """
    )
    return val


# ---------------------------------------------------------------------------
# Page 1: Price Prediction
# ---------------------------------------------------------------------------
def render_prediction_page(artifacts: dict, p: dict):
    meta = artifacts["metadata"]

    # Top Quick City Preset Pills
    render_html(
        f'<div style="font-size:0.78rem; color:{p["muted"]}; font-weight:600; margin-bottom:0.45rem;">Quick California Market Presets</div>'
    )
    p_cols = st.columns(len(CITY_PRESETS), gap="small")
    for idx, city in enumerate(CITY_PRESETS.keys()):
        is_sel = st.session_state.get("active_preset") == city
        with p_cols[idx]:
            if st.button(
                city,
                key=f"preset_{city}",
                type="primary" if is_sel else "secondary",
                width="stretch",
            ):
                apply_preset(city)
                st.rerun()

    render_html('<div style="height:0.65rem;"></div>')

    # 2-Column Layout (5 : 7 ratio)
    col_left, col_right = st.columns([5, 7], gap="large")

    with col_left:
        render_html(
            f"""
            <div class="glass-card" style="padding-bottom:0.8rem; margin-bottom:0.65rem;">
                <div class="card-heading">Property & Location Inputs</div>
                <div class="card-sub" style="margin-bottom:0;">Adjust census-block attributes or pick a preset above.</div>
            </div>
            """
        )

        # Group 1: Income & Age (Emerald)
        med_inc = render_styled_slider(
            "Median Income (MedInc)",
            "inp_MedInc",
            0.5,
            15.0,
            0.05,
            lambda v: f"${v * 10:,.1f}k / yr",
            "slider-emerald",
            p["emerald_soft"],
            p["emerald"],
            "$5k",
            "$150k",
        )
        house_age = render_styled_slider(
            "Median House Age (HouseAge)",
            "inp_HouseAge",
            1.0,
            52.0,
            1.0,
            lambda v: f"{int(v)} yrs",
            "slider-emerald",
            p["emerald_soft"],
            p["emerald"],
            "1 yr",
            "52 yrs",
        )

        # Group 2: Rooms & Bedrooms (Sky)
        ave_rooms = render_styled_slider(
            "Average Rooms (AveRooms)",
            "inp_AveRooms",
            1.5,
            10.35,
            0.05,
            lambda v: f"{v:.2f} rooms",
            "slider-sky",
            p["sky_soft"],
            p["sky"],
            "1.5",
            "10.35 (99th cap)",
        )
        ave_bedrms = render_styled_slider(
            "Average Bedrooms (AveBedrms)",
            "inp_AveBedrms",
            0.5,
            2.12,
            0.02,
            lambda v: f"{v:.2f} beds",
            "slider-sky",
            p["sky_soft"],
            p["sky"],
            "0.5",
            "2.12 (99th cap)",
        )

        # Group 3: Population & Occupancy (Amber)
        population = render_styled_slider(
            "Block Population (Population)",
            "inp_Population",
            50.0,
            5800.0,
            25.0,
            lambda v: f"{int(v):,} ppl",
            "slider-amber",
            p["amber_soft"],
            p["amber"],
            "50",
            "5,800 (99th cap)",
        )
        ave_occup = render_styled_slider(
            "Average Occupancy (AveOccup)",
            "inp_AveOccup",
            1.0,
            5.39,
            0.05,
            lambda v: f"{v:.2f} / home",
            "slider-amber",
            p["amber_soft"],
            p["amber"],
            "1.0",
            "5.39 (99th cap)",
        )

        # Group 4: Coordinates (Indigo)
        latitude = render_styled_slider(
            "Latitude (North–South)",
            "inp_Latitude",
            32.54,
            41.95,
            0.01,
            lambda v: f"{v:.2f}° N",
            "slider-indigo",
            p["indigo_soft"],
            p["indigo"],
            "32.54° (San Diego)",
            "41.95° (OR Border)",
        )
        longitude = render_styled_slider(
            "Longitude (West–East)",
            "inp_Longitude",
            -124.35,
            -114.31,
            0.01,
            lambda v: f"{v:.2f}° W",
            "slider-indigo",
            p["indigo_soft"],
            p["indigo"],
            "-124.35° (Coast)",
            "-114.31° (NV/AZ)",
        )

        render_html('<div style="height:0.35rem;"></div>')
        st.button(
            "⚡ Predict House Value",
            key="cta_predict",
            type="primary",
            width="stretch",
        )

    # Run Live Inference
    current_inputs = {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude,
    }
    res = run_prediction(current_inputs, artifacts)

    pred_usd = res["pred_usd"]
    pred_100k = res["pred_100k"]
    rmse_usd = meta["best_reg_rmse"] * 100000.0
    delta_pct = (pred_usd - CA_MEDIAN_PRICE) / CA_MEDIAN_PRICE * 100.0
    delta_sign = "+" if delta_pct >= 0 else ""
    delta_cls = "pill-emerald" if delta_pct >= 0 else "pill-rose"
    cap_badge_html = (
        '<span class="pill-badge pill-amber">⚠ $500k+ Census Cap Region</span>'
        if pred_100k >= 4.88
        else ""
    )

    eng = res["engineered"]
    tier = res["pred_tier"]
    tier_probs = res["tier_probs"]
    bins = meta["price_tier_bins"]
    b_low = int(round(bins[1] * 100))
    b_high = int(round(bins[2] * 100))

    cluster_id = res["pred_cluster"]
    cluster_info = meta["cluster_profiles"][cluster_id]

    with col_right:
        # Hero Valuation Card
        render_html(
            f"""
            <div class="hero-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <span style="font-size:0.84rem; font-weight:700; color:{p["muted"]};">Estimated Property Valuation</span>
                    <span class="mono" style="font-size:0.75rem; color:{p["muted"]};">{latitude:.2f}°N, {longitude:.2f}°W</span>
                </div>
                <div class="hero-price">${pred_usd:,.0f}</div>
                <div class="badge-row">
                    <span class="pill-badge {delta_cls}">{delta_sign}{delta_pct:.1f}% vs. CA Median ($206,855)</span>
                    <span class="pill-badge pill-sky">±${rmse_usd:,.0f} RMSE Band</span>
                    {cap_badge_html}
                </div>
                <div class="eng-grid">
                    <div class="eng-pill">
                        <div class="eng-label">BedroomsRatio</div>
                        <div class="eng-val">{eng["BedroomsRatio"]:.3f}</div>
                    </div>
                    <div class="eng-pill">
                        <div class="eng-label">RoomsPerPerson</div>
                        <div class="eng-val">{eng["RoomsPerPerson"]:.2f}</div>
                    </div>
                    <div class="eng-pill">
                        <div class="eng-label">DistToSF</div>
                        <div class="eng-val">{eng["DistToSF"]:.2f}°</div>
                    </div>
                    <div class="eng-pill">
                        <div class="eng-label">DistToLA</div>
                        <div class="eng-val">{eng["DistToLA"]:.2f}°</div>
                    </div>
                </div>
            </div>
            """
        )

        # Two Side-by-Side Secondary Cards
        sec1, sec2 = st.columns(2, gap="medium")

        tier_badge_cls = {
            "High": "pill-emerald",
            "Medium": "pill-sky",
            "Low": "pill-amber",
        }.get(tier, "pill-sky")

        p_high = tier_probs.get("High", 0.0) * 100
        p_med = tier_probs.get("Medium", 0.0) * 100
        p_low = tier_probs.get("Low", 0.0) * 100

        with sec1:
            render_html(
                f"""
                <div class="glass-card" style="height:100%;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.85rem;">
                        <div class="card-heading" style="margin:0;">Classification Tier</div>
                        <span class="pill-badge {tier_badge_cls}">{tier} Tier</span>
                    </div>
                    <div class="prob-row">
                        <div class="prob-header">
                            <span>High (&gt;${b_high}k)</span>
                            <span class="mono">{p_high:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width:{p_high:.1f}%; background:linear-gradient(90deg,#059669,#10B981);"></div>
                        </div>
                    </div>
                    <div class="prob-row">
                        <div class="prob-header">
                            <span>Medium (${b_low}k–${b_high}k)</span>
                            <span class="mono">{p_med:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width:{p_med:.1f}%; background:linear-gradient(90deg,#0284C7,#38BDF8);"></div>
                        </div>
                    </div>
                    <div class="prob-row" style="margin-bottom:0;">
                        <div class="prob-header">
                            <span>Low (&lt;${b_low}k)</span>
                            <span class="mono">{p_low:.1f}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width:{p_low:.1f}%; background:linear-gradient(90deg,#D97706,#F59E0B);"></div>
                        </div>
                    </div>
                </div>
                """
            )

        c_color = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]
        with sec2:
            render_html(
                f"""
                <div class="glass-card" style="height:100%;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.65rem;">
                        <div class="card-heading" style="margin:0;">Market Segment</div>
                        <span class="pill-badge pill-indigo">Cluster {cluster_id}</span>
                    </div>
                    <div style="font-size:0.96rem; font-weight:700; color:{p["text"]}; margin-bottom:0.35rem; display:flex; align-items:center; gap:0.45rem;">
                        <span style="width:9px; height:9px; border-radius:50%; background:{c_color}; display:inline-block;"></span>
                        {cluster_info["title"]}
                    </div>
                    <div style="font-size:0.79rem; color:{p["muted"]}; line-height:1.45; margin-bottom:0.85rem;">
                        {cluster_info["description"]}
                    </div>
                    <div style="display:flex; justify-content:space-between; padding-top:0.65rem; border-top:1px solid {p["border"]}; font-size:0.78rem;">
                        <span style="color:{p["muted"]};">Cluster Avg Value</span>
                        <span class="mono" style="font-weight:700; color:{p["emerald"]};">${cluster_info["avg_value"] * 100000:,.0f}</span>
                    </div>
                </div>
                """
            )

        # Bottom 2-Column Grid inside Right Column (or full width below)
        render_html('<div style="height:0.25rem;"></div>')
        b1, b2 = st.columns(2, gap="medium")

        with b1:
            render_html(
                '<div class="card-heading" style="margin-bottom:0.35rem;">California Spatial Pin</div>'
            )
            map_fig = go.Figure()
            # Major hubs
            map_fig.add_trace(
                go.Scattermap(
                    lat=[h["lat"] for h in MAJOR_HUBS],
                    lon=[h["lon"] for h in MAJOR_HUBS],
                    mode="markers+text",
                    marker=dict(size=8, color=p["sky"], opacity=0.85),
                    text=[h["name"] for h in MAJOR_HUBS],
                    textposition="top center",
                    textfont=dict(size=10, color=p["text"], family="Plus Jakarta Sans"),
                    hoverinfo="text",
                    name="Major Hubs",
                )
            )
            # Selected property pin
            map_fig.add_trace(
                go.Scattermap(
                    lat=[latitude],
                    lon=[longitude],
                    mode="markers",
                    marker=dict(size=16, color=p["emerald"]),
                    hovertext=[
                        f"Selected Block<br>Predicted: ${pred_usd:,.0f}<br>({latitude:.2f}°N, {longitude:.2f}°W)"
                    ],
                    hoverinfo="text",
                    name="Selected Property",
                )
            )
            map_fig.update_layout(
                map=dict(
                    style=p["map_style"],
                    center=dict(lat=latitude, lon=longitude),
                    zoom=5.0,
                ),
                margin=dict(l=0, r=0, t=0, b=0),
                height=295,
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(map_fig, width="stretch", config={"displayModeBar": False})

        with b2:
            render_html(
                '<div class="card-heading" style="margin-bottom:0.35rem;">Feature Impact vs. CA Median</div>'
            )
            impacts = res["impacts"]
            sorted_imp = sorted(impacts.items(), key=lambda x: abs(x[1]))
            labels_imp = [k for k, _ in sorted_imp]
            vals_imp = [v for _, v in sorted_imp]
            bar_colors = [p["emerald"] if v >= 0 else p["rose"] for v in vals_imp]

            imp_fig = go.Figure(
                go.Bar(
                    x=vals_imp,
                    y=labels_imp,
                    orientation="h",
                    marker=dict(color=bar_colors, line=dict(width=0)),
                    text=[f"{'+' if v >= 0 else '-'}${abs(v):,.0f}" for v in vals_imp],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono", size=10, color=p["text_secondary"]),
                    hovertemplate="%{y}: %{text}<extra></extra>",
                )
            )
            max_abs = max([abs(v) for v in vals_imp] + [25000]) * 1.45
            imp_fig.update_layout(
                template=p["plotly_template"],
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=295,
                margin=dict(l=8, r=24, t=8, b=28),
                xaxis=dict(
                    range=[-max_abs, max_abs],
                    zeroline=True,
                    zerolinecolor=p["border_strong"],
                    gridcolor=p["plotly_grid"],
                    tickprefix="$",
                    tickfont=dict(family="JetBrains Mono", size=10, color=p["muted"]),
                ),
                yaxis=dict(
                    tickfont=dict(family="Plus Jakarta Sans", size=11, color=p["text_secondary"]),
                ),
            )
            st.plotly_chart(imp_fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Page 2: Model Benchmarks
# ---------------------------------------------------------------------------
def render_benchmarks_page(artifacts: dict, p: dict):
    meta = artifacts["metadata"]
    reg_comp = meta["reg_comparison"]
    cls_comp = meta["cls_comparison"]
    cms = meta["confusion_matrices"]
    abl = meta["ablation"]

    render_html(
        f"""
        <div style="margin-bottom:1.1rem;">
            <div style="font-size:1.35rem; font-weight:800; letter-spacing:-0.02em; color:{p["text"]};">Model Benchmarks & Ablation</div>
            <div style="font-size:0.84rem; color:{p["muted"]};">Leakage-free 80/20 holdout evaluation across 6 regression algorithms and 4 price-tier classifiers.</div>
        </div>
        """
    )

    # --- Section 1: Regression Comparison ---
    r_left, r_right = st.columns([5.3, 6.7], gap="large")
    with r_left:
        rows_html = ""
        for idx, row in enumerate(reg_comp):
            cls_row = ' class="best-row"' if idx == 0 else ""
            star = " ★" if idx == 0 else ""
            rows_html += (
                f"<tr{cls_row}>"
                f"<td>{row['Model']}{star}</td>"
                f'<td class="num">{row["MAE"]:.4f}</td>'
                f'<td class="num">{row["MSE"]:.4f}</td>'
                f'<td class="num">{row["RMSE"]:.4f}</td>'
                f'<td class="num">{row["R2 Score"]:.4f}</td>'
                f"</tr>"
            )
        render_html(
            f"""
            <div class="glass-card">
                <div class="card-heading">Regression Model Comparison</div>
                <div class="card-sub">Metrics in $100k units · sorted by Test R² Score</div>
                <table class="glass-table">
                    <thead>
                        <tr>
                            <th>Algorithm</th>
                            <th class="num">MAE</th>
                            <th class="num">MSE</th>
                            <th class="num">RMSE</th>
                            <th class="num">R²</th>
                        </tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                </table>
            </div>
            """
        )

    with r_right:
        df_reg = pd.DataFrame(reg_comp).iloc[::-1]
        colors_reg = [
            p["emerald"] if m == reg_comp[0]["Model"] else p["sky"]
            for m in df_reg["Model"]
        ]
        reg_fig = go.Figure(
            go.Bar(
                x=df_reg["R2 Score"],
                y=df_reg["Model"],
                orientation="h",
                marker=dict(color=colors_reg, line=dict(width=0)),
                text=[f"{v:.4f}" for v in df_reg["R2 Score"]],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=11, color=p["text"]),
                hovertemplate="%{y}<br>R²: %{x:.4f}<extra></extra>",
            )
        )
        reg_fig.update_layout(
            title=dict(
                text="Test R² Score Comparison (Higher is Better)",
                font=dict(family="Plus Jakarta Sans", size=14, color=p["text"]),
            ),
            template=p["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=10, r=42, t=44, b=28),
            xaxis=dict(
                range=[0, 1.0],
                gridcolor=p["plotly_grid"],
                tickfont=dict(family="JetBrains Mono", size=10, color=p["muted"]),
            ),
            yaxis=dict(
                tickfont=dict(family="Plus Jakarta Sans", size=11, color=p["text_secondary"]),
            ),
        )
        st.plotly_chart(reg_fig, width="stretch", config={"displayModeBar": False})

    # --- Section 2: Classification Comparison + Confusion Matrix ---
    c_left, c_right = st.columns([5.3, 6.7], gap="large")
    with c_left:
        c_rows_html = ""
        for idx, row in enumerate(cls_comp):
            cls_row = ' class="best-row"' if idx == 0 else ""
            star = " ★" if idx == 0 else ""
            c_rows_html += (
                f"<tr{cls_row}>"
                f"<td>{row['Model']}{star}</td>"
                f'<td class="num">{row["Accuracy"]:.4f}</td>'
                f'<td class="num">{row["Precision"]:.4f}</td>'
                f'<td class="num">{row["Recall"]:.4f}</td>'
                f'<td class="num">{row["F1-Score"]:.4f}</td>'
                f"</tr>"
            )
        render_html(
            f"""
            <div class="glass-card">
                <div class="card-heading">Classification Comparison (3 Price Tiers)</div>
                <div class="card-sub">Stratified 80/20 split · Low / Medium / High tertiles</div>
                <table class="glass-table">
                    <thead>
                        <tr>
                            <th>Classifier</th>
                            <th class="num">Acc</th>
                            <th class="num">Prec</th>
                            <th class="num">Rec</th>
                            <th class="num">F1</th>
                        </tr>
                    </thead>
                    <tbody>{c_rows_html}</tbody>
                </table>
            </div>
            """
        )

    with c_right:
        sel_cm = st.selectbox(
            "Inspect 3×3 Confusion Matrix",
            options=[r["Model"] for r in cls_comp],
            key="cm_model",
        )
        cm_mat = np.array(cms[sel_cm])
        labels = ["Low", "Medium", "High"]
        cm_fig = go.Figure(
            data=go.Heatmap(
                z=cm_mat,
                x=labels,
                y=labels,
                text=cm_mat,
                texttemplate="%{text:,}",
                textfont=dict(family="JetBrains Mono", size=14),
                colorscale=[
                    [0.0, p["surface_solid"]],
                    [0.5, p["sky"]],
                    [1.0, p["emerald"]],
                ],
                showscale=False,
                hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<extra></extra>",
            )
        )
        cm_fig.update_layout(
            title=dict(
                text=f"{sel_cm} — Confusion Matrix",
                font=dict(family="Plus Jakarta Sans", size=14, color=p["text"]),
            ),
            template=p["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=20, r=20, t=42, b=36),
            xaxis=dict(title="Predicted Tier", tickfont=dict(family="Plus Jakarta Sans")),
            yaxis=dict(
                title="Actual Tier",
                autorange="reversed",
                tickfont=dict(family="Plus Jakarta Sans"),
            ),
        )
        st.plotly_chart(cm_fig, width="stretch", config={"displayModeBar": False})

    # --- Section 3: Ablation Study Callout Card ---
    gbr_drop = abl["gbr_base_r2"] - abl["gbr_no_inc_r2"]
    gbr_rmse_inc = (abl["gbr_no_inc_rmse"] - abl["gbr_base_rmse"]) * 100000
    ridge_drop = abl["ridge_base_r2"] - abl["ridge_no_inc_r2"]
    ridge_rmse_inc = (abl["ridge_no_inc_rmse"] - abl["ridge_base_rmse"]) * 100000

    render_html(
        f"""
        <div class="ablation-callout">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.6rem; margin-bottom:0.6rem;">
                <div style="font-size:1.02rem; font-weight:700; color:{p["text"]};">
                    Ablation Study — Removing Median Income (MedInc)
                </div>
                <span class="pill-badge pill-amber">Most Influential Feature (r = +0.69)</span>
            </div>
            <div style="font-size:0.84rem; color:{p["text_secondary"]}; line-height:1.55; margin-bottom:0.85rem;">
                Dropping <code>MedInc</code> tests how strongly valuation relies on household income versus spatial and structural proxies.
                In <strong>Ridge Regression</strong>, R² drops sharply from
                <span class="mono" style="font-weight:700; color:{p["text"]};">{abl["ridge_base_r2"]:.4f}</span> to
                <span class="mono" style="font-weight:700; color:{p["amber"]};">{abl["ridge_no_inc_r2"]:.4f}</span>
                (−{ridge_drop:.4f} R², +${ridge_rmse_inc:,.0f} RMSE).
                In <strong>Gradient Boosting</strong>, non-linear spatial interactions (Latitude, Longitude, DistToSF/LA, RoomsPerPerson) partially compensate, yet removing <code>MedInc</code> still reduces R² from
                <span class="mono" style="font-weight:700; color:{p["text"]};">{abl["gbr_base_r2"]:.4f}</span> to
                <span class="mono" style="font-weight:700; color:{p["amber"]};">{abl["gbr_no_inc_r2"]:.4f}</span>
                (−{gbr_drop:.4f} R², +${gbr_rmse_inc:,.0f} RMSE).
            </div>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Page 3: Property Clusters
# ---------------------------------------------------------------------------
def render_clusters_page(artifacts: dict, p: dict):
    meta = artifacts["metadata"]
    profiles = meta["cluster_profiles"]
    sample = pd.DataFrame(meta["cluster_sample"])
    pca_var = meta["pca_explained_var"]

    render_html(
        f"""
        <div style="margin-bottom:1.0rem;">
            <div style="font-size:1.35rem; font-weight:800; letter-spacing:-0.02em; color:{p["text"]};">Property Market Clusters (K-Means, K = 5)</div>
            <div style="font-size:0.84rem; color:{p["muted"]};">Unsupervised segmentation on standardized income, age, rooms, occupancy, and geographic coordinates.</div>
        </div>
        """
    )

    # Top Metric Badges + Filter
    m1, m2, m3, m4 = st.columns([2.2, 2.2, 2.2, 3.4], vertical_alignment="center")
    with m1:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Silhouette Score</div>
                <div class="kpi-value" style="color:{p["emerald"]};">{meta["silhouette_score"]:.4f}</div>
                <div class="kpi-note">5,000-block sample cohesion</div>
            </div>
            """
        )
    with m2:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Davies-Bouldin Index</div>
                <div class="kpi-value" style="color:{p["sky"]};">{meta["davies_bouldin_index"]:.4f}</div>
                <div class="kpi-note">Lower indicates tighter separation</div>
            </div>
            """
        )
    with m3:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">PCA 2D Variance</div>
                <div class="kpi-value" style="color:{p["indigo"]};">{(pca_var[0] + pca_var[1]) * 100:.1f}%</div>
                <div class="kpi-note">PC1 {pca_var[0]*100:.1f}% · PC2 {pca_var[1]*100:.1f}%</div>
            </div>
            """
        )
    with m4:
        filter_opts = ["All Clusters"] + [
            f"Cluster {cid} — {profiles[cid]['title']}" for cid in sorted(profiles.keys())
        ]
        sel_filter = st.selectbox("Filter Spatial & PCA Views", options=filter_opts, key="cluster_filter")

    selected_cid = None
    if sel_filter != "All Clusters":
        selected_cid = int(sel_filter.split(" ")[1])

    render_html('<div style="height:0.85rem;"></div>')

    # 5 Cluster Profile Cards
    card_cols = st.columns(5, gap="small")
    for idx, cid in enumerate(sorted(profiles.keys())):
        prof = profiles[cid]
        c_col = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
        active_cls = " cluster-card-active" if selected_cid == cid else ""
        with card_cols[idx]:
            render_html(
                f"""
                <div class="cluster-card{active_cls}">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                        <span class="mono" style="font-size:0.74rem; font-weight:700; color:{c_col};">CLUSTER {cid}</span>
                        <span class="mono" style="font-size:0.72rem; color:{p["muted"]};">{prof["count"]:,} blks</span>
                    </div>
                    <div style="font-size:0.86rem; font-weight:700; color:{p["text"]}; line-height:1.28; min-height:2.3rem;">
                        {prof["title"]}
                    </div>
                    <div class="mono" style="font-size:1.18rem; font-weight:700; color:{p["emerald"]}; margin:0.45rem 0 0.25rem 0;">
                        ${prof["avg_value"] * 100000:,.0f}
                    </div>
                    <div class="mono" style="font-size:0.73rem; color:{p["text_secondary"]}; margin-bottom:0.45rem;">
                        MedInc: ${prof["med_inc"] * 10:,.1f}k · Age: {prof["house_age"]:.0f}y
                    </div>
                    <div style="font-size:0.74rem; color:{p["muted"]}; line-height:1.4;">
                        {prof["description"]}
                    </div>
                </div>
                """
            )

    render_html('<div style="height:0.95rem;"></div>')

    # Filtered dataset for charts
    plot_df = sample if selected_cid is None else sample[sample["Cluster"] == selected_cid]

    # Spatial Map & 2D PCA Projection
    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        render_html('<div class="card-heading">Spatial Distribution Across California</div>')
        fig_geo = go.Figure()
        for cid in sorted(profiles.keys()):
            sub = plot_df[plot_df["Cluster"] == cid]
            if len(sub) == 0:
                continue
            fig_geo.add_trace(
                go.Scattermap(
                    lat=sub["Latitude"],
                    lon=sub["Longitude"],
                    mode="markers",
                    marker=dict(size=6, color=CLUSTER_COLORS[cid], opacity=0.72),
                    name=f"C{cid}: {profiles[cid]['title'].split(' ')[0]}",
                    hovertemplate=(
                        f"Cluster {cid}<br>"
                        "Lat: %{lat:.2f}, Lon: %{lon:.2f}<br>"
                        "Value: $%{customdata[0]:,.0f}<extra></extra>"
                    ),
                    customdata=np.column_stack([sub["MedHouseVal"] * 100000]),
                )
            )
        fig_geo.update_layout(
            map=dict(
                style=p["map_style"],
                center=dict(lat=36.7, lon=-119.5),
                zoom=4.6,
            ),
            margin=dict(l=0, r=0, t=8, b=0),
            height=410,
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.01,
                xanchor="left",
                x=0.01,
                bgcolor=p["surface"],
                font=dict(size=10, color=p["text"]),
            ),
        )
        st.plotly_chart(fig_geo, width="stretch", config={"displayModeBar": False})

    with ch2:
        render_html('<div class="card-heading">2D PCA Feature Space Projection</div>')
        fig_pca = go.Figure()
        for cid in sorted(profiles.keys()):
            sub = plot_df[plot_df["Cluster"] == cid]
            if len(sub) == 0:
                continue
            fig_pca.add_trace(
                go.Scatter(
                    x=sub["PC1"],
                    y=sub["PC2"],
                    mode="markers",
                    marker=dict(size=5.5, color=CLUSTER_COLORS[cid], opacity=0.68),
                    name=f"Cluster {cid}",
                    hovertemplate=(
                        f"Cluster {cid}<br>"
                        "PC1: %{x:.2f}, PC2: %{y:.2f}<br>"
                        "Value: $%{customdata[0]:,.0f}<extra></extra>"
                    ),
                    customdata=np.column_stack([sub["MedHouseVal"] * 100000]),
                )
            )
        fig_pca.update_layout(
            template=p["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=410,
            margin=dict(l=12, r=12, t=12, b=36),
            xaxis=dict(
                title=f"PC1 ({pca_var[0]*100:.1f}% variance)",
                gridcolor=p["plotly_grid"],
                tickfont=dict(family="JetBrains Mono", size=10, color=p["muted"]),
            ),
            yaxis=dict(
                title=f"PC2 ({pca_var[1]*100:.1f}% variance)",
                gridcolor=p["plotly_grid"],
                tickfont=dict(family="JetBrains Mono", size=10, color=p["muted"]),
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1.0,
                font=dict(size=10, color=p["text_secondary"]),
            ),
        )
        st.plotly_chart(fig_pca, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Page 4: Data Explorer (EDA)
# ---------------------------------------------------------------------------
def render_eda_page(artifacts: dict, p: dict):
    meta = artifacts["metadata"]
    eda = meta["eda"]
    corrs = meta["correlations"]

    render_html(
        f"""
        <div style="margin-bottom:1.05rem;">
            <div style="font-size:1.35rem; font-weight:800; letter-spacing:-0.02em; color:{p["text"]};">Data Explorer (EDA)</div>
            <div style="font-size:0.84rem; color:{p["muted"]};">California Housing 1990 U.S. Census block-group distributions, correlations, and outlier controls.</div>
        </div>
        """
    )

    # 3 Summary KPI Cards
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Dataset Coverage</div>
                <div class="kpi-value" style="color:{p["emerald"]};">{eda["total_blocks"]:,} Blocks</div>
                <div class="kpi-note">Zero missing values · Zero duplicate records</div>
            </div>
            """
        )
    with k2:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Feature Space</div>
                <div class="kpi-value" style="color:{p["sky"]};">8 Raw + 4 Engineered</div>
                <div class="kpi-note">BedroomsRatio, RoomsPerPerson, DistToSF, DistToLA</div>
            </div>
            """
        )
    with k3:
        render_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Winsorization Guard</div>
                <div class="kpi-value" style="color:{p["amber"]};">99th Percentile Cap</div>
                <div class="kpi-note">Applied to AveRooms, AveBedrms, AveOccup, Population</div>
            </div>
            """
        )

    render_html('<div style="height:1.0rem;"></div>')

    # 2 Interactive Charts: Pearson Correlation & House Value Histogram
    e1, e2 = st.columns(2, gap="large")

    with e1:
        corr_items = sorted(corrs.items(), key=lambda x: x[1])
        c_names = [k for k, _ in corr_items]
        c_vals = [v for _, v in corr_items]
        c_colors = [p["emerald"] if v >= 0 else p["rose"] for v in c_vals]

        corr_fig = go.Figure(
            go.Bar(
                x=c_vals,
                y=c_names,
                orientation="h",
                marker=dict(color=c_colors, line=dict(width=0)),
                text=[f"{v:+.2f}" for v in c_vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=10, color=p["text_secondary"]),
                hovertemplate="%{y}<br>Pearson r: %{x:+.4f}<extra></extra>",
            )
        )
        corr_fig.update_layout(
            title=dict(
                text="Pearson Correlation with MedHouseVal",
                font=dict(family="Plus Jakarta Sans", size=14, color=p["text"]),
            ),
            template=p["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=410,
            margin=dict(l=12, r=36, t=44, b=30),
            xaxis=dict(
                range=[-0.45, 0.85],
                zeroline=True,
                zerolinecolor=p["border_strong"],
                gridcolor=p["plotly_grid"],
                tickfont=dict(family="JetBrains Mono", size=10, color=p["muted"]),
            ),
            yaxis=dict(
                tickfont=dict(family="Plus Jakarta Sans", size=11, color=p["text_secondary"]),
            ),
        )
        st.plotly_chart(corr_fig, width="stretch", config={"displayModeBar": False})

    with e2:
        counts = eda["hist_counts"]
        edges = eda["hist_edges"]
        centers = [((edges[i] + edges[i + 1]) / 2.0) * 100000 for i in range(len(counts))]
        bar_cols = [
            p["amber"] if edges[i + 1] >= 4.95 else p["sky"] for i in range(len(counts))
        ]

        hist_fig = go.Figure(
            go.Bar(
                x=centers,
                y=counts,
                marker=dict(color=bar_cols, line=dict(width=0)),
                hovertemplate="Price: $%{x:,.0f}<br>Blocks: %{y:,}<extra></extra>",
            )
        )
        hist_fig.add_annotation(
            x=495000,
            y=max(counts[-2:]),
            text=f"Capped $500k+ ({eda['capped_pct']:.1f}% · {eda['capped_count']:,} blocks)",
            showarrow=True,
            arrowhead=2,
            ax=-95,
            ay=-32,
            font=dict(family="JetBrains Mono", size=11, color=p["amber"]),
            arrowcolor=p["amber"],
        )
        hist_fig.update_layout(
            title=dict(
                text="Median House Value Distribution (USD)",
                font=dict(family="Plus Jakarta Sans", size=14, color=p["text"]),
            ),
            template=p["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=410,
            margin=dict(l=12, r=18, t=44, b=34),
            xaxis=dict(
                tickprefix="$",
                gridcolor=p["plotly_grid"],
                tickfont=dict(family="JetBrains Mono", size=10, color=p["muted"]),
            ),
            yaxis=dict(
                title="Block Groups",
                gridcolor=p["plotly_grid"],
                tickfont=dict(family="JetBrains Mono", size=10, color=p["muted"]),
            ),
        )
        st.plotly_chart(hist_fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Main App Entry Point
# ---------------------------------------------------------------------------
def main():
    init_session_state()
    palette = get_palette(st.session_state["theme"])
    inject_css_and_atmosphere(palette)

    artifacts = load_artifacts()
    render_topbar(artifacts["metadata"], palette)

    tab = st.session_state["active_tab"]
    if tab == "Price Prediction":
        render_prediction_page(artifacts, palette)
    elif tab == "Model Benchmarks":
        render_benchmarks_page(artifacts, palette)
    elif tab == "Property Clusters":
        render_clusters_page(artifacts, palette)
    elif tab == "Data Explorer (EDA)":
        render_eda_page(artifacts, palette)


if __name__ == "__main__":
    main()
