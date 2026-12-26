"""Eksperimen dan finalisasi model. Dipanggil oleh notebook 02 dan 03."""
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             mean_absolute_error, mean_squared_error, r2_score, silhouette_score)
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import preprocessing as P

MIN_CLUSTER_SIZE = 3
K_RANGE = range(2, 9)


def _algorithms():
    return {
        "K-Means": lambda k, seed=C.SEED: KMeans(k, n_init=20, random_state=seed),
        "Agglomerative (ward)": lambda k, seed=None: AgglomerativeClustering(k, linkage="ward"),
        "Agglomerative (average)": lambda k, seed=None: AgglomerativeClustering(k, linkage="average"),
        "Agglomerative (complete)": lambda k, seed=None: AgglomerativeClustering(k, linkage="complete"),
    }


def cluster_matrix(long):
    prof = P.cluster_profile(long, C.CLUSTER_CUTOFF)
    median = prof[P.CLUSTER_FEATURES].median()
    scaler = StandardScaler()
    X = scaler.fit_transform(prof[P.CLUSTER_FEATURES].fillna(median))
    return prof, X, scaler, median


def _stability(make, X, k, n=100):
    """ARI rata-rata antara label penuh dan label pada subsampel 80% kecamatan."""
    rng = np.random.default_rng(C.SEED)
    full = make(k).fit_predict(X)
    scores = []
    for _ in range(n):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        scores.append(adjusted_rand_score(full[idx], make(k).fit_predict(X[idx])))
    return float(np.mean(scores))


def compare_clustering(X):
    rows = []
    for name, make in _algorithms().items():
        for k in K_RANGE:
            lab = make(k).fit_predict(X)
            rows.append({"model": name, "k": k,
                         "silhouette": silhouette_score(X, lab),
                         "davies_bouldin": davies_bouldin_score(X, lab),
                         "calinski_harabasz": calinski_harabasz_score(X, lab),
                         "cluster_terkecil": int(np.bincount(lab).min()),
                         "stabilitas_ari": _stability(make, X, k)})
    return pd.DataFrame(rows)


def select_clustering(table):
    """Kandidat: k 3..5 dan tiap cluster >= 3 kecamatan. Pilih rata-rata peringkat 4 metrik terbaik.

    k=2 tidak dipertimbangkan (terlalu kasar untuk profil); k>5 sulit diinterpretasikan pada 31 objek.
    """
    c = table[table["k"].between(3, 5) & (table["cluster_terkecil"] >= MIN_CLUSTER_SIZE)].copy()
    # linkage berbeda bisa menghasilkan partisi identik; hitung sekali agar peringkat tidak bias
    c = c.drop_duplicates(["k", "silhouette", "davies_bouldin", "calinski_harabasz"])
    c["skor_peringkat"] = (c["silhouette"].rank(ascending=False) + c["davies_bouldin"].rank()
                           + c["calinski_harabasz"].rank(ascending=False)
                           + c["stabilitas_ari"].rank(ascending=False)) / 4
    return c.sort_values(["skor_peringkat", "stabilitas_ari"], ascending=[True, False])


def finalize_clustering(long):
    prof, X, scaler, median = cluster_matrix(long)
    table = compare_clustering(X)
    ranked = select_clustering(table)
    best = ranked.iloc[0]
    name, k = best["model"], int(best["k"])
    model = _algorithms()[name](k).fit(X)
    # urutkan label: 0 = rasio gabungan rata-rata terendah
    order = prof.groupby(model.labels_)["rasio_gabungan"].mean().sort_values().index
    remap = {int(old): new for new, old in enumerate(order)}
    result = prof.copy()
    result["cluster"] = [remap[int(x)] for x in model.labels_]
    names = {3: ["Rasio relatif rendah", "Rasio menengah", "Rasio relatif tinggi"],
             4: ["Rasio rendah", "Rasio agak rendah", "Rasio agak tinggi", "Rasio tinggi"],
             5: ["Rasio sangat rendah", "Rasio rendah", "Rasio menengah", "Rasio tinggi", "Rasio sangat tinggi"]}[k]
    result["nama_cluster"] = [f"C{c}: {names[c]}" for c in result["cluster"]]
    profiles = result.groupby(["cluster", "nama_cluster"])[P.CLUSTER_FEATURES].mean()
    profiles.insert(0, "jumlah_kecamatan", result.groupby(["cluster", "nama_cluster"]).size())
    profiles = profiles.reset_index()

    C.MODELS.mkdir(exist_ok=True)
    C.OUTPUTS.mkdir(exist_ok=True)
    joblib.dump(model, C.MODELS / "clustering_model.joblib")
    joblib.dump(scaler, C.MODELS / "clustering_scaler.joblib")
    result.to_csv(C.OUTPUTS / "cluster_results.csv", index=False)
    profiles.to_csv(C.OUTPUTS / "cluster_profiles.csv", index=False)
    table.to_csv(C.OUTPUTS / "clustering_comparison.csv", index=False)
    meta = {"model": name, "k": k, "features": P.CLUSTER_FEATURES, "median_imputasi": median.to_dict(),
            "label_remap": remap, "data_sampai": C.CLUSTER_CUTOFF,
            "metrics": {m: float(best[m]) for m in
                        ["silhouette", "davies_bouldin", "calinski_harabasz", "stabilitas_ari"]},
            "sklearn": sklearn.__version__}
    (C.MODELS / "clustering_metadata.json").write_text(json.dumps(meta, indent=2))
    return result, profiles, table, meta


# ---------------------------------------------------------------- prediksi
def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p), "sMAPE": float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p))) * 100)}


def make_model(name, params):
    if name == "Linear Regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Random Forest":
        return RandomForestRegressor(random_state=C.SEED, n_jobs=-1, **params)
    return xgboost.XGBRegressor(objective="reg:squarederror", tree_method="hist",
                                random_state=C.SEED, n_jobs=-1, **params)


SEARCH = {
    "Linear Regression": {},
    "Random Forest": {"n_estimators": [200, 300], "max_depth": [4, 6, 8, 12, None],
                      "min_samples_leaf": [2, 4, 8, 16], "max_features": ["sqrt", 0.5, 1.0]},
    "XGBoost": {"n_estimators": [100, 200, 400], "max_depth": [2, 3, 4], "learning_rate": [0.01, 0.03, 0.05],
                "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
                "min_child_weight": [1, 5, 10], "reg_lambda": [1, 5, 10]},
}


def fit_delta(name, params, d):
    """Model mempelajari selisih rasio (target - rasio bulan asal)."""
    return make_model(name, params).fit(d[P.FEATURES], d["target"] - d["rasio"])


def predict_level(model, d):
    return np.clip(d["rasio"].to_numpy() + model.predict(d[P.FEATURES]), 0, None)


def temporal_split(d):
    """Train/validasi/uji menurut tahun target, dengan embargo label."""
    year = d["tanggal_target"].dt.year
    val, test = d[year == C.VAL_YEAR], d[year == C.TEST_YEAR]
    train = d[(year <= C.TRAIN_LAST_YEAR) & (d["tanggal_target"] <= val["tanggal"].min())]
    refit = d[(year <= C.VAL_YEAR) & (d["tanggal_target"] <= test["tanggal"].min())]
    assert train["tanggal_target"].max() <= val["tanggal"].min()
    assert refit["tanggal_target"].max() <= test["tanggal"].min()
    return train, val, refit, test


def finalize_prediction(long, n_iter=25):
    feats = P.build_features(long)
    train, val, refit, test = temporal_split(P.supervised(feats, C.TARGET_HORIZON))
    rows, params, preds = [], {}, {}
    for name, space in SEARCH.items():
        cands = list(ParameterSampler(space, n_iter=n_iter, random_state=C.SEED)) if space else [{}]
        scored = [(metrics(val["target"], predict_level(fit_delta(name, p, train), val)), p) for p in cands]
        val_m, params[name] = min(scored, key=lambda s: s[0]["RMSE"])
        preds[name] = predict_level(fit_delta(name, params[name], refit), test)
        rows += [{"model": name, "split": "validasi", "horizon": 6, **val_m},
                 {"model": name, "split": "uji", "horizon": 6, **metrics(test["target"], preds[name])}]
    for split, d in (("validasi", val), ("uji", test)):
        rows.append({"model": "Baseline persistensi", "split": split, "horizon": 6,
                     **metrics(d["target"], d["rasio"])})
    table = pd.DataFrame(rows)
    best = (table[(table["split"] == "validasi") & (table["model"] != "Baseline persistensi")]
            .sort_values("RMSE").iloc[0]["model"])

    # model produksi: satu algoritma, satu estimator per horizon, dilatih pada seluruh label tersedia
    estimators, horizon_rows = {}, []
    for h in C.HORIZONS:
        d = P.supervised(feats, h)
        _, _, h_refit, h_test = temporal_split(d)
        horizon_rows.append({"model": best, "split": "uji", "horizon": h, **metrics(
            h_test["target"], predict_level(fit_delta(best, params[best], h_refit), h_test))})
        horizon_rows.append({"model": "Baseline persistensi", "split": "uji", "horizon": h,
                             **metrics(h_test["target"], h_test["rasio"])})
        estimators[h] = fit_delta(best, params[best], d)

    results = test[["kode_kecamatan", "kecamatan", "jenjang", "tanggal", "tanggal_target"]].copy()
    results["aktual"] = test["target"]
    results["prediksi"] = preds[best]
    results["baseline"] = test["rasio"]
    results["residual"] = results["aktual"] - results["prediksi"]

    C.MODELS.mkdir(exist_ok=True)
    C.OUTPUTS.mkdir(exist_ok=True)
    joblib.dump({"estimators": estimators, "features": P.FEATURES, "model_name": best},
                C.MODELS / "predictive_model.joblib", compress=3)
    results.to_csv(C.OUTPUTS / "prediction_results.csv", index=False)
    table_all = pd.concat([table, pd.DataFrame(horizon_rows)], ignore_index=True).assign(
        tahap=["pemilihan"] * len(table) + ["per_horizon"] * len(horizon_rows))
    table_all.to_csv(C.OUTPUTS / "model_metrics.csv", index=False)
    meta = {"model": best, "params": params[best], "features": P.FEATURES, "horizons": C.HORIZONS,
            "target": "delta rasio", "kriteria": "RMSE validasi horizon 6 bulan",
            "baris": {"train": len(train), "validasi": len(val), "latih_ulang": len(refit), "uji": len(test)},
            "data_sampai": str(long["tanggal"].max().date()),
            "versi": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                      "xgboost": xgboost.__version__, "pandas": pd.__version__, "numpy": np.__version__}}
    (C.MODELS / "prediction_metadata.json").write_text(json.dumps(meta, indent=2))
    return table_all, results, meta
