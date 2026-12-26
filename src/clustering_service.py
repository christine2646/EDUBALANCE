"""Membaca hasil clustering yang sudah dihitung. Tidak ada fitting ulang di aplikasi."""
import json

import joblib
import pandas as pd
from sklearn.decomposition import PCA

from . import analytics_service as A
from . import config as C


class ClusteringService:
    def __init__(self):
        self.meta = json.loads((C.MODELS / "clustering_metadata.json").read_text())
        self.results = pd.read_csv(C.OUTPUTS / "cluster_results.csv")
        self.comparison = pd.read_csv(C.OUTPUTS / "clustering_comparison.csv")
        self.model = joblib.load(C.MODELS / "clustering_model.joblib")
        self.scaler = joblib.load(C.MODELS / "clustering_scaler.joblib")
        self.names = self.results.sort_values("cluster")["nama_cluster"].unique().tolist()

    def with_labels(self, df):
        return df.merge(self.results[["kode_kecamatan", "cluster", "nama_cluster"]], on="kode_kecamatan")

    def pca(self):
        feats = self.meta["features"]
        X = self.scaler.transform(self.results[feats].fillna(self.meta["median_imputasi"]))
        pc = PCA(2, random_state=C.SEED)
        out = self.results[["kecamatan", "nama_cluster"]].copy()
        out[["PC1", "PC2"]] = pc.fit_transform(X)
        return out, pc.explained_variance_ratio_

    def profile(self, df):
        """Profil cluster untuk data yang sedang difilter (bulan terbaru)."""
        s = A.snapshot(df)
        kec = s.groupby(["nama_cluster", "kecamatan"])[["murid", "guru"]].sum().reset_index()
        p = kec.groupby("nama_cluster").agg(anggota=("kecamatan", "size"), rata_murid=("murid", "mean"),
                                            rata_guru=("guru", "mean"), murid=("murid", "sum"),
                                            guru=("guru", "sum"))
        p["rasio"] = p["murid"] / p["guru"]
        return p.drop(columns=["murid", "guru"]).reset_index()
