"""Inference: prediksi 1-6 bulan dan simulasi manual dengan model tersimpan."""
import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import preprocessing as P


class PredictionService:
    def __init__(self, long: pd.DataFrame):
        bundle = joblib.load(C.MODELS / "predictive_model.joblib")
        self.estimators = bundle["estimators"]
        self.features = bundle["features"]
        self.name = bundle["model_name"]
        self.meta = json.loads((C.MODELS / "prediction_metadata.json").read_text())
        self.metrics = pd.read_csv(C.OUTPUTS / "model_metrics.csv")
        self.backtest = pd.read_csv(C.OUTPUTS / "prediction_results.csv",
                                    parse_dates=["tanggal", "tanggal_target"])
        self.long = long

    def options(self):
        """{kecamatan: [jenjang tersedia]}"""
        g = self.long.groupby("kecamatan")["jenjang"].unique()
        return {k: [j for j in C.JENJANG if j in v] for k, v in g.items()}

    def history(self, kecamatan, jenjang):
        d = self.long[(self.long["kecamatan"] == kecamatan) & (self.long["jenjang"] == jenjang)]
        if d.empty:
            raise ValueError(f"Jenjang {jenjang} tidak tersedia di {kecamatan}.")
        return d.sort_values("tanggal").reset_index(drop=True)

    def _predict(self, series):
        """Prediksi dari bulan asli (non-isian) terakhir pada seri."""
        feats = P.build_features(series)
        real = feats[~feats["imputed"].astype(bool)]
        if real.empty:
            raise ValueError("Tidak ada bulan asli untuk dijadikan asal prediksi.")
        origin = real.iloc[[-1]]
        rows = []
        for h in C.HORIZONS:
            x = P.add_horizon(origin, h)
            if x[self.features].isna().any().any():
                raise ValueError("Riwayat belum cukup (minimal 7 bulan) untuk membentuk fitur lag dan rolling.")
            level = float(x["rasio"].iloc[0] + self.estimators[h].predict(x[self.features])[0])
            rows.append({"bulan_ke": h, "periode": x["tanggal_target"].iloc[0], "prediksi": max(level, 0.0)})
        return origin.iloc[0], pd.DataFrame(rows)

    def forecast(self, kecamatan, jenjang):
        return self._predict(self.history(kecamatan, jenjang))

    def simulate(self, kecamatan, jenjang, murid, guru, sekolah):
        """Ganti angka bulan asal dengan asumsi pengguna; lag dan rolling tetap dari riwayat."""
        for label, v in (("murid", murid), ("guru", guru), ("sekolah", sekolah)):
            if v is None or not np.isfinite(v) or v < 1 or v != int(v):
                raise ValueError(f"Jumlah {label} harus bilangan bulat minimal 1.")
        hist = self.history(kecamatan, jenjang)
        idx = hist.index[~hist["imputed"].astype(bool)][-1]
        series = hist.loc[:idx].copy()
        series.loc[idx, ["murid", "guru", "sekolah", "rasio"]] = [murid, guru, sekolah, murid / guru]
        origin, table = self._predict(series)
        warnings = []
        for col, v in (("murid", murid), ("guru", guru), ("sekolah", sekolah)):
            lo, hi = hist[col].min(), hist[col].max()
            if v < 0.8 * lo or v > 1.2 * hi:
                warnings.append(f"Jumlah {col} jauh di luar riwayat ({lo:,.0f} sampai {hi:,.0f}); "
                                "hasil model kurang dapat dipercaya.")
        return origin, table, warnings
