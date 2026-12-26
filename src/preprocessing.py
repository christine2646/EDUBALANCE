"""Pembersihan data dan pembentukan fitur (dipakai notebook, training, dan aplikasi).

Semua aturan bersifat kausal: nilai pada bulan t hanya bergantung pada data sampai bulan t,
sehingga tidak ada informasi masa depan yang masuk ke fitur prediksi.
"""
import numpy as np
import pandas as pd

from .config import BULAN, JENJANG

KODE = "kode_kecamatan_kemendagri"
KEYS = ["kode_kecamatan", "kecamatan", "jenjang"]

FEATURES = [
    "sekolah", "murid", "guru", "rasio",
    "rasio_lag1", "rasio_lag2", "rasio_lag3", "perubahan_rasio", "selisih_murid", "selisih_guru",
    "rasio_roll3_mean", "rasio_roll3_std", "rasio_roll6_mean", "rasio_roll6_std",
    "murid_per_sekolah", "guru_per_sekolah", "bulan_target", "bulan_sin", "bulan_cos",
] + [f"jenjang_{j}" for j in JENJANG]


def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip().lower() for c in df.columns]
    needed = {"kecamatan", "periode", "tahun", KODE} | {
        f"{j.lower()}_{a}" for j in JENJANG for a in ("sekolah", "murid", "guru", "rasio")}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ada di dataset: {sorted(missing)}")
    return df


def audit(raw: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan masalah kualitas data mentah."""
    rasio_salah = pecahan = nol = 0
    for j in (x.lower() for x in JENJANG):
        murid = raw[f"{j}_murid"].where(raw[f"{j}_murid"] % 1 == 0, raw[f"{j}_murid"] * 1000)
        guru = raw[f"{j}_guru"].where(raw[f"{j}_guru"] > 0)
        rasio_salah += int(((raw[f"{j}_rasio"] - murid / guru).abs() > 0.05).sum())
        pecahan += int((raw[f"{j}_murid"].dropna() % 1 != 0).sum())
        nol += int((raw[[f"{j}_sekolah", f"{j}_murid", f"{j}_guru"]] == 0).sum().sum())
    bulan = raw["periode"].str.strip().str.lower().map(BULAN)
    tanggal = pd.to_datetime(dict(year=raw["tahun"], month=bulan, day=1))
    hilang = len(pd.date_range(tanggal.min(), tanggal.max(), freq="MS")) - tanggal.nunique()
    rows = [
        ("Sel kosong", int(raw.isna().sum().sum())),
        ("Baris duplikat penuh", int(raw.duplicated().sum())),
        ("Duplikat kecamatan dan periode", int(raw.duplicated([KODE, "periode", "tahun"]).sum())),
        ("Variasi nama kecamatan berlebih", int(raw["kecamatan"].nunique() - raw[KODE].nunique())),
        ("Rasio sumber tidak cocok dengan murid/guru", rasio_salah),
        ("Jumlah murid terbaca pecahan (pemisah ribuan)", pecahan),
        ("Sel sekolah/murid/guru bernilai nol", nol),
        ("Bulan kalender yang hilang", int(hilang)),
    ]
    return pd.DataFrame(rows, columns=["temuan", "jumlah"])


def clean_long(raw: pd.DataFrame, min_months: int = 12) -> pd.DataFrame:
    """Format long kecamatan x jenjang x bulan.

    - murid pecahan dikali 1000, rasio dihitung ulang
    - jenjang tanpa sekolah/murid/guru dianggap tidak tersedia
    - murid bulan Juni (penurunan berulang) dan bulan hilang diisi nilai bulan sebelumnya (ffill)
    - kolom imputed menandai baris isian; baris itu tidak dipakai sebagai asal atau target prediksi
    """
    df = raw.copy()
    df["kecamatan"] = (df["kecamatan"].str.upper().str.split().str.join(" ")
                       .replace({"ASEM ROWO": "ASEMROWO"}).str.title())
    df["tanggal"] = pd.to_datetime(dict(
        year=df["tahun"], month=df["periode"].str.strip().str.lower().map(BULAN), day=1))
    df = df.drop_duplicates([KODE, "tanggal"], keep="last")
    calendar = pd.date_range(df["tanggal"].min(), df["tanggal"].max(), freq="MS")
    out = []
    for jenjang in JENJANG:
        j = jenjang.lower()
        part = df[[KODE, "kecamatan", "tanggal", f"{j}_sekolah", f"{j}_murid", f"{j}_guru"]].copy()
        part.columns = ["kode_kecamatan", "kecamatan", "tanggal", "sekolah", "murid", "guru"]
        part["murid"] = part["murid"].where(part["murid"] % 1 == 0, (part["murid"] * 1000).round())
        for (kode, nama), g in part.groupby(["kode_kecamatan", "kecamatan"]):
            g = g.set_index("tanggal")[["sekolah", "murid", "guru"]].astype(float)
            valid = (g > 0).all(axis=1)
            if valid.sum() < min_months:
                continue
            g = g.where(valid).reindex(calendar)
            first = g["murid"].first_valid_index()
            last = g["murid"].last_valid_index()
            g = g.loc[first:last]
            juni = g.index.month == 6
            imputed = g["murid"].isna() | juni
            g.loc[juni, "murid"] = np.nan
            g = g.ffill().dropna()
            g["imputed"] = imputed.loc[g.index]
            g["kode_kecamatan"], g["kecamatan"], g["jenjang"] = kode, nama, jenjang
            out.append(g.rename_axis("tanggal").reset_index())
    long = pd.concat(out, ignore_index=True)
    long["rasio"] = long["murid"] / long["guru"]
    return long[KEYS + ["tanggal", "sekolah", "murid", "guru", "rasio", "imputed"]]


def build_features(long: pd.DataFrame) -> pd.DataFrame:
    """Fitur pada bulan asal t. Lag mengikuti kalender; rolling memakai t-1 ke belakang."""
    parts = []
    for _, g in long.sort_values("tanggal").groupby(KEYS, sort=True):
        g = g.copy()
        for k in (1, 2, 3):
            g[f"rasio_lag{k}"] = g["rasio"].shift(k)
        g["perubahan_rasio"] = g["rasio"] - g["rasio_lag1"]
        g["selisih_murid"] = g["murid"].diff()
        g["selisih_guru"] = g["guru"].diff()
        past = g["rasio"].shift(1)
        for w in (3, 6):
            g[f"rasio_roll{w}_mean"] = past.rolling(w).mean()
            g[f"rasio_roll{w}_std"] = past.rolling(w).std()
        parts.append(g)
    f = pd.concat(parts, ignore_index=True)
    f["murid_per_sekolah"] = f["murid"] / f["sekolah"]
    f["guru_per_sekolah"] = f["guru"] / f["sekolah"]
    for j in JENJANG:
        f[f"jenjang_{j}"] = (f["jenjang"] == j).astype(int)
    return f


def add_horizon(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Tambahkan fitur kalender bulan target (diketahui saat prediksi)."""
    f = features.copy()
    f["tanggal_target"] = f["tanggal"] + pd.DateOffset(months=horizon)
    f["bulan_target"] = f["tanggal_target"].dt.month
    f["bulan_sin"] = np.sin(2 * np.pi * f["bulan_target"] / 12)
    f["bulan_cos"] = np.cos(2 * np.pi * f["bulan_target"] / 12)
    return f


def supervised(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Pasangkan fitur bulan t dengan rasio aktual bulan t+horizon."""
    f = add_horizon(features, horizon)
    target = features.loc[~features["imputed"], KEYS + ["tanggal", "rasio"]].rename(
        columns={"tanggal": "tanggal_target", "rasio": "target"})
    f = f[~f["imputed"]].merge(target, on=KEYS + ["tanggal_target"], how="inner")
    return f.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)


CLUSTER_FEATURES = ["rasio_sd", "rasio_smp", "rasio_mi", "rasio_mts",
                    "rasio_gabungan", "murid_per_sekolah", "cv_rasio"]


def cluster_profile(long: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Satu baris per kecamatan. Jenjang yang tidak ada dibiarkan NaN (diimputasi median)."""
    d = long[(long["tanggal"] <= pd.Timestamp(cutoff)) & (~long["imputed"])]
    idx = ["kode_kecamatan", "kecamatan"]
    s = d.groupby(idx + ["jenjang"])[["murid", "guru"]].sum()
    prof = (s["murid"] / s["guru"]).unstack().reindex(columns=JENJANG)
    prof.columns = [f"rasio_{j.lower()}" for j in JENJANG]
    month = d.groupby(idx + ["tanggal"])[["sekolah", "murid", "guru"]].sum()
    month["rasio"] = month["murid"] / month["guru"]
    agg = month.groupby(idx).agg({"sekolah": "mean", "murid": "mean", "guru": "mean", "rasio": ["mean", "std"]})
    prof["rasio_gabungan"] = agg[("murid", "mean")] / agg[("guru", "mean")]
    prof["murid_per_sekolah"] = agg[("murid", "mean")] / agg[("sekolah", "mean")]
    prof["cv_rasio"] = agg[("rasio", "std")] / agg[("rasio", "mean")]
    return prof.reset_index()
