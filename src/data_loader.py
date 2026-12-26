"""Memuat, memvalidasi, dan memfilter data untuk aplikasi."""
import pandas as pd

from . import config as C
from . import preprocessing as P


def load_clean(path=C.CLEAN_CSV) -> pd.DataFrame:
    if not path.exists():
        long = P.clean_long(P.load_raw(C.RAW_CSV))
        path.parent.mkdir(parents=True, exist_ok=True)
        long.to_csv(path, index=False)
    df = pd.read_csv(path, parse_dates=["tanggal"])
    validate(df)
    return df


def validate(df):
    needed = set(P.KEYS + ["tanggal", "sekolah", "murid", "guru", "rasio", "imputed"])
    if needed - set(df.columns):
        raise ValueError(f"Kolom data bersih tidak lengkap: {sorted(needed - set(df.columns))}")
    if df.duplicated(["kode_kecamatan", "jenjang", "tanggal"]).any():
        raise ValueError("Data bersih memiliki baris duplikat.")
    if (df[["murid", "guru"]] <= 0).any().any():
        raise ValueError("Jumlah murid dan guru harus lebih dari 0.")


def filter_data(df, years=None, jenjang=None, kecamatan=None):
    """Daftar kosong atau None berarti semua."""
    mask = pd.Series(True, index=df.index)
    if years:
        mask &= df["tanggal"].dt.year.isin(years)
    if jenjang:
        mask &= df["jenjang"].isin(jenjang)
    if kecamatan:
        mask &= df["kecamatan"].isin(kecamatan)
    return df[mask]
