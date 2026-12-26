"""Statistik dan ringkasan otomatis berbasis Python (tanpa LLM)."""
import pandas as pd


def aggregate(df, by):
    """Total per kelompok dan bulan; rasio = total murid / total guru."""
    g = df.groupby(by + ["tanggal"], as_index=False)[["sekolah", "murid", "guru"]].sum()
    g["rasio"] = g["murid"] / g["guru"]
    return g


def snapshot(df):
    """Baris pada bulan terbaru yang bukan isian; jika semua isian, bulan terbaru apa adanya."""
    real = df[~df["imputed"]]
    base = real if len(real) else df
    return base[base["tanggal"] == base["tanggal"].max()]


def kpis(df):
    s = snapshot(df)
    return {"periode": s["tanggal"].max(), "kecamatan": s["kecamatan"].nunique(),
            "murid": int(s["murid"].sum()), "guru": int(s["guru"].sum()),
            "rasio": s["murid"].sum() / s["guru"].sum()}


def by_kecamatan(df):
    g = snapshot(df).groupby("kecamatan")[["murid", "guru"]].sum()
    g["rasio"] = g["murid"] / g["guru"]
    return g.sort_values("rasio", ascending=False).reset_index()


def summary(df):
    k, rank = kpis(df), by_kecamatan(df)
    out = [f"Pada {k['periode']:%m/%Y}, rasio gabungan data terpilih adalah {k['rasio']:.1f} murid per guru."]
    if len(rank) > 1:
        hi, lo = rank.iloc[0], rank.iloc[-1]
        out.append(f"Rasio tertinggi ada di {hi.kecamatan} ({hi.rasio:.1f}) dan terendah di "
                   f"{lo.kecamatan} ({lo.rasio:.1f}).")
    series = aggregate(df[~df["imputed"]], [])
    target = k["periode"] - pd.DateOffset(years=1)
    before = series[series["tanggal"] == target]
    if len(before):
        diff = k["rasio"] - before["rasio"].iloc[0]
        arah = "naik" if diff > 0.05 else "turun" if diff < -0.05 else "relatif tetap"
        out.append(f"Dibanding {target:%m/%Y}, rasio {arah} ({diff:+.2f}).")
    return out


def compare_kecamatan(df, names):
    s = snapshot(df[df["kecamatan"].isin(names)])
    return s.pivot_table(index="kecamatan", columns="jenjang", values="rasio")
