"""Menyusun data ringkas untuk AI Assistant.

Semua angka dihitung di sini (Python), sehingga AI tinggal membaca dan menjelaskan, tidak menghitung sendiri.
"""
from . import analytics_service as A
from . import config as C


def _ratio(d):
    return d["murid"].sum() / d["guru"].sum()


def build_context(df, clu, pred) -> str:
    now = A.snapshot(df)
    latest = now["tanggal"].max()
    kec = A.by_kecamatan(df)
    out = [f"Data: {df['kecamatan'].nunique()} kecamatan Kota Surabaya, jenjang SD/SMP/MI/MTs, "
           f"{df['tanggal'].min():%m/%Y} sampai {latest:%m/%Y}. Rasio = murid per guru.",
           "",
           f"KONDISI KOTA {latest:%m/%Y}",
           f"Rasio gabungan (total murid/total guru): {_ratio(now):.2f}. Murid {now['murid'].sum():.0f}, "
           f"guru {now['guru'].sum():.0f}, sekolah {now['sekolah'].sum():.0f}.",
           f"Rata-rata sederhana rasio antar kecamatan: {kec['rasio'].mean():.2f}; median {kec['rasio'].median():.2f}."]
    for jen in C.JENJANG:
        d = now[now["jenjang"] == jen]
        if d.empty:
            continue
        hi, lo = d.loc[d["rasio"].idxmax()], d.loc[d["rasio"].idxmin()]
        out.append(f"{jen}: rasio kota {_ratio(d):.2f} (murid {d['murid'].sum():.0f}, guru {d['guru'].sum():.0f}); "
                   f"tertinggi {hi.kecamatan} {hi.rasio:.2f}, terendah {lo.kecamatan} {lo.rasio:.2f}.")

    out += ["", "TREN KOTA PER TAHUN (bulan asli terakhir tiap tahun): tahun;jenjang;murid;guru;rasio"]
    city = A.aggregate(df[~df["imputed"]], ["jenjang"])
    last = city.sort_values("tanggal").groupby([city["tanggal"].dt.year, "jenjang"]).tail(1)
    out += [f"{r.tanggal:%m/%Y};{r.jenjang};{r.murid:.0f};{r.guru:.0f};{r.rasio:.2f}"
            for r in last.itertuples()]

    cluster = clu.results.set_index("kecamatan")["nama_cluster"]
    out += ["", f"PER KECAMATAN {latest:%m/%Y}: nama | cluster | rasio gabungan | "
                "tiap jenjang: rasio (murid/guru) > perkiraan 6 bulan"]
    options = pred.options()
    for r in kec.itertuples():
        parts = []
        for jen in options.get(r.kecamatan, []):
            row = now[(now["kecamatan"] == r.kecamatan) & (now["jenjang"] == jen)]
            if row.empty:
                continue
            row = row.iloc[0]
            text = f"{jen} {row.rasio:.1f} ({row.murid:.0f}/{row.guru:.0f})"
            try:
                text += f" > {pred.forecast(r.kecamatan, jen)[1]['prediksi'].iloc[-1]:.1f}"
            except ValueError:
                pass
            parts.append(text)
        out.append(f"{r.kecamatan} | {cluster.get(r.kecamatan, '-')} | {r.rasio:.2f} | {', '.join(parts)}")

    out += ["", "CATATAN",
            "- Prediksi dari Random Forest; belum tentu lebih akurat daripada menganggap rasio tetap. "
            "Penurunan tajam pada Februari bisa meniru lonjakan guru Februari 2025.",
            "- Cluster dari K-Means (data sampai 2024); pemisahan antar cluster lemah.",
            "- Data tidak memuat mutu pendidikan, anggaran, kepadatan penduduk, atau data per sekolah."]
    return "\n".join(out)
