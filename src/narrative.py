"""Penjelasan berbahasa sehari-hari, disusun dari angka data (tanpa LLM).

Penyebab naik/turun untuk data MASA LALU diurai dari perubahan jumlah murid dan guru.
Untuk prediksi, model hanya memperkirakan rasio, jadi penyebabnya tidak diketahui.
"""
import pandas as pd

from . import analytics_service as A

BULAN = ["", "Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus",
         "September", "Oktober", "November", "Desember"]


def num(x, d=1):
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def month(t):
    return f"{BULAN[t.month]} {t.year}"


def cause(m0, m1, g0, g1):
    """Jelaskan perubahan murid dan guru di balik perubahan rasio."""
    def part(name, a, b):
        if round(b - a) == 0:
            return f"jumlah {name} tetap {num(b, 0)}"
        return f"{name} {'bertambah' if b > a else 'berkurang'} {num(abs(b - a), 0)} (dari {num(a, 0)} menjadi {num(b, 0)})"
    text = f"{part('murid', m0, m1)} dan {part('guru', g0, g1)}"
    # keduanya searah: rasio ditentukan oleh mana yang berubah lebih cepat
    if (m1 - m0) * (g1 - g0) > 0 and m0 and g0:
        faster = "murid" if abs(m1 / m0 - 1) > abs(g1 / g0 - 1) else "guru"
        text += f" (secara persentase, jumlah {faster} berubah lebih cepat)"
    return text


def verb(diff, tol=0.05):
    return "naik" if diff > tol else "turun" if diff < -tol else "hampir tetap"


def map_text(rank):
    hi, lo = rank.iloc[0], rank.iloc[-1]
    if len(rank) == 1:
        return f"Di **{hi.kecamatan}**, satu guru rata-rata menangani **{num(hi.rasio)} murid** ({num(hi.murid, 0)} murid, {num(hi.guru, 0)} guru)."
    return (f"Makin gelap warnanya, makin banyak murid yang ditangani satu guru. Yang paling tinggi **{hi.kecamatan}**: "
            f"satu guru menangani sekitar **{num(hi.rasio)} murid** ({num(hi.murid, 0)} murid, {num(hi.guru, 0)} guru). "
            f"Yang paling rendah **{lo.kecamatan}**, sekitar **{num(lo.rasio)} murid** per guru. "
            f"Selisih keduanya {num(hi.rasio - lo.rasio)} murid per guru. Arahkan kursor ke peta untuk melihat kecamatan lain.")


def ranking_text(rank):
    top = rank.head(3)
    names = ", ".join(f"{r.kecamatan} ({num(r.rasio)})" for r in top.itertuples())
    avg = rank["murid"].sum() / rank["guru"].sum()
    return (f"Tiga teratas: **{names}**. Sebagai pembanding, angka keseluruhan data yang dipilih adalah {num(avg)}. "
            "Batang yang lebih panjang berarti guru di sana menangani lebih banyak murid.")


def trend_text(df):
    series = A.aggregate(df[~df["imputed"]], ["jenjang"])
    lines = []
    for jen, g in series.groupby("jenjang"):
        g = g.sort_values("tanggal").reset_index(drop=True)
        if len(g) < 2:
            continue
        a, b = g.iloc[0], g.iloc[-1]
        text = (f"- **{jen}** {verb(b.rasio - a.rasio)} dari {num(a.rasio)} ({month(a.tanggal)}) menjadi "
                f"{num(b.rasio)} ({month(b.tanggal)}), karena {cause(a.murid, b.murid, a.guru, b.guru)}.")
        step = g["rasio"].diff()
        i = step.abs().idxmax()
        if abs(step[i]) >= 1:
            p, q = g.iloc[i - 1], g.iloc[i]
            text += (f" Lompatan terbesar ada di {month(q.tanggal)} ({verb(step[i])} {num(abs(step[i]))}): "
                     f"{cause(p.murid, q.murid, p.guru, q.guru)}.")
        lines.append(text)
    return "\n".join(lines) or "Data terpilih belum cukup untuk melihat perubahan."


def level_text(table):
    t = table.sort_values("rasio", ascending=False)
    hi, lo = t.iloc[0], t.iloc[-1]
    text = f"Paling tinggi **{hi.jenjang}**: {num(hi.murid, 0)} murid dan {num(hi.guru, 0)} guru, jadi {num(hi.rasio)} murid per guru."
    if len(t) > 1:
        text += f" Paling rendah **{lo.jenjang}** ({num(lo.rasio)}): {num(lo.murid, 0)} murid dan {num(lo.guru, 0)} guru."
    return text


def share_text(members):
    n = members["nama_cluster"].value_counts()
    detail = ", ".join(f"{name}: {count} kecamatan" for name, count in n.sort_index().items())
    return f"Kelompok terbesar adalah **{n.index[0]}**. Rinciannya: {detail}."


def cluster_map_text(members):
    lines = [f"- **{name}**: {', '.join(sorted(g.kecamatan))}." for name, g in members.groupby("nama_cluster")]
    return "Warna menunjukkan kelompok kecamatan dengan kondisi yang mirip.\n" + "\n".join(lines)


def scatter_text(kec):
    big = kec.loc[kec["murid"].idxmax()]
    r = kec.assign(rasio=kec["murid"] / kec["guru"]).sort_values("rasio")
    return (f"Satu titik adalah satu kecamatan. Murid terbanyak ada di **{big.kecamatan}** ({num(big.murid, 0)} murid, "
            f"{num(big.guru, 0)} guru). Banyak murid belum tentu rasionya tinggi: rasio tertinggi justru "
            f"**{r.iloc[-1].kecamatan}** ({num(r.iloc[-1].rasio)}).")


FEATURE_NAMES = {"rasio_sd": "rasio SD", "rasio_smp": "rasio SMP", "rasio_mi": "rasio MI", "rasio_mts": "rasio MTs",
                 "rasio_gabungan": "rasio gabungan", "murid_per_sekolah": "murid per sekolah",
                 "cv_rasio": "naik-turun rasio antarbulan"}


def feature_text(z):
    lines = []
    for name, g in z.groupby("nama_cluster"):
        hi, lo = g.loc[g["z"].idxmax()], g.loc[g["z"].idxmin()]
        part = []
        if hi.z > 0.3:
            part.append(f"paling menonjol tinggi pada {FEATURE_NAMES[hi.fitur]}")
        if lo.z < -0.3:
            part.append(f"paling rendah pada {FEATURE_NAMES[lo.fitur]}")
        lines.append(f"- **{name}**: {' dan '.join(part) or 'dekat dengan rata-rata kota'}.")
    return "Batang ke atas berarti di atas rata-rata kota, ke bawah berarti di bawahnya.\n" + "\n".join(lines)


def forecast_text(hist, origin, table, kecamatan, jenjang, simulated=False):
    """Arti angka prediksi enam bulan."""
    now, end = float(origin["rasio"]), float(table["prediksi"].iloc[-1])
    diff = end - now
    start = "Dengan angka asumsi Anda" if simulated else f"Pada {month(origin['tanggal'])}"
    out = [f"{start}, satu guru {jenjang} di {kecamatan} menangani sekitar **{num(now)} murid**. "
           f"Pada {month(table['periode'].iloc[-1])} diperkirakan **{num(end)} murid**, "
           f"{'hampir sama' if abs(diff) < 0.5 else verb(diff) + ' ' + num(abs(diff))}."]
    if abs(diff) < 0.5:
        out.append("Selisih sekecil ini sebaiknya dibaca sebagai kondisi yang tetap.")
    elif diff < 0:
        out.append("Artinya beban tiap guru diperkirakan sedikit lebih ringan.")
    else:
        out.append("Artinya beban tiap guru diperkirakan bertambah.")

    values = [now, *table["prediksi"]]
    jumps = [(values[i + 1] - values[i], table["periode"].iloc[i]) for i in range(len(table))]
    step, when = max(jumps, key=lambda j: abs(j[0]))
    if abs(step) >= 0.5:
        text = f"Perubahan paling besar ada di {month(when)} ({verb(step)} {num(abs(step))})."
        past = hist[(~hist["imputed"].astype(bool))].set_index("tanggal")["rasio"].diff()
        same = past[(past.index.month == when.month) & (past * step > 0) & (past.abs() >= 1)]
        if len(same):
            t = same.abs().idxmax()
            row, prev = hist[hist["tanggal"] == t].iloc[0], hist[hist["tanggal"] < t].iloc[-1]
            text += (f" Kemungkinan besar model meniru kejadian {month(t)}, saat {cause(prev.murid, row.murid, prev.guru, row.guru)}. "
                     "Belum tentu hal itu terulang.")
        out.append(text)

    past_year = hist[(hist["tanggal"] <= origin["tanggal"] - pd.DateOffset(years=1)) & (~hist["imputed"].astype(bool))]
    if len(past_year) and not simulated:
        a = past_year.iloc[-1]
        out.append(f"Sebagai latar, dalam setahun terakhir rasio {verb(now - a.rasio)} dari {num(a.rasio)} menjadi "
                   f"{num(now)}, karena {cause(a.murid, origin['murid'], a.guru, origin['guru'])}.")
    out.append("Model hanya memperkirakan rasio, bukan jumlah murid atau guru, dan hasilnya belum tentu lebih tepat "
               "daripada menganggap rasio tetap.")
    return "\n\n".join(out)
