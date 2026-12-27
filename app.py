"""EduBalance 2.0 - Education Analytics and Prediction System."""
import itertools
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ai_assistant as AI
from src import analytics_service as A
from src import config as C
from src import data_loader as D
from src import narrative as N
from src import preprocessing as P
from src.clustering_service import ClusteringService
from src.prediction_service import PredictionService

ROOT = Path(__file__).parent
BLUE, NAVY, SKY, TEAL, PURPLE = "#2563EB", "#172554", "#60A5FA", "#0F766E", "#8B5CF6"
JENJANG_COLOR = dict(zip(C.JENJANG, [BLUE, TEAL, PURPLE, SKY]))
CARD_IDS = itertools.count()  # key unik untuk tiap kartu grafik
CLUSTER_COLORS = [TEAL, BLUE, PURPLE, NAVY, SKY]

st.set_page_config(page_title="EduBalance 2.0", page_icon="📘", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT / 'assets/style.css').read_text()}</style>", unsafe_allow_html=True)


@st.cache_data
def get_data():
    return D.load_clean()


@st.cache_data
def get_raw():
    return P.load_raw(C.RAW_CSV)


@st.cache_resource
def get_services():
    return ClusteringService(), PredictionService(get_data())


# Penjelasan tiap halaman: tujuan halaman dan cara membacanya.
PAGE_HELP = {
    "Dashboard": "**Gambaran umum kondisi pendidikan.** Halaman ini menjawab: berapa rasio murid-guru saat ini, "
                 "bagaimana perubahannya, dan kecamatan mana yang rasionya paling tinggi. Mulai dari filter, "
                 "baca angka ringkas, lalu grafik dari atas ke bawah. Rasio yang lebih tinggi berarti satu guru "
                 "melayani lebih banyak murid.",
    "Clustering": "**Pengelompokan kecamatan yang profilnya mirip.** Kecamatan dikelompokkan menurut rasio tiap "
                  "jenjang, rasio gabungan, murid per sekolah, dan naik-turunnya rasio bulanan. Label C0 sampai C2 "
                  "diurutkan dari rasio gabungan terendah ke tertinggi. Batas antar kelompok lemah, jadi pakai "
                  "sebagai alat eksplorasi, bukan peringkat mutu.",
    "Prediksi": "**Perkiraan rasio sampai enam bulan ke depan.** Pilih kecamatan dan jenjang. Tab Prediksi "
                "otomatis memakai data terakhir, sedangkan Simulasi manual memakai angka yang Anda isi sendiri. "
                "Penjelasan arti angkanya muncul di bawah grafik.",
    "Dataset": "**Data yang dipakai aplikasi.** Bawaannya data bersih (satu baris per kecamatan, jenjang, dan "
               "bulan). Aktifkan data mentah untuk melihat berkas asli sebelum diperbaiki. Kolom imputed bernilai "
               "True berarti baris itu diisi dari bulan sebelumnya, bukan catatan asli.",
}


@st.cache_data
def get_geojson():
    """Batas 31 kecamatan (sumber: BIG, lihat data/geospatial/SUMBER_PETA.md)."""
    geo = json.loads((ROOT / "data/geospatial/surabaya_kecamatan.geojson").read_text(encoding="utf-8"))
    for f in geo["features"]:
        f["id"] = f["properties"]["WADMKC"].replace(" ", "").lower()
    return geo


def surabaya_map(data, color, title, note, height=520, **style):
    """Peta kecamatan. data: kolom kecamatan + kolom warna. Kecamatan di luar filter tetap abu-abu."""
    geo = get_geojson()
    data = data.assign(id=data["kecamatan"].str.replace(" ", "").str.lower())
    streets = st.session_state.get(f"street_{title}", True)
    fig = px.choropleth_map(data, geojson=geo, locations="id", color=color, hover_name="kecamatan",
                            map_style="carto-positron" if streets else "white-bg", center={"lat": -7.28, "lon": 112.72}, zoom=10.4,
                            opacity=0.85, title=title, **style)
    fig.update_traces(marker_line_color="white", marker_line_width=1.2)
    others = [f["id"] for f in geo["features"] if f["id"] not in set(data["id"])]
    if others:
        fig.add_trace(go.Choroplethmap(geojson=geo, locations=others, z=[0] * len(others), showscale=False,
                                       colorscale=[[0, "#CBD5E1"], [1, "#CBD5E1"]], marker_opacity=0.45,
                                       hoverinfo="skip"))
    chart(fig, f"{note} Batas wilayah: BIG.", height)
    st.toggle("Peta jalan (perlu internet)", value=True, key=f"street_{title}")


def chart(fig, note, height=380):
    """Tampilkan grafik beserta penjelasan cara membacanya (note) dalam satu kartu."""
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=48, b=8), paper_bgcolor="white",
                      plot_bgcolor="white", font=dict(family="Inter, sans-serif", color="#1E293B"),
                      legend_title_text="")
    fig.update_xaxes(gridcolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#E2E8F0")
    with st.container(border=True, key=f"card_{next(CARD_IDS)}"):
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        st.markdown(note)


def kpi_row(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)


def fmt(n):
    return f"{n:,.0f}".replace(",", ".")


def reset(*keys):
    for k in keys:
        st.session_state[k] = []


def filters(df, prefix, extra=None):
    """Filter tahun, jenjang, kecamatan (dan opsional cluster). Kosong = semua."""
    specs = [("tahun", "Tahun", sorted(df["tanggal"].dt.year.unique().tolist())),
             ("jenjang", "Jenjang", C.JENJANG),
             ("kec", "Kecamatan", sorted(df["kecamatan"].unique()))]
    if extra:
        specs.append(("cluster", "Cluster", extra))
    keys = [f"{prefix}_{s[0]}" for s in specs]
    picked = [col.multiselect(label, opts, key=key, placeholder="Semua")
              for col, key, (_, label, opts) in zip(st.columns(len(specs)), keys, specs)]
    st.button("Reset filter", key=f"{prefix}_reset", on_click=reset, args=keys)
    out = D.filter_data(df, *picked[:3])
    if extra and picked[3]:
        out = out[out["nama_cluster"].isin(picked[3])]
    if out.empty:
        st.info("Tidak ada data untuk kombinasi filter ini. Kurangi pilihan atau tekan Reset filter.")
        st.stop()
    return out


# ------------------------------------------------------------------ halaman
def page_dashboard(df, clu):
    """Filter, 4 KPI, ringkasan otomatis, tren, rasio per jenjang, distribusi cluster, 10 teratas."""
    d = filters(df, "dash")
    k = A.kpis(d)
    kpi_row([("Kecamatan", k["kecamatan"]), ("Total murid", fmt(k["murid"])),
             ("Total guru", fmt(k["guru"])), ("Murid per guru (gabungan)", f"{k['rasio']:.2f}")])
    st.caption(f"Angka ringkas memakai bulan asli terbaru dalam filter: {k['periode']:%m/%Y}. "
               "Gabungan = total murid dibagi total guru.")
    st.info(" ".join(A.summary(d)))
    ranking = A.by_kecamatan(d)
    left, right = st.columns([1.7, 1])
    with left:
        surabaya_map(ranking.round({"rasio": 2}), "rasio", "Peta rasio murid-guru Kota Surabaya",
                     N.map_text(ranking),
                     color_continuous_scale=["#D1FAE5", "#5EEAD4", "#2563EB", "#6D28D9", "#3B0764"],
                     hover_data={"id": False, "murid": ":,.0f", "guru": ":,.0f", "rasio": ":.2f"},
                     labels={"rasio": "Rasio", "murid": "Murid", "guru": "Guru"})
    with right:
        top = ranking.head(10).iloc[::-1]
        chart(px.bar(top, x="rasio", y="kecamatan", orientation="h", text_auto=".1f",
                     title="10 rasio tertinggi", color_discrete_sequence=[BLUE],
                     labels={"kecamatan": "", "rasio": "Murid per guru"}),
              N.ranking_text(ranking), 520)
    fig = px.line(A.aggregate(d[~d["imputed"]], ["jenjang"]), x="tanggal", y="rasio", color="jenjang",
                  color_discrete_map=JENJANG_COLOR, title="Tren rasio murid-guru",
                  labels={"tanggal": "", "rasio": "Murid per guru"})
    fig.update_traces(connectgaps=False)
    chart(fig, N.trend_text(d))
    left, right = st.columns(2)
    with left:
        s = A.snapshot(d).groupby("jenjang", as_index=False)[["murid", "guru"]].sum()
        s["rasio"] = s["murid"] / s["guru"]
        chart(px.bar(s, x="jenjang", y="rasio", color="jenjang", color_discrete_map=JENJANG_COLOR,
                     category_orders={"jenjang": C.JENJANG}, title="Rasio per jenjang", text_auto=".1f",
                     labels={"jenjang": "", "rasio": "Murid per guru"}).update_layout(showlegend=False),
              N.level_text(s))
    with right:
        m = clu.results[clu.results["kecamatan"].isin(d["kecamatan"])]
        chart(px.pie(m, names="nama_cluster", hole=.55, title="Distribusi cluster", color="nama_cluster",
                     color_discrete_map=dict(zip(clu.names, CLUSTER_COLORS)),
                     category_orders={"nama_cluster": clu.names}),
              N.share_text(m))


def page_clustering(df, clu):
    """Label dibaca dari outputs/cluster_results.csv; filter tidak melatih ulang model."""
    st.caption(f"Label cluster dibentuk satu kali dari data sampai {clu.meta['data_sampai'][:7]} "
               f"dengan {clu.meta['model']} (k={clu.meta['k']}). Filter tidak melatih ulang model. "
               "Filter jenjang dan tahun mengubah statistik, bukan keanggotaan cluster.")
    d = filters(clu.with_labels(df), "clu", clu.names)
    colors = dict(zip(clu.names, CLUSTER_COLORS))
    prof = clu.profile(d)
    for col, r in zip(st.columns(len(prof)), prof.itertuples()):
        col.metric(r.nama_cluster, f"{r.anggota} kecamatan", border=True)
        col.caption(f"Rasio {r.rasio:.1f}. Rata-rata {fmt(r.rata_murid)} murid dan {fmt(r.rata_guru)} guru.")
    members = clu.results[clu.results["kecamatan"].isin(d["kecamatan"])]
    surabaya_map(members[["kecamatan", "nama_cluster"]], "nama_cluster", "Peta cluster kecamatan",
                 N.cluster_map_text(members),
                 color_discrete_map=colors, category_orders={"nama_cluster": clu.names},
                 hover_data={"id": False}, labels={"nama_cluster": "Cluster"})
    left, right = st.columns(2)
    with left:
        kec = A.snapshot(d).groupby(["kecamatan", "nama_cluster"], as_index=False)[["murid", "guru"]].sum()
        chart(px.scatter(kec, x="guru", y="murid", color="nama_cluster", hover_name="kecamatan",
                         color_discrete_map=colors, title="Murid dan guru per kecamatan"),
              N.scatter_text(kec), 440)
    with right:
        pca, var = clu.pca()
        pca = pca[pca["kecamatan"].isin(d["kecamatan"])]
        chart(px.scatter(pca, x="PC1", y="PC2", color="nama_cluster", hover_name="kecamatan",
                         color_discrete_map=colors, title=f"Proyeksi PCA ({var.sum():.0%} varians)"),
              "Tujuh fitur diringkas menjadi dua sumbu. Titik berdekatan berarti profilnya mirip. Sumbu PC1 dan "
              f"PC2 tidak punya satuan, dan grafik ini hanya menangkap {var.sum():.0%} informasi.", 440)
    members = clu.results[clu.results["kecamatan"].isin(d["kecamatan"])]
    long = members.melt(["kecamatan", "nama_cluster"], P.CLUSTER_FEATURES, "fitur", "nilai")
    mean = clu.results[P.CLUSTER_FEATURES].mean()
    std = clu.results[P.CLUSTER_FEATURES].std()
    long["z"] = (long["nilai"] - long["fitur"].map(mean)) / long["fitur"].map(std)
    z = long.groupby(["fitur", "nama_cluster"], as_index=False)["z"].mean()
    chart(px.bar(z, x="fitur", y="z", color="nama_cluster", barmode="group", color_discrete_map=colors,
                 title="Karakteristik cluster dibanding rata-rata kota (skor z, data pelatihan)",
                 labels={"fitur": "", "z": "Skor z"}),
          N.feature_text(z))
    st.subheader("Anggota cluster")
    st.caption("Kondisi bulan terbaru dalam filter, per kecamatan dan jenjang. Klik judul kolom untuk mengurutkan.")
    table = A.snapshot(d)[["kecamatan", "jenjang", "murid", "guru", "rasio", "nama_cluster"]]
    st.dataframe(table.sort_values(["nama_cluster", "kecamatan", "jenjang"]), hide_index=True,
                 width="stretch", column_config={"rasio": st.column_config.NumberColumn(format="%.2f")})


def ai_explanation(explanation, table, key):
    """Penjelasan tambahan dari AI berdasarkan angka yang sama."""
    saved = st.session_state.setdefault("ai_explain", {})
    if st.button("Jelaskan dengan AI", key=f"btn_{key}"):
        question = ("Jelaskan hasil prediksi enam bulan ini untuk pembaca awam: angka tiap bulan, artinya, dan "
                    "hal yang perlu diperhatikan. Pakai kalimat pendek dan sehari-hari, maksimal 150 kata.")
        context = explanation + "\n\nPrediksi per bulan:\n" + table.to_csv(index=False)
        try:
            with st.spinner("Menyusun penjelasan..."):
                saved[key] = AI.ask(question, context, secrets=secrets())
        except AI.AIError as e:
            st.error(str(e))
    if key in saved:
        with st.container(border=True, key=f"card_ai_{key}"):
            st.markdown("**Penjelasan AI**")
            st.markdown(saved[key])


def forecast_view(pred, hist, origin, table, label, kecamatan, jenjang):
    last, end = origin["rasio"], table["prediksi"].iloc[-1]
    kpi_row([(f"{label} ({origin['tanggal']:%m/%Y})", f"{last:.2f}"),
             (f"Prediksi {table['periode'].iloc[-1]:%m/%Y}", f"{end:.2f}"),
             ("Perubahan estimasi", f"{end - last:+.2f}")])
    h = hist[~hist["imputed"]]
    h = h[h["tanggal"] < origin["tanggal"]]
    fig = go.Figure()
    fig.add_scatter(x=[*h["tanggal"], origin["tanggal"]], y=[*h["rasio"], last], name="Aktual"
                    if label == "Rasio terakhir" else "Riwayat dan asumsi", line=dict(color=BLUE, width=3))
    fig.add_scatter(x=[origin["tanggal"], *table["periode"]], y=[last, *table["prediksi"]],
                    name="Prediksi", line=dict(color=PURPLE, width=3, dash="dash"))
    fig.update_layout(title="Riwayat dan prediksi enam bulan", yaxis_title="Murid per guru")
    chart(fig, "Garis biru adalah data yang sudah terjadi, garis ungu putus-putus adalah perkiraan.", 420)
    explanation = N.forecast_text(hist, origin, table, kecamatan, jenjang, simulated=label == "Rasio asumsi")
    with st.container(border=True, key=f"card_{next(CARD_IDS)}"):
        st.markdown("#### Apa arti angka ini?")
        st.markdown(explanation)
    st.dataframe(pd.DataFrame({"Bulan ke": table["bulan_ke"],
                               "Periode": [N.month(t) for t in table["periode"]],
                               "Perkiraan murid per guru": table["prediksi"].round(2)}),
                 hide_index=True, width="stretch")
    if AI.is_enabled(secrets()):
        ai_explanation(explanation, table, f"{kecamatan}_{jenjang}_{origin['rasio']:.3f}_{end:.3f}".replace(" ", "_"))


def page_prediction(df, pred):
    """Tiga tab: prediksi otomatis, simulasi manual, dan evaluasi model."""
    options = pred.options()
    c1, c2 = st.columns(2)
    kec = c1.selectbox("Kecamatan", sorted(options))
    jen = c2.selectbox("Jenjang", options[kec])
    hist = pred.history(kec, jen)
    auto, manual = st.tabs(["Prediksi otomatis", "Simulasi manual"])
    with auto:
        if st.button("Jalankan prediksi", type="primary"):
            st.session_state["run"] = (kec, jen)
        if st.session_state.get("run") == (kec, jen):
            origin, table = pred.forecast(kec, jen)
            forecast_view(pred, hist, origin, table, "Rasio terakhir", kec, jen)
        else:
            fig = px.line(hist[~hist["imputed"]], x="tanggal", y="rasio", title="Riwayat rasio",
                          color_discrete_sequence=[BLUE], labels={"tanggal": "", "rasio": "Murid per guru"})
            chart(fig, "Riwayat rasio dari catatan asli. Tekan Jalankan prediksi untuk menambahkan perkiraan.")
    with manual:
        st.write("Angka yang Anda isi menggantikan data bulan terakhir. Riwayat sebelumnya tetap dipakai "
                 "untuk fitur lag dan rata-rata bergulir.")
        base = hist[~hist["imputed"]].iloc[-1]
        with st.form(f"sim_{kec}_{jen}"):
            a, b, c = st.columns(3)
            murid = a.number_input("Jumlah murid", min_value=1, value=int(base["murid"]), step=10)
            guru = b.number_input("Jumlah guru", min_value=1, value=int(base["guru"]), step=1)
            sekolah = c.number_input("Jumlah sekolah", min_value=1, value=int(base["sekolah"]), step=1)
            go_ = st.form_submit_button("Hitung Simulasi", type="primary")
        if go_:
            st.session_state["sim"] = (kec, jen, murid, guru, sekolah)
        if st.session_state.get("sim", ())[:2] == (kec, jen):
            murid, guru, sekolah = st.session_state["sim"][2:]
            try:
                origin, table, warnings = pred.simulate(kec, jen, murid, guru, sekolah)
                for w in warnings:
                    st.warning(w)
                st.caption("Hasil simulasi berdasarkan asumsi Anda, bukan data aktual.")
                forecast_view(pred, hist, origin, table, "Rasio asumsi", kec, jen)
            except ValueError as e:
                st.error(str(e))


def page_dataset(df):
    """Tabel dengan filter, unduhan CSV, statistik deskriptif, dan audit data mentah."""
    raw_mode = st.toggle("Tampilkan data mentah")
    c1, c2, c3 = st.columns(3)
    search = c1.text_input("Cari kecamatan")
    jen = c2.multiselect("Jenjang", C.JENJANG, placeholder="Semua", disabled=raw_mode)
    lo, hi = df["tanggal"].min().date(), df["tanggal"].max().date()
    period = c3.date_input("Periode", (lo, hi), min_value=lo, max_value=hi)
    if len(period) != 2:
        st.info("Pilih tanggal awal dan akhir.")
        return
    if raw_mode:
        data = get_raw().copy()
        when = pd.to_datetime(dict(year=data["tahun"], month=data["periode"].str.lower().map(C.BULAN), day=1))
    else:
        data = D.filter_data(df, jenjang=jen)
        when = data["tanggal"]
    keep = when.between(pd.Timestamp(period[0]).replace(day=1), pd.Timestamp(period[1]))
    keep &= data["kecamatan"].str.contains(search.strip(), case=False, regex=False)
    data = data[keep]
    st.caption(f"{fmt(len(data))} baris")
    st.dataframe(data, hide_index=True, width="stretch", height=420)
    st.download_button("Unduh CSV", data.to_csv(index=False).encode("utf-8-sig"),
                       "edubalance_filter.csv", "text/csv", type="primary", disabled=data.empty)
    st.subheader("Statistik deskriptif")
    if len(data):
        st.caption("count: jumlah data, mean: rata-rata, std: sebaran, min dan max: nilai terkecil dan "
                   "terbesar, 25%/50%/75%: kuartil.")
        st.dataframe(data.describe(include="number").T.round(2), width="stretch")
    st.subheader("Kualitas data mentah")
    st.caption("Kiri: masalah yang ditemukan pada berkas asli. Kanan: jumlah sel kosong per kolom.")
    left, right = st.columns(2)
    left.dataframe(P.audit(get_raw()), hide_index=True, width="stretch")
    miss = get_raw().isna().sum()
    right.dataframe(miss[miss > 0].rename("sel kosong"), width="stretch")


def secrets():
    """st.secrets bila ada (lokal maupun Streamlit Cloud), selain itu None."""
    try:
        len(st.secrets)
        return st.secrets
    except Exception:
        return None


def assistant(df, clu, pred):
    """Tombol mengambang. Hanya dipanggil bila fitur diaktifkan."""
    with st.container(key="ai_fab"):
        with st.popover("Tanya AI"):
            history = st.session_state.setdefault("chat", [])
            names = st.multiselect("Kecamatan yang dibahas", sorted(df["kecamatan"].unique()), max_selections=3)
            for msg in history[-6:]:
                st.chat_message(msg["role"]).write(msg["content"])
            with st.form("ai_form", clear_on_submit=True):
                q = st.text_input("Pertanyaan")
                sent = st.form_submit_button("Kirim")
            if sent and q.strip():
                context = [*A.summary(df), "Profil cluster:", clu.profile(clu.with_labels(df)).to_csv(index=False)]
                for name in names:
                    row = clu.results[clu.results["kecamatan"] == name].iloc[0]
                    context.append(f"{name} termasuk {row['nama_cluster']}.")
                    for jen in pred.options()[name]:
                        try:
                            origin, table = pred.forecast(name, jen)
                            context.append(f"{name} {jen}: rasio {origin['rasio']:.2f}, prediksi "
                                           f"{table['periode'].iloc[-1]:%m/%Y} {table['prediksi'].iloc[-1]:.2f}.")
                        except ValueError:
                            pass
                try:
                    answer = AI.ask(q, "\n".join(context), history, secrets())
                    history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
                    st.rerun()
                except AI.AIError as e:
                    st.error(str(e))


# ------------------------------------------------------------------ kerangka
with st.container(key="hero"):
    logo, title, about = st.columns([1.1, 2, 3], vertical_alignment="center")
    with logo.container(key="logo"):
        st.image(str(ROOT / "assets/logo.png"), width=165)
    title.title("Pengelolaan EduBalance")
    about.markdown("<div class='about'>EduBalance membaca ketimpangan rasio murid-guru antar kecamatan "
                   "di Kota Surabaya dan memperkirakan arahnya enam bulan ke depan. Rasio menggambarkan "
                   "ketersediaan guru, bukan mutu pendidikan.</div>", unsafe_allow_html=True)

try:
    data = get_data()
    clustering, prediction = get_services()
except FileNotFoundError as e:
    st.error(f"Berkas belum ada: {e.filename}. Jalankan notebook 01, 02, dan 03 terlebih dahulu.")
    st.stop()

page = st.radio("Menu", ["Dashboard", "Clustering", "Prediksi", "Dataset"], horizontal=True,
                label_visibility="collapsed", key="nav")
if AI.is_enabled(secrets()):
    assistant(data, clustering, prediction)

with st.container(key=f"help_{page}"):
    st.markdown(PAGE_HELP[page])

{"Dashboard": lambda: page_dashboard(data, clustering),
 "Clustering": lambda: page_clustering(data, clustering),
 "Prediksi": lambda: page_prediction(data, prediction),
 "Dataset": lambda: page_dataset(data)}[page]()