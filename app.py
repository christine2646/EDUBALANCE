"""EduBalance 2.0 - Education Analytics and Prediction System."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ai_assistant as AI
from src import analytics_service as A
from src import config as C
from src import data_loader as D
from src import preprocessing as P
from src.clustering_service import ClusteringService
from src.prediction_service import PredictionService

ROOT = Path(__file__).parent
BLUE, NAVY, SKY, TEAL, PURPLE = "#2563EB", "#172554", "#60A5FA", "#0F766E", "#8B5CF6"
JENJANG_COLOR = dict(zip(C.JENJANG, [BLUE, TEAL, PURPLE, SKY]))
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


def chart(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=48, b=8), paper_bgcolor="white",
                      plot_bgcolor="white", font=dict(family="Inter, sans-serif", color="#1E293B"),
                      legend_title_text="")
    fig.update_xaxes(gridcolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#E2E8F0")
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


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
    d = filters(df, "dash")
    k = A.kpis(d)
    kpi_row([("Kecamatan", k["kecamatan"]), ("Total murid", fmt(k["murid"])),
             ("Total guru", fmt(k["guru"])), ("Murid per guru (gabungan)", f"{k['rasio']:.2f}")])
    st.caption(f"Angka ringkas memakai bulan asli terbaru dalam filter: {k['periode']:%m/%Y}. "
               "Gabungan = total murid dibagi total guru.")
    st.info(" ".join(A.summary(d)))
    fig = px.line(A.aggregate(d[~d["imputed"]], ["jenjang"]), x="tanggal", y="rasio", color="jenjang",
                  color_discrete_map=JENJANG_COLOR, title="Tren rasio murid-guru",
                  labels={"tanggal": "", "rasio": "Murid per guru"})
    fig.update_traces(connectgaps=False)
    chart(fig)
    left, right = st.columns(2)
    with left:
        s = A.snapshot(d).groupby("jenjang", as_index=False)[["murid", "guru"]].sum()
        s["rasio"] = s["murid"] / s["guru"]
        chart(px.bar(s, x="jenjang", y="rasio", color="jenjang", color_discrete_map=JENJANG_COLOR,
                     category_orders={"jenjang": C.JENJANG}, title="Rasio per jenjang", text_auto=".1f",
                     labels={"jenjang": "", "rasio": "Murid per guru"}).update_layout(showlegend=False))
    with right:
        m = clu.results[clu.results["kecamatan"].isin(d["kecamatan"])]
        chart(px.pie(m, names="nama_cluster", hole=.55, title="Distribusi cluster", color="nama_cluster",
                     color_discrete_map=dict(zip(clu.names, CLUSTER_COLORS)),
                     category_orders={"nama_cluster": clu.names}))
    rank = A.by_kecamatan(d).head(10).iloc[::-1]
    chart(px.bar(rank, x="rasio", y="kecamatan", orientation="h", text_auto=".1f",
                 title="10 kecamatan dengan rasio tertinggi", color_discrete_sequence=[BLUE],
                 labels={"kecamatan": "", "rasio": "Murid per guru"}), 420)


def page_clustering(df, clu):
    st.caption(f"Label cluster dibentuk satu kali dari data sampai {clu.meta['data_sampai'][:7]} "
               f"dengan {clu.meta['model']} (k={clu.meta['k']}). Filter tidak melatih ulang model. "
               "Filter jenjang dan tahun mengubah statistik, bukan keanggotaan cluster.")
    d = filters(clu.with_labels(df), "clu", clu.names)
    colors = dict(zip(clu.names, CLUSTER_COLORS))
    prof = clu.profile(d)
    for col, r in zip(st.columns(len(prof)), prof.itertuples()):
        col.metric(r.nama_cluster, f"{r.anggota} kecamatan", border=True)
        col.caption(f"Rasio {r.rasio:.1f}. Rata-rata {fmt(r.rata_murid)} murid dan {fmt(r.rata_guru)} guru.")
    left, right = st.columns(2)
    with left:
        kec = A.snapshot(d).groupby(["kecamatan", "nama_cluster"], as_index=False)[["murid", "guru"]].sum()
        chart(px.scatter(kec, x="guru", y="murid", color="nama_cluster", hover_name="kecamatan",
                         color_discrete_map=colors, title="Murid dan guru per kecamatan"), 440)
    with right:
        pca, var = clu.pca()
        pca = pca[pca["kecamatan"].isin(d["kecamatan"])]
        chart(px.scatter(pca, x="PC1", y="PC2", color="nama_cluster", hover_name="kecamatan",
                         color_discrete_map=colors, title=f"Proyeksi PCA ({var.sum():.0%} varians)"), 440)
    members = clu.results[clu.results["kecamatan"].isin(d["kecamatan"])]
    long = members.melt(["kecamatan", "nama_cluster"], P.CLUSTER_FEATURES, "fitur", "nilai")
    mean = clu.results[P.CLUSTER_FEATURES].mean()
    std = clu.results[P.CLUSTER_FEATURES].std()
    long["z"] = (long["nilai"] - long["fitur"].map(mean)) / long["fitur"].map(std)
    z = long.groupby(["fitur", "nama_cluster"], as_index=False)["z"].mean()
    chart(px.bar(z, x="fitur", y="z", color="nama_cluster", barmode="group", color_discrete_map=colors,
                 title="Karakteristik cluster dibanding rata-rata kota (skor z, data pelatihan)",
                 labels={"fitur": "", "z": "Skor z"}))
    st.subheader("Anggota cluster")
    table = A.snapshot(d)[["kecamatan", "jenjang", "murid", "guru", "rasio", "nama_cluster"]]
    st.dataframe(table.sort_values(["nama_cluster", "kecamatan", "jenjang"]), hide_index=True,
                 width="stretch", column_config={"rasio": st.column_config.NumberColumn(format="%.2f")})
    with st.expander("Perbandingan model clustering"):
        st.write("Silhouette di sekitar 0,2 berarti batas antar cluster lemah. "
                 "Baca kelompok ini sebagai gambaran kasar.")
        st.dataframe(clu.comparison.round(3), hide_index=True, width="stretch")


def forecast_view(pred, hist, origin, table, label):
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
    chart(fig, 420)
    st.dataframe(table.assign(periode=table["periode"].dt.strftime("%m/%Y"),
                              prediksi=table["prediksi"].round(2)), hide_index=True, width="stretch")


def page_prediction(df, pred):
    m = pred.metrics[(pred.metrics["tahap"] == "pemilihan") & (pred.metrics["split"] == "uji")]
    m = m.set_index("model")["RMSE"]
    if m[pred.name] >= m["Baseline persistensi"]:
        st.warning(f"Pada data uji 2026, {pred.name} (RMSE {m[pred.name]:.2f}) belum lebih akurat daripada "
                   f"menganggap rasio tidak berubah (RMSE {m['Baseline persistensi']:.2f}). "
                   "Gunakan hasilnya sebagai indikasi saja.")
    options = pred.options()
    c1, c2 = st.columns(2)
    kec = c1.selectbox("Kecamatan", sorted(options))
    jen = c2.selectbox("Jenjang", options[kec])
    hist = pred.history(kec, jen)
    auto, manual, evaluation = st.tabs(["Prediksi otomatis", "Simulasi manual", "Evaluasi model"])
    with auto:
        if st.button("Jalankan prediksi", type="primary"):
            st.session_state["run"] = (kec, jen)
        if st.session_state.get("run") == (kec, jen):
            origin, table = pred.forecast(kec, jen)
            forecast_view(pred, hist, origin, table, "Rasio terakhir")
        else:
            fig = px.line(hist[~hist["imputed"]], x="tanggal", y="rasio", title="Riwayat rasio",
                          color_discrete_sequence=[BLUE], labels={"tanggal": "", "rasio": "Murid per guru"})
            chart(fig)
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
            try:
                origin, table, warnings = pred.simulate(kec, jen, murid, guru, sekolah)
                for w in warnings:
                    st.warning(w)
                st.caption("Hasil simulasi berdasarkan asumsi Anda, bukan data aktual.")
                forecast_view(pred, hist, origin, table, "Rasio asumsi")
            except ValueError as e:
                st.error(str(e))
    with evaluation:
        cols = ["model", "split", "MAE", "RMSE", "R2", "sMAPE"]
        st.dataframe(pred.metrics[pred.metrics["tahap"] == "pemilihan"][cols].round(3),
                     hide_index=True, width="stretch")
        b = pred.backtest[(pred.backtest["kecamatan"] == kec) & (pred.backtest["jenjang"] == jen)]
        if len(b):
            fig = go.Figure()
            fig.add_scatter(x=b["tanggal_target"], y=b["aktual"], name="Aktual", line=dict(color=BLUE))
            fig.add_scatter(x=b["tanggal_target"], y=b["prediksi"], name="Prediksi 6 bulan sebelumnya",
                            line=dict(color=PURPLE, dash="dash"))
            fig.update_layout(title="Uji mundur pada data 2026")
            chart(fig)
        st.caption("Angka evaluasi berasal dari model sebelum dilatih ulang dengan seluruh data.")


def page_dataset(df):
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
        st.dataframe(data.describe(include="number").T.round(2), width="stretch")
    st.subheader("Kualitas data mentah")
    left, right = st.columns(2)
    left.dataframe(P.audit(get_raw()), hide_index=True, width="stretch")
    miss = get_raw().isna().sum()
    right.dataframe(miss[miss > 0].rename("sel kosong"), width="stretch")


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
                    answer = AI.ask(q, "\n".join(context), history, st.secrets)
                    history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
                    st.rerun()
                except AI.AIError as e:
                    st.error(str(e))


# ------------------------------------------------------------------ kerangka
logo, title, about = st.columns([1.1, 2, 3], vertical_alignment="center")
logo.image(str(ROOT / "assets/logo.png"), width=170)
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
if AI.is_enabled(st.secrets if (ROOT / ".streamlit/secrets.toml").exists() else None):
    assistant(data, clustering, prediction)

{"Dashboard": lambda: page_dashboard(data, clustering),
 "Clustering": lambda: page_clustering(data, clustering),
 "Prediksi": lambda: page_prediction(data, prediction),
 "Dataset": lambda: page_dataset(data)}[page]()
