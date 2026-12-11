"""
ClusterEvolve: dashboard penentuan jumlah cluster optimal dengan GA, SA, dan basis K-Means/PAM.
Jalankan dengan:  streamlit run app.py
"""
import io
import json
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from clusterevolve_core import (
    BENCHMARK, CONFIG_NAMES, LABEL_CANDIDATES, SCENARIOS, Evaluator, KMeans, PCA, Problem, StandardScaler,
    classic_k, default_init_method, evaluate_partition, generate_benchmark, generate_scenario, hopkins,
    load_sipu, load_wine_data, make_initial, run_ga, run_sa,
)

st.set_page_config(page_title="ClusterEvolve", page_icon="🧭", layout="wide")

WARNA = {"GA-KMeans": "#1d5c80", "GA-PAM": "#5fa8c8", "SA-KMeans": "#a8551b",
         "SA-PAM": "#2e8b6e", "Klasik (Silhouette sweep)": "#7d8a91"}
URUTAN = list(WARNA)
PALET = px.colors.qualitative.Bold + px.colors.qualitative.Safe
DATA_PATH = os.environ.get("DATA_PATH", "/kaggle/input/datasets/agustinadwihartati/datset")
WINE_PATH = os.environ.get("WINE_PATH", DATA_PATH)
HASIL_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil", "ringkasan_dashboard.json")
DATA_BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_benchmark")
LINK_BENCH = "https://cs.uef.fi/sipu/datasets/"
SUMBER = {"wine": "Data nyata: Wine (UCI, 178 × 13)", "S1": "Simulasi S1: terpisah",
          "S2": "Simulasi S2: tumpang tindih", "S3": "Simulasi S3: tak seimbang",
          "S4": "Simulasi S4: outlier",
          **{nm: f"Benchmark {nm}: {cfg['nama']}" for nm, cfg in BENCHMARK.items()},
          "upload": "Unggah CSV sendiri"}
INISIASI = {"bawaan": "Bawaan (k-means++ untuk K-Means, medoid acak untuk PAM)",
            "acak": "Acak", "kmeans++": "k-means++", "ward": "Hierarki Ward"}

st.markdown("""
<style>
.block-container{padding-top:1.6rem}
div[data-testid="stMetricValue"]{font-size:2.1rem;font-weight:800}
.peringatan{background:#fff1d6;color:#13242e;border-radius:10px;padding:8px 12px;margin:6px 0;font-size:0.92rem}
.aman{background:#d7eef5;color:#13242e;border-radius:10px;padding:8px 12px;margin:6px 0;font-size:0.92rem}
table.mx{border-collapse:separate;border-spacing:8px;width:100%}
table.mx td{border:1px solid #d9e3e6;border-radius:12px;padding:10px 12px}
table.mx td.best{border:2px solid #d6127e}
table.mx th{text-align:left;color:#4d6470;font-weight:600}
</style>""", unsafe_allow_html=True)


def kotak(teks, jenis="peringatan"):
    st.markdown(f'<div class="{jenis}">{teks}</div>', unsafe_allow_html=True)


def f3(v, d=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}".replace(".", ",")


# =============================================================== DATA
@st.cache_data(show_spinner=False)
def data_wine():
    X, y, sumber, info = load_wine_data(WINE_PATH)
    return X, y, sumber, info


@st.cache_data(show_spinner="Memuat data benchmark SIPU…")
def data_benchmark():
    out = {}
    for f in sorted({c["file"] for c in BENCHMARK.values()}):
        X, y, _ = load_sipu(f, [DATA_PATH, DATA_BENCH, "/kaggle/input"], cache_dir=DATA_BENCH)
        out[f] = (X, y)
    return out


def siapkan_data(src, dseed, upload, label_col):
    """Kembalikan dict: X (DataFrame numerik), y (array/None), nama, k_true, pesan validasi."""
    pesan = []
    if src == "wine":
        X, y, sumber, info = data_wine()
        pesan.append(("aman", f"Wine: 178 sampel, 13 variabel kimia, label 3 kultivar ({info}). "
                              f"Sumber: {os.path.basename(str(sumber))}."))
        return dict(X=X.reset_index(drop=True), y=y, nama="Wine", k_true=3 if y is not None else None, pesan=pesan)
    if src in SCENARIOS:
        Xa, y, mix = generate_scenario(src, int(dseed))
        cfg = SCENARIOS[src]
        teks = (f"Data simulasi {src} ({cfg['nama']}): campuran normal 4 cluster, p = 5, "
                f"ω̄ tercapai = {mix['bar_omega']:.4f}")
        if cfg["out_frac"]:
            teks += f", {int((y < 0).sum())} outlier (ARI dihitung tanpa outlier)"
        if cfg["pi_low"] < 1:
            teks += ", proporsi " + " / ".join(f"{v:.2f}" for v in mix["pi"])
        pesan.append(("aman", teks + "."))
        return dict(X=pd.DataFrame(Xa, columns=[f"x{j + 1}" for j in range(Xa.shape[1])]), y=y,
                    nama=f"Simulasi {src}", k_true=4, pesan=pesan)
    if src in BENCHMARK:
        cfg = BENCHMARK[src]
        Xa, y = generate_benchmark(src, int(dseed), data_benchmark())
        Xf, yf = data_benchmark()[cfg["file"]]
        teks = (f"Instance benchmark SIPU ({cfg['nama']}): data asli n = {len(yf)}, k = {len(np.unique(yf))}; "
                f"dipakai subsampel bertingkat n = {int((y >= 0).sum())}")
        if cfg["out_frac"]:
            teks += f" + {int((y < 0).sum())} outlier sisipan (ARI dihitung tanpa outlier)"
        pesan.append(("aman", teks + f". Sumber: {LINK_BENCH}"))
        return dict(X=pd.DataFrame(Xa, columns=["x1", "x2"]), y=y, nama=f"Benchmark {src}",
                    k_true=int(len(np.unique(y[y >= 0]))), pesan=pesan)
    # ---- unggahan
    upload.seek(0)
    df = pd.read_csv(upload, sep=None, engine="python")
    y = None
    if label_col and label_col in df.columns:
        y_raw = df[label_col]
        df = df.drop(columns=[label_col])
    else:
        y_raw = None
    num = df.select_dtypes("number")
    non = [c for c in df.columns if c not in num.columns]
    if non:
        pesan.append(("peringatan", f"Kolom non-numerik diabaikan: {', '.join(map(str, non))}."))
    ok = num.notna().all(axis=1)
    if (~ok).sum():
        pesan.append(("peringatan", f"{int((~ok).sum())} baris punya nilai hilang dan dikeluarkan."))
    num = num[ok]
    if y_raw is not None:
        y_raw = y_raw[ok]
    konstan = [c for c in num.columns if num[c].nunique() <= 1]
    if konstan:
        pesan.append(("peringatan", f"Kolom konstan dikeluarkan: {', '.join(map(str, konstan))}."))
        num = num.drop(columns=konstan)
    if len(num) > 2000:
        idx = np.sort(np.random.default_rng(7).choice(len(num), 2000, replace=False))
        num = num.iloc[idx]
        y_raw = None if y_raw is None else y_raw.iloc[idx]
        pesan.append(("peringatan", "n lebih dari 2.000: Silhouette tumbuh sebanding n², jadi diambil sampel acak 2.000 baris."))
    if y_raw is not None:
        y = pd.factorize(y_raw.astype(str), sort=True)[0]
    return dict(X=num.reset_index(drop=True), y=y, nama=getattr(upload, "name", "CSV"),
                k_true=None if y is None else int(len(np.unique(y))), pesan=pesan)


def perkiraan_detik(n, n_config, budget, init):
    t = n_config * budget * (1.5e-9 * n * n + 1.5e-4) + 0.5
    if init == "ward":
        t += 2e-8 * n ** 2
    return t


# =============================================================== ANALISIS
def analisis(X, y, methods, bases, init, Kmax, seed, budget, progress=None, ga_par=None, sa_par=None):
    """Satu kali analisis: semua konfigurasi terpilih dari titik awal yang sama."""
    prob = Problem(X, Kmax or None)
    k0 = int(np.random.default_rng(seed).integers(2, prob.Kmax + 1))
    plan = [(a, b) for b in bases for a in methods]
    hasil, awal = [], {}
    for i, (algo, basis) in enumerate(plan):
        nama = CONFIG_NAMES[(algo, basis)]
        if progress:
            progress((i + 0.05) / (len(plan) + 1), f"Menjalankan {nama}…")
        method = default_init_method(basis) if init == "bawaan" else init
        if basis not in awal:
            sol = make_initial(prob, k0, method, basis, np.random.default_rng(seed + 10_000))
            cek = sol.copy()
            Evaluator(prob, basis, 1)(cek)            # rapikan solusi awal untuk ditampilkan
            awal[basis] = (sol, cek)
        sol, cek = awal[basis]
        rng = np.random.default_rng([seed, 1 if algo == "GA" else 2, 1 if basis == "kmeans" else 2])
        t0 = time.perf_counter()
        if algo == "GA":
            ev, info = run_ga(prob, basis, sol.copy(), rng, method, budget, **(ga_par or {}))
        else:
            ev, info = run_sa(prob, basis, sol.copy(), rng, budget, **(sa_par or {}))
        lab = ev.best.labels
        r = dict(nama=nama, algo=algo, basis=basis, k=ev.best.k, sil=float(ev.best_fit), labels=lab,
                 waktu=time.perf_counter() - t0, n_eval=ev.n_eval, kurva=np.array(ev.hist_best),
                 k_best=np.array(ev.hist_k_best), k_cur=np.array(ev.hist_k_cur),
                 k_awal=cek.k, sil_awal=float(cek.fit), labels_awal=cek.labels, info=info,
                 ukuran=np.bincount(lab))
        r.update(evaluate_partition(X, lab, y))
        r["ext_awal"] = evaluate_partition(X, cek.labels, y)
        hasil.append(r)
    if progress:
        progress(len(plan) / (len(plan) + 1), "Pembanding klasik (Silhouette, Elbow, Gap)…")
    kl = classic_k(X, prob.Kmax, seed=seed, with_gap=True, B=5)
    lab_kl = KMeans(kl["k_silhouette"], n_init=5, random_state=seed).fit_predict(X)
    kl.update(eval_klasik=evaluate_partition(X, lab_kl, y), labels=lab_kl, ukuran=np.bincount(lab_kl))
    pca = PCA(2).fit(X)
    return dict(Kmax=prob.Kmax, k0=k0, konfig=hasil, klasik=kl, pca=pca.transform(X),
                pca_var=pca.explained_variance_ratio_, budget=budget)


def jalankan_ulang(X, init, Kmax, seed, budget, algo, basis, N, progress=None, ga_par=None, sa_par=None):
    prob = Problem(X, Kmax or None)
    method = default_init_method(basis) if init == "bawaan" else init
    out = []
    for r in range(N):
        if progress:
            progress(r / N, f"Jalan {r + 1} dari {N}")
        s = seed + 1000 + r
        k0 = int(np.random.default_rng(s).integers(2, prob.Kmax + 1))
        sol = make_initial(prob, k0, method, basis, np.random.default_rng(s + 10_000))
        rng = np.random.default_rng([s, 1 if algo == "GA" else 2, 1 if basis == "kmeans" else 2])
        ev, _ = (run_ga(prob, basis, sol, rng, method, budget, **(ga_par or {})) if algo == "GA"
                 else run_sa(prob, basis, sol, rng, budget, **(sa_par or {})))
        out.append(dict(jalan=r + 1, k_awal=k0, k=ev.best.k, silhouette=ev.best_fit))
    return pd.DataFrame(out)


# =============================================================== SIDEBAR (1 · INPUT)
with st.sidebar:
    st.header("1 · Input dan pengaturan")
    src = st.selectbox("Sumber data", list(SUMBER), format_func=SUMBER.get)
    dseed, upload, label_col = 1, None, None
    if src in SCENARIOS or src in BENCHMARK:
        dseed = st.number_input("Seed data simulasi / subsampel benchmark", value=1, step=1)
    if src == "upload":
        upload = st.file_uploader("File CSV (baris pertama = nama kolom)", type=["csv", "txt"])
        if upload is not None:
            upload.seek(0)
            kolom = list(pd.read_csv(upload, sep=None, engine="python", nrows=5).columns)
            upload.seek(0)
            tebak = next((i + 1 for i, c in enumerate(kolom) if str(c).strip().lower() in LABEL_CANDIDATES + ["species", "cluster"]), 0)
            label_col = st.selectbox("Kolom label asli (opsional, untuk ARI)", [None] + kolom, index=tebak,
                                     format_func=lambda c: "(tidak ada)" if c is None else str(c))
    st.subheader("Pra-pemrosesan")
    zscore = st.checkbox("Standarisasi z-score", value=src not in SCENARIOS and src not in BENCHMARK, key=f"z_{src}",
                         help="Aktif secara bawaan untuk data nyata/unggahan; data simulasi dan benchmark sudah berskala sama.")
    st.subheader("Metode dan basis")
    methods = st.multiselect("Metode", ["GA", "SA"], default=["GA", "SA"])
    bases = st.multiselect("Basis pusat", ["kmeans", "pam"], default=["kmeans", "pam"],
                           format_func=lambda b: "K-Means" if b == "kmeans" else "PAM")
    init = st.selectbox("Jenis inisiasi", list(INISIASI), format_func=INISIASI.get)
    c1, c2 = st.columns(2)
    Kmax = c1.number_input("Kmax (0 = √n)", value=0, min_value=0, max_value=40, step=1)
    seed = c2.number_input("Seed", value=2026, step=1)
    budget = st.select_slider("Anggaran evaluasi per jalan", options=[500, 1000, 2000, 3000, 6000], value=3000,
                              help="3.000 sesuai rancangan. Di studi simulasi GA konvergen < 200 evaluasi, SA < 820.")
    with st.expander("Parameter lanjutan GA dan SA"):
        st.caption("Nilai bawaan sesuai rancangan. Ubah untuk melihat pengaruh variasi parameter.")
        g1, g2, g3 = st.columns(3)
        ga_par = dict(pop_size=int(g1.number_input("Populasi GA", min_value=10, max_value=200, value=50, step=10)),
                      pc=float(g2.number_input("pc", min_value=0.0, max_value=1.0, value=0.8, step=0.1)),
                      pm=float(g3.number_input("pm", min_value=0.0, max_value=1.0, value=0.1, step=0.05)))
        s1, s2, s3 = st.columns(3)
        sa_par = dict(T0=float(s1.number_input("T0 SA", min_value=0.01, max_value=100.0, value=1.0, step=0.5)),
                      cooling=float(s2.number_input("Pendinginan", min_value=0.50, max_value=0.999, value=0.95, step=0.01, format="%.3f")),
                      iter_per_T=int(s3.number_input("Iterasi/suhu", min_value=1, max_value=200, value=20, step=5)))
    jalankan = st.button("Jalankan", type="primary", width="stretch")

st.title("ClusterEvolve")
st.caption("Penentuan jumlah cluster optimal dengan Genetic Algorithm dan Simulated Annealing, "
           "basis pusat K-Means atau PAM, fungsi objektif rata-rata Silhouette.")
tab_an, tab_hs = st.tabs(["Analisis", "Hasil studi simulasi"])

# =============================================================== DATA + VALIDASI
data = None
if src == "upload" and upload is None:
    with tab_an:
        st.info("Unggah file CSV di panel kiri untuk mulai.")
else:
    try:
        data = siapkan_data(src, dseed, upload, label_col)
    except Exception as e:
        with tab_an:
            st.error(f"Data tidak bisa dibaca: {e}")

if data is not None:
    X_raw = data["X"].values.astype(float)
    X = StandardScaler().fit_transform(X_raw) if zscore else X_raw.copy()
    n, p = X.shape
    kunci = (src, int(dseed), getattr(upload, "name", None), str(label_col), zscore, tuple(methods), tuple(bases),
             init, int(Kmax), int(seed), int(budget), tuple(ga_par.items()), tuple(sa_par.items()))
    validasi = list(data["pesan"])
    rentang = np.ptp(X_raw, axis=0)
    rasio = rentang.max() / max(rentang.min(), 1e-12)
    if not zscore and rasio > 20:
        validasi.append(("peringatan", f"Rentang variabel berbeda sampai {rasio:.0f}×. Tanpa z-score, variabel berskala besar mendominasi jarak."))
    H_ = hopkins(X)
    validasi.append(("aman" if H_ >= 0.7 else "peringatan",
                     f"Kecenderungan cluster (statistik Hopkins) = {H_:.2f}: " +
                     ("data jelas mengelompok." if H_ >= 0.7 else "struktur cluster lemah; hasil clustering perlu dibaca hati-hati (≈ 0,5 berarti acak).")))
    if init == "ward" and n > 3000:
        validasi.append(("peringatan", "Inisiasi Ward pada n besar cukup berat."))
    est = perkiraan_detik(n, max(len(methods), 1) * max(len(bases), 1), budget, init)
    validasi.append(("aman" if est < 30 else "peringatan",
                     f"Perkiraan waktu: ±{est:.0f} detik ({len(methods) * len(bases)} konfigurasi × {budget:,} evaluasi; "
                     f"Silhouette tumbuh sebanding n², n = {n}).".replace(",", ".")))

    perlu = jalankan or "res" not in st.session_state
    if perlu:
        if not methods or not bases:
            with tab_an:
                st.warning("Pilih minimal satu metode dan satu basis.")
        else:
            with tab_an:
                bar = st.progress(0.0, text="Menyiapkan…")
                t0 = time.time()
                res = analisis(X, data["y"], methods, bases, init, int(Kmax), int(seed), int(budget),
                               progress=lambda f, t: bar.progress(min(f, 1.0), text=t), ga_par=ga_par, sa_par=sa_par)
                bar.empty()
            res["detik"] = time.time() - t0
            st.session_state.update(res=res, kunci=kunci, X=X, data=data, ulang=None)

# =============================================================== TAB ANALISIS
with tab_an:
    if "res" in st.session_state and data is not None:
        res, X_r, D_ = st.session_state.res, st.session_state.X, st.session_state.data
        if st.session_state.kunci != kunci:
            st.info("Pengaturan atau data berubah. Klik **Jalankan** untuk memperbarui hasil; yang tampil masih hasil sebelumnya.")
        konfig = res["konfig"]
        terbaik = max(konfig, key=lambda c: c["sil"])
        kl = res["klasik"]
        sepakat = sum(c["k"] == terbaik["k"] for c in konfig)

        st.subheader(f"Rekomendasi: k = {terbaik['k']}, dari {terbaik['nama']} (Silhouette {f3(terbaik['sil'])})")
        kal = (f"{sepakat} dari {len(konfig)} konfigurasi memilih k = {terbaik['k']}. Pembanding klasik: Silhouette sweep "
               f"k = {kl['k_silhouette']}, Elbow k = {kl['k_elbow']}, Gap k = {kl['k_gap']}.")
        if D_["k_true"]:
            kal += f" Label asli punya {D_['k_true']} kelompok."
        if terbaik["sil"] > max(kl["silhouette"]) + 1e-4 and terbaik["k"] != kl["k_silhouette"]:
            kal += " Silhouette GA/SA lebih tinggi daripada sweep klasik: optimasi langsung menemukan partisi yang tidak dicapai K-Means biasa."
        st.write(kal + f" Waktu total {f3(res['detik'], 1)} detik.")

        kol_out, kol_ins = st.columns([2.15, 1], gap="large")
        with kol_out:
            st.markdown("#### 2 · Output")
            a, b = st.columns([1.3, 1])
            sumber_k = a.radio("Sumber k", ["Otomatis (GA/SA)", "Inisiasi (k awal)", "Klasik (sweep)"], horizontal=True)
            nama_pilih = b.selectbox("Konfigurasi yang ditampilkan", [c["nama"] for c in konfig],
                                     index=[c["nama"] for c in konfig].index(terbaik["nama"]))
            pilih = next(c for c in konfig if c["nama"] == nama_pilih)

            if sumber_k.startswith("Otomatis"):
                v = dict(k=pilih["k"], sil=pilih["sil"], labels=pilih["labels"], ari=pilih.get("ari"), db=pilih.get("db"),
                         judul=f"{pilih['nama']}: solusi terbaik hasil pencarian", ukuran=pilih["ukuran"])
            elif sumber_k.startswith("Inisiasi"):
                v = dict(k=pilih["k_awal"], sil=pilih["sil_awal"], labels=pilih["labels_awal"], ari=pilih["ext_awal"].get("ari"),
                         db=pilih["ext_awal"].get("db"), judul=f"Inisiasi {pilih['basis'].replace('kmeans', 'K-Means').replace('pam', 'PAM')}: titik mulai (bukan k optimal)",
                         ukuran=np.bincount(pilih["labels_awal"]))
            else:
                v = dict(k=kl["k_silhouette"], sil=max(kl["silhouette"]), labels=kl["labels"], ari=kl["eval_klasik"].get("ari"), db=kl["eval_klasik"].get("db"),
                         judul="Klasik: Silhouette sweep (K-Means, k = 2…Kmax)", ukuran=kl["ukuran"])

            m = st.columns(4)
            m[0].metric("k " + ("optimal" if sumber_k.startswith("Otomatis") else "awal" if sumber_k.startswith("Inisiasi") else "klasik"), v["k"])
            m[1].metric("Rata-rata Silhouette", f3(v["sil"]))
            if sumber_k.startswith("Otomatis"):
                m[2].metric("k awal → k akhir", f"{pilih['k_awal']} → {pilih['k']}")
            else:
                m[2].metric("Davies–Bouldin", f3(v["db"]))
            if v["ari"] is not None:
                m[3].metric("ARI vs label asli", f3(v["ari"]))
            else:
                m[3].metric("Kmax", res["Kmax"])
            if sumber_k.startswith("Inisiasi") and pilih["algo"] == "GA":
                st.caption(f"Untuk GA, solusi awal terbaik di populasi: k = {pilih['info']['k_init_best']}, "
                           f"Silhouette {f3(pilih['info']['sil_init_best'])}.")

            # matriks 2x2
            def sel(algo, basis):
                c = next((c for c in konfig if c["algo"] == algo and c["basis"] == basis), None)
                if c is None:
                    return '<td style="color:#8a9aa2">tidak dijalankan</td>'
                rek = '<br><span style="color:#d6127e;font-weight:700">rekomendasi</span>' if c is terbaik else ""
                ari = f" · ARI {f3(c['ari'])}" if c.get("ari") is not None else ""
                return (f'<td class="{"best" if c is terbaik else ""}"><b style="font-size:1.3rem">k = {c["k"]}</b> · '
                        f'S = {f3(c["sil"])}{rek}<br><small>{f3(c["waktu"], 2)} dtk{ari}</small></td>')
            st.markdown("**k optimal per metode dan basis**")
            st.markdown(f'<table class="mx"><tr><th></th><th>K-Means</th><th>PAM</th></tr>'
                        f'<tr><th>GA</th>{sel("GA", "kmeans")}{sel("GA", "pam")}</tr>'
                        f'<tr><th>SA</th>{sel("SA", "kmeans")}{sel("SA", "pam")}</tr></table>', unsafe_allow_html=True)
            st.caption("Sel dengan Silhouette tertinggi ditandai sebagai rekomendasi.")

            # PCA
            warna_asli = False
            if D_["y"] is not None:
                warna_asli = st.toggle("Warnai dengan label asli", value=False)
            lab = D_["y"] if warna_asli else v["labels"]
            P = res["pca"]
            dfp = pd.DataFrame({"PC1": P[:, 0], "PC2": P[:, 1],
                                "kelompok": ["outlier" if l < 0 else f"{'kelompok' if warna_asli else 'cluster'} {l + 1}" for l in lab]})
            urut = sorted(dfp["kelompok"].unique(), key=lambda s: (s == "outlier", int(s.split()[-1]) if s != "outlier" else 0))
            fig_pca = px.scatter(dfp, x="PC1", y="PC2", color="kelompok", category_orders={"kelompok": urut},
                                 color_discrete_sequence=PALET, title=f"Plot PCA 2D · {v['judul']}",
                                 labels={"PC1": f"PC1 ({res['pca_var'][0] * 100:.1f}%)", "PC2": f"PC2 ({res['pca_var'][1] * 100:.1f}%)"})
            fig_pca.update_traces(marker=dict(size=8, line=dict(width=0.6, color="white")))
            fig_pca.update_layout(height=460, legend_title_text="", margin=dict(t=50, l=10, r=10, b=10))
            st.plotly_chart(fig_pca, width="stretch")

            g1, g2 = st.columns(2)
            xs = np.arange(1, res["budget"] + 1)
            fig_kv = go.Figure()
            for c in konfig:
                fig_kv.add_trace(go.Scatter(x=xs[:len(c["kurva"])], y=c["kurva"], name=c["nama"], mode="lines",
                                            line=dict(color=WARNA[c["nama"]], width=3.2 if c is pilih else 2)))
            fig_kv.update_layout(title="Kurva konvergensi", xaxis_title="jumlah evaluasi", yaxis_title="Silhouette terbaik",
                                 height=340, margin=dict(t=50, l=10, r=10, b=10), legend=dict(orientation="h", y=-0.25))
            g1.plotly_chart(fig_kv, width="stretch")
            fig_k = go.Figure()
            if pilih["algo"] == "SA":
                fig_k.add_trace(go.Scatter(x=xs, y=pilih["k_cur"], name="k solusi sekarang (SA)", mode="lines",
                                           line=dict(color=WARNA[pilih["nama"]], width=1), opacity=0.4, line_shape="hv"))
            fig_k.add_trace(go.Scatter(x=xs, y=pilih["k_best"], name="k solusi terbaik", mode="lines",
                                       line=dict(color=WARNA[pilih["nama"]], width=3), line_shape="hv"))
            if D_["k_true"]:
                fig_k.add_hline(y=D_["k_true"], line_dash="dash", line_color="#d6127e", annotation_text="k label asli")
            fig_k.update_layout(title=f"Lintasan k · {pilih['nama']}", xaxis_title="jumlah evaluasi", yaxis_title="k",
                                height=340, margin=dict(t=50, l=10, r=10, b=10), legend=dict(orientation="h", y=-0.25))
            g2.plotly_chart(fig_k, width="stretch")

            uk = pd.DataFrame({"cluster": [f"cluster {i + 1}" for i in range(len(v["ukuran"]))], "ukuran": v["ukuran"]})
            uk = uk.sort_values("ukuran")
            batas_mini = max(5, round(0.05 * len(lab)))
            fig_uk = px.bar(uk, x="ukuran", y="cluster", orientation="h", text="ukuran",
                            color=np.where(uk["ukuran"] < batas_mini, "cluster mini", "normal"),
                            color_discrete_map={"cluster mini": "#d6127e", "normal": "#1d5c80"}, title="Ukuran cluster")
            fig_uk.update_layout(height=120 + 28 * len(uk), showlegend=False, margin=dict(t=50, l=10, r=10, b=10), yaxis_title="")
            st.plotly_chart(fig_uk, width="stretch")

        # ------------------------------------------------------- 3 · INSIGHT TAMBAHAN
        with kol_ins:
            st.markdown("#### 3 · Insight tambahan")
            with st.container(border=True):
                st.markdown("**★ Seberapa yakin k?**")
                st.caption(f"GA/SA bersifat acak. Jalankan ulang {pilih['nama']} N kali dengan k awal dan seed baru.")
                N = st.number_input("N jalan", min_value=3, max_value=50, value=10)
                if st.button("Jalankan ulang", width="stretch"):
                    pb = st.progress(0.0)
                    st.session_state.ulang = (pilih["nama"], jalankan_ulang(
                        X_r, init, int(Kmax), int(seed), int(budget), pilih["algo"], pilih["basis"], int(N),
                        progress=lambda f, t: pb.progress(f, text=t), ga_par=ga_par, sa_par=sa_par))
                    pb.empty()
                if st.session_state.get("ulang"):
                    nm, du = st.session_state.ulang
                    hit = du["k"].value_counts().sort_index()
                    modus, porsi = int(hit.idxmax()), hit.max() / len(du)
                    fig_h = px.bar(x=hit.index.astype(str), y=hit.values, labels={"x": "k", "y": "jumlah jalan"},
                                   color=np.where(hit.index == modus, "modus", "lain"),
                                   color_discrete_map={"modus": "#d6127e", "lain": "#1d5c80"})
                    fig_h.update_layout(height=220, showlegend=False, margin=dict(t=10, l=10, r=10, b=10))
                    st.plotly_chart(fig_h, width="stretch")
                    kotak(f"Modus k = <b>{modus}</b> ({hit.max()} dari {len(du)} jalan, {porsi:.0%}) untuk {nm}. "
                          + ("Cukup stabil." if porsi >= 0.7 else "Belum stabil: k bergantung pada titik awal, laporkan sebarannya."),
                          "aman" if porsi >= 0.7 else "peringatan")

            with st.container(border=True):
                st.markdown("**★ Peringatan batas Kmax dan cluster mini**")
                grup = {}
                for c in konfig:
                    if c["k"] >= res["Kmax"]:
                        grup.setdefault(f"k = {c['k']} menempel di Kmax = {res['Kmax']}. Batas pencarian mungkin terlalu sempit; naikkan Kmax.", []).append(c["nama"])
                    elif c["k"] <= 2:
                        grup.setdefault("k = 2 di batas bawah. Bisa jadi data memang 2 kelompok, atau cluster tumpang tindih sehingga Silhouette lebih suka menggabungkan (lihat S2).", []).append(c["nama"])
                    mini = sorted([int(s) for s in c["ukuran"] if s < batas_mini], reverse=True)
                    if mini:
                        grup.setdefault(f"{len(mini)} cluster mini (< {batas_mini} titik: {', '.join(map(str, mini))}). Biasanya titik perbatasan "
                                        f"yang dipisahkan agar Silhouette naik (seperti pada Wine); k efektifnya {c['k'] - len(mini)}.", []).append(c["nama"])
                if grup:
                    for teks, nama in grup.items():
                        kotak(f"<b>{', '.join(nama)}</b>: {teks}")
                else:
                    kotak(f"Semua k di dalam rentang 2–{res['Kmax']} dan tidak ada cluster mini.", "aman")

            with st.container(border=True):
                st.markdown("**★ Pembanding k klasik**")
                fig_c = go.Figure(go.Scatter(x=kl["ks"], y=kl["silhouette"], mode="lines+markers", name="Silhouette sweep",
                                             line=dict(color="#7d8a91")))
                fig_c.add_hline(y=terbaik["sil"], line_dash="dash", line_color="#d6127e", annotation_text="GA/SA terbaik")
                fig_c.update_layout(height=220, margin=dict(t=10, l=10, r=10, b=10), xaxis_title="k", yaxis_title="Silhouette")
                st.plotly_chart(fig_c, width="stretch")
                tabel = [("Silhouette sweep", kl["k_silhouette"]), ("Elbow (titik lutut)", kl["k_elbow"]),
                         ("Gap statistic", kl["k_gap"]), ("GA/SA (rekomendasi)", terbaik["k"])]
                if D_["k_true"]:
                    tabel.append(("Label asli", D_["k_true"]))
                st.dataframe(pd.DataFrame(tabel, columns=["Metode", "k"]), hide_index=True, width="stretch")

            with st.container(border=True):
                st.markdown("**★ Validasi data**")
                for jenis, teks in validasi:
                    kotak(teks, jenis)

            with st.container(border=True):
                st.markdown("**★ Unduh hasil**")
                df_lab = D_["X"].copy()
                df_lab["cluster"] = np.asarray(v["labels"]) + 1
                if D_["y"] is not None:
                    df_lab["label_asli"] = np.where(np.asarray(D_["y"]) < 0, "outlier", np.asarray(D_["y"]) + 1)
                st.download_button("Label cluster (CSV)", df_lab.to_csv(index=False).encode(), "label_cluster.csv",
                                   "text/csv", width="stretch")
                ring = dict(data=D_["nama"], n=int(n), p=int(p), zscore=bool(zscore), Kmax=res["Kmax"], k_awal_undian=res["k0"],
                            pengaturan=dict(metode=methods, basis=bases, inisiasi=init, seed=int(seed), anggaran=int(budget),
                                            parameter_ga=ga_par, parameter_sa=sa_par),
                            konfigurasi=[dict(nama=c["nama"], k=int(c["k"]), silhouette=c["sil"], db=c.get("db"), ch=c.get("ch"),
                                              ari=c.get("ari"), nmi=c.get("nmi"), k_awal=int(c["k_awal"]), silhouette_awal=c["sil_awal"],
                                              waktu_detik=c["waktu"], evaluasi=int(c["n_eval"]), ukuran_cluster=c["ukuran"].tolist())
                                         for c in konfig],
                            klasik=dict(k_silhouette=kl["k_silhouette"], k_elbow=kl["k_elbow"], k_gap=kl["k_gap"]))
                st.download_button("Ringkasan (JSON)", json.dumps(ring, indent=2, default=float).encode(),
                                   "ringkasan_clusterevolve.json", "application/json", width="stretch")
                st.download_button("Grafik PCA (HTML interaktif)", fig_pca.to_html(include_plotlyjs="cdn").encode(),
                                   "pca_cluster.html", "text/html", width="stretch")

# =============================================================== TAB HASIL STUDI SIMULASI
with tab_hs:
    up = st.file_uploader("Muat hasil notebook (hasil/ringkasan_dashboard.json); kosongkan untuk memakai file bawaan",
                          type=["json"], key="up_json")
    H = None
    if up is not None:
        H = json.load(up)
    elif os.path.exists(HASIL_JSON):
        with open(HASIL_JSON, encoding="utf-8") as fh:
            H = json.load(fh)
    if H is None:
        st.info("File hasil/ringkasan_dashboard.json belum ada. Jalankan notebook dulu, lalu salin foldernya ke sini atau unggah filenya.")
    else:
        sim, wine, bench = H["simulasi"], H["wine"], H.get("benchmark", {})
        k_per = H["meta"].get("k_true_per", {})
        CFG = URUTAN[:4]
        st.subheader("GA dan SA menemukan optimum Silhouette; yang membuat k meleset adalah Silhouette itu sendiri")
        st.write(f"Hasil {H['meta']['R']} replikasi per skenario simulasi (n = {H['meta']['n']}, p = {H['meta']['p']}, "
                 f"k sebenarnya = {H['meta']['k_true']}), {H['meta']['R']} replikasi per instance benchmark SIPU, dan "
                 f"{H['meta']['R']} jalan pada data Wine. Di 100% replikasi simulasi S1–S3 dan semua instance SIPU tanpa outlier, "
                 "Silhouette yang ditemukan lebih tinggi atau sama dengan Silhouette partisi aslinya.")
        kp = st.columns(len(sim))
        for kcol, s in zip(kp, sim):
            vals = [sim[s][c]["k_benar"]["mean"] for c in CFG if c in sim[s]]
            teks = f"{min(vals):.2f}" if min(vals) == max(vals) else f"{min(vals):.2f}–{max(vals):.2f}"
            kcol.metric(f"k recovery {s} · {H['meta']['skenario'][s]['nama']}", teks.replace(".", ","))

        rows = []
        for s in sim:
            for c in URUTAN:
                if c in sim[s] and "k_benar" in sim[s][c]:
                    mval, nn = sim[s][c]["k_benar"]["mean"], sim[s][c]["n"]
                    rows.append(dict(skenario=s, konfigurasi=c, rate=mval, mcse=np.sqrt(mval * (1 - mval) / nn)))
        dr = pd.DataFrame(rows)
        fig_r = px.bar(dr, x="skenario", y="rate", color="konfigurasi", barmode="group", error_y="mcse",
                       color_discrete_map=WARNA, category_orders={"konfigurasi": URUTAN},
                       labels={"rate": "k recovery rate", "skenario": ""}, title="k recovery rate per skenario (± 1 MCSE)")
        fig_r.update_layout(height=400, yaxis_range=[0, 1.05], legend_title_text="", margin=dict(t=50, l=10, r=10, b=10))
        k1, k2 = st.columns([1.35, 1], gap="large")
        k1.plotly_chart(fig_r, width="stretch")
        if bench:
            rb = []
            for s in bench:
                for c in URUTAN:
                    if c in bench[s] and "k_benar" in bench[s][c]:
                        mval, nn = bench[s][c]["k_benar"]["mean"], bench[s][c]["n"]
                        rb.append(dict(instance=s, konfigurasi=c, rate=mval, mcse=np.sqrt(mval * (1 - mval) / nn)))
            fig_b = px.bar(pd.DataFrame(rb), x="instance", y="rate", color="konfigurasi", barmode="group", error_y="mcse",
                           color_discrete_map=WARNA, category_orders={"konfigurasi": URUTAN},
                           labels={"rate": "k recovery rate", "instance": ""},
                           title="Benchmark SIPU: k recovery rate per instance (± 1 MCSE)")
            fig_b.update_layout(height=400, yaxis_range=[0, 1.05], legend_title_text="", margin=dict(t=50, l=10, r=10, b=10))
            k1.plotly_chart(fig_b, width="stretch")
            k1.caption(f"Data benchmark: Clustering basic benchmark SIPU ({LINK_BENCH}), salinan GitHub "
                       "https://github.com/gagolews/clustering-data-v1 (folder sipu).")
        with k2:
            st.markdown("**Rekomendasi konfigurasi menurut karakter data**")
            st.dataframe(pd.DataFrame([
                ["Cluster terpisah jelas", "GA-KMeans", "Semua konfigurasi setara (SIPU-S1/S2 ≈ 1); GA-KMeans tercepat"],
                ["Overlap tinggi / banyak cluster", "GA-PAM", "k recovery dan ARI terbaik di SIPU-S3 dan SIPU-S4"],
                ["Ada outlier", "GA-PAM", "k recovery tertinggi di simulasi S4 dan SIPU-S1 + outlier"],
                ["Tak seimbang ekstrem / bertingkat", "Tidak ada yang berhasil; cek Elbow/Gap dan plot data", "Unbalance: semua memilih k = 2"],
                ["Data nyata, skala beda", "z-score + GA-PAM", "k recovery tertinggi di antara GA/SA pada Wine (0,40); K-Means membuat cluster mini"]],
                columns=["Karakter data", "Rekomendasi", "Alasan"]), hide_index=True, width="stretch")

        st.markdown("#### Rincian per skenario")
        semua = {**sim, **bench, **wine}
        sk = st.radio("Skenario", list(semua), horizontal=True, index=1)
        d = semua[sk]
        k_true = k_per.get(sk, 3 if sk.startswith("Wine") else H["meta"]["k_true"])
        mm = lambda o, dd=3: "–" if not o else f"{o['mean']:.{dd}f} ± {o['mcse']:.{dd}f}".replace(".", ",")
        tab = []
        for c in URUTAN:
            if c not in d:
                continue
            o = d[c]
            kr = o.get("k_benar", {}).get("mean")
            tab.append({"Konfigurasi": c,
                        "k recovery": "–" if kr is None else f"{kr:.2f} ± {np.sqrt(kr * (1 - kr) / o['n']):.2f}".replace(".", ","),
                        "k modus": max(o["k_hist"], key=o["k_hist"].get), "ARI": mm(o.get("ari")), "NMI": mm(o.get("nmi")),
                        "Silhouette": mm(o.get("silhouette")), "DB": mm(o.get("db")),
                        "waktu (dtk)": f3(o["waktu_detik"]["mean"], 2) if "waktu_detik" in o else "–"})
        st.dataframe(pd.DataFrame(tab), hide_index=True, width="stretch")

        r1, r2 = st.columns(2, gap="large")
        ks = sorted({int(k) for c in d for k in d[c]["k_hist"]})
        heat = pd.DataFrame([[d[c]["k_hist"].get(str(k), 0) for k in ks] for c in URUTAN if c in d],
                            index=[c.replace(" (Silhouette sweep)", "") for c in URUTAN if c in d], columns=[f"k={k}" for k in ks])
        fig_hm = px.imshow(heat, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                           title=f"Sebaran k yang ditemukan (k benar = {k_true})")
        fig_hm.update_layout(height=330, coloraxis_showscale=False, margin=dict(t=50, l=10, r=10, b=10))
        r1.plotly_chart(fig_hm, width="stretch")
        ari_rows = [dict(konfigurasi=c, ARI=a) for c in URUTAN if c in d and "ari" in d[c] for a in d[c]["ari"].get("values", []) if a is not None]
        if ari_rows:
            fig_a = px.strip(pd.DataFrame(ari_rows), x="ARI", y="konfigurasi", color="konfigurasi", color_discrete_map=WARNA,
                             title="ARI tiap replikasi", category_orders={"konfigurasi": URUTAN})
            fig_a.update_layout(height=330, showlegend=False, margin=dict(t=50, l=10, r=10, b=10), xaxis_range=[-0.02, 1.02], yaxis_title="")
            r2.plotly_chart(fig_a, width="stretch")
        kv = [c for c in CFG if c in d and "kurva_best" in d[c]]
        if kv:
            fig_cv = go.Figure()
            xs = np.linspace(0, H["meta"]["budget"], len(d[kv[0]]["kurva_best"]))
            for c in kv:
                fig_cv.add_trace(go.Scatter(x=xs, y=d[c]["kurva_best"], name=c, line=dict(color=WARNA[c], width=2.4)))
            fig_cv.update_layout(title="Konvergensi rata-rata", xaxis_title="jumlah evaluasi", yaxis_title="Silhouette terbaik",
                                 height=330, margin=dict(t=50, l=10, r=10, b=10), legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig_cv, width="stretch")

        st.markdown("#### Uji Friedman dan post-hoc Nemenyi (α = 0,05; peringkat 1 = terbaik)")
        st.dataframe(pd.DataFrame(H["uji"] + H.get("uji_benchmark", [])), hide_index=True, width="stretch")
        if H.get("eda"):
            st.markdown("#### Ringkasan EDA semua data")
            st.dataframe(pd.DataFrame(H["eda"]), hide_index=True, width="stretch")
        st.caption("Simulasi: GA dan SA pada basis yang sama tidak pernah berbeda nyata. Benchmark (k = 15): SA-KMeans mencapai Silhouette "
                   "tertinggi secara signifikan, tetapi GA-PAM yang paling tepat menemukan k dan memberi ARI terbaik di SIPU-S3/S4. "
                   "Silhouette tertinggi belum tentu partisi yang paling benar.")
