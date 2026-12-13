# -*- coding: utf-8 -*-
"""
ClusterEvolve (versi Streamlit), tampilan bergaya situs web
==========================================================
Menu atas: Beranda -> Penentuan k -> Kenali kelompok -> Kesimpulan & unduh.
Mesin perhitungan sama persis dengan notebook analisis (core.py):
  - Genetic Algorithm (GA) atau Simulated Annealing (SA)
  - basis K-Means (pusat rata-rata) atau PAM / K-Medoids (pusat medoid)
  - fungsi objektif rata-rata Silhouette, k dicari pada 2 <= k <= Kmax = floor(sqrt(n))
  - kriteria penghentian: anggaran evaluasi fungsi objektif (bawaan 3.000)

Menjalankan secara lokal:   streamlit run app.py
Penulis: Agustina Dwi Hartati (3006252007) - Komputasi Statistika Intensif, Statistika ITS
Dosen pengampu: Dr. Irhamah, S.Si., M.Si.
"""
import base64
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

import core  # mesin GA/SA yang sama dengan notebook

st.set_page_config(page_title="ClusterEvolve", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
HERE = Path(__file__).parent

# ----------------------------------------------------------------------------- warna & gaya
NAVY, BLUE, BLUE2, GOLD, TEAL, RED, GREEN, MUTE = ("#1d3f8f", "#3b7be8", "#6aa1f5", "#e8ad12", "#1aa6a6",
                                                   "#d9573a", "#2e9e5b", "#5d6b8a")
CL = ["#3b7be8", "#e8ad12", "#1aa6a6", "#d9573a", "#7a5cd6", "#2e9e5b", "#d6127e",
      "#1d3f8f", "#a0522d", "#5a6478", "#00a6ed", "#b07d00"]
FONT = "Cambria, Caladea, 'Times New Roman', serif"
MENU = ["Beranda", "Penentuan k", "Kenali kelompok", "Kesimpulan & unduh"]


def berkas(rel):
    """Cari berkas di subfolder bawaan (mis. data/wine.csv) atau langsung di folder aplikasi,
    supaya aplikasi tetap jalan bila semua berkas diunggah ke GitHub tanpa subfolder."""
    for c in (HERE / rel, HERE / Path(rel).name):
        if c.exists():
            return c
    raise FileNotFoundError(f"Berkas {rel} tidak ditemukan di repositori.")


def b64(p):
    return base64.b64encode(berkas(p).read_bytes()).decode()


st.markdown(f"""
<style>
@import url('https://cdn.jsdelivr.net/npm/@fontsource/caladea@5/400.css');
@import url('https://cdn.jsdelivr.net/npm/@fontsource/caladea@5/700.css');
/* satu font untuk semua tulisan, tebal */
html, body, .stApp, .stApp * {{ font-family: {FONT} !important; }}
.stApp p, .stApp span, .stApp label, .stApp div, .stApp li, .stApp button, .stApp input {{ font-weight: 700; }}
.n400, .n400 * {{ font-weight: 400 !important; }}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: "Material Symbols Rounded" !important; font-weight: 400 !important; }}
header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="collapsedControl"] {{ display: none; }}
/* latar: gradasi biru lembut + gumpalan warna + pola titik */
.stApp {{ background:
   radial-gradient(700px 420px at 8% 12%, rgba(106,161,245,.28), transparent 65%),
   radial-gradient(640px 420px at 96% 8%, rgba(232,173,18,.16), transparent 62%),
   radial-gradient(760px 520px at 85% 100%, rgba(26,166,166,.14), transparent 62%),
   linear-gradient(180deg, #f6f9ff, #eaf1fd); color: #16264d; }}
.stApp::before {{ content: ""; position: fixed; inset: 0; pointer-events: none; opacity: .5;
   background-image: radial-gradient(rgba(59,123,232,.16) 1.3px, transparent 1.6px); background-size: 26px 26px;
   -webkit-mask-image: linear-gradient(180deg, #000, transparent 70%); mask-image: linear-gradient(180deg, #000, transparent 70%); }}
.block-container {{ padding-top: 1rem; padding-bottom: 1.5rem; max-width: 1380px; }}
h1, h2, h3, h4 {{ color: {NAVY} !important; font-weight: 700 !important; }}
/* kartu (container ber-border, key 'card..') */
[class*="st-key-card"] {{ background: rgba(255,255,255,.93) !important; border: 1px solid #dfe7f6 !important;
   border-radius: 22px !important; box-shadow: 0 14px 40px rgba(29,63,143,.10); padding: 18px 20px !important; }}
/* tiga kartu di menu Penentuan k dibuat sama tinggi */
.st-key-pen [data-testid="stHorizontalBlock"] {{ align-items: stretch; }}
.st-key-pen [data-testid="stColumn"] {{ display: flex; flex-direction: column; }}
.st-key-pen [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{ flex: 1; }}
.st-key-pen [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {{ flex: 1; display: flex; flex-direction: column; }}
.st-key-pen [class*="st-key-card"] {{ flex: 1; }}
/* menu atas (segmented control) */
.st-key-menu [data-testid="stButtonGroup"] {{ display: flex; justify-content: center; }}
.st-key-menu [data-testid="stButtonGroup"] > div {{ background: #fff; border: 1px solid #dfe7f6; border-radius: 16px; padding: 5px;
   gap: 6px; box-shadow: 0 6px 18px rgba(29,63,143,.07); width: fit-content; flex-wrap: nowrap; }}
.st-key-menu button {{ border: 0 !important; border-radius: 12px !important; padding: 8px 18px !important; min-height: 40px;
   color: {MUTE} !important; background: transparent !important; font-size: 15.5px; }}
.st-key-menu button:hover {{ background: #eaf1fe !important; color: {NAVY} !important; }}
.st-key-menu button[aria-checked="true"] {{ background: linear-gradient(135deg, {BLUE}, {NAVY}) !important; }}
.st-key-menu button[aria-checked="true"], .st-key-menu button[aria-checked="true"] * {{ color: #fff !important; }}
/* tombol utama */
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{
   background: linear-gradient(135deg, {BLUE2}, {BLUE} 45%, {NAVY}); border: 0; border-radius: 14px; min-height: 48px;
   box-shadow: 0 10px 22px rgba(59,123,232,.30); }}
.stButton button, .stDownloadButton button {{ border-radius: 14px; }}
div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #dfe7f6; border-radius: 16px; padding: 8px 14px; }}
div[data-testid="stMetricValue"] {{ color: {NAVY}; font-size: 26px; }}
.brand {{ display: flex; align-items: center; gap: 10px; font-size: 24px; color: {NAVY}; }}
.brand img {{ height: 40px; }} .brand b {{ color: {BLUE}; }}
.statlogo {{ display: flex; justify-content: flex-end; }} .statlogo img {{ height: 40px; }}
.ttl {{ display: flex; align-items: center; gap: 10px; font-size: 19px; color: {NAVY}; margin: 0 0 10px; }}
.ttl i {{ display: inline-grid; place-items: center; width: 30px; height: 30px; border-radius: 10px; background: #d7e6ff;
   font-style: normal; font-size: 15px; }}
.vhead h2 {{ font-size: 30px; margin: 4px 0 0; }} .vhead p {{ color: {MUTE}; font-weight: 400 !important; margin: 0 0 6px; }}
.kick {{ display: inline-block; background: #fff; border: 1px solid #dfe7f6; border-radius: 99px; padding: 5px 14px;
   font-size: 14px; color: {BLUE}; }}
.hero {{ margin-top: 22px; }}
.hero h1 {{ font-size: 50px; line-height: 1.12; margin: 14px 0 12px; }}
.hero h1 em {{ font-style: normal; background: linear-gradient(120deg, {BLUE}, {TEAL}); -webkit-background-clip: text;
   background-clip: text; color: transparent; }}
.hero .lead {{ font-size: 18.5px; color: {MUTE}; font-weight: 400 !important; }}
.art {{ position: relative; border-radius: 28px; background: linear-gradient(150deg, #fff, #eef4ff); border: 1px solid #dfe7f6;
   box-shadow: 0 14px 40px rgba(29,63,143,.10); padding: 16px; }}
.art svg {{ width: 100%; height: auto; display: block; }}
.badge {{ position: absolute; display: flex; gap: 10px; align-items: center; background: #fff; border: 1px solid #dfe7f6;
   border-radius: 16px; padding: 9px 14px; box-shadow: 0 12px 26px rgba(29,63,143,.14); font-size: 14px; }}
.badge b {{ font-size: 24px; color: {NAVY}; }} .badge.a {{ left: 18px; bottom: 18px; }} .badge.b {{ right: 18px; top: 18px; }}
.feat .ic {{ display: grid; place-items: center; width: 46px; height: 46px; border-radius: 14px; background: #d7e6ff; font-size: 22px; }}
.feat .n {{ font-size: 13px; color: {BLUE}; }} .feat h3 {{ font-size: 19px; margin: 6px 0 4px; }}
.feat p {{ color: {MUTE}; font-size: 15px; font-weight: 400 !important; }}
.big {{ display: flex; gap: 18px; align-items: center; background: linear-gradient(140deg, #2b63cf, #4b8cf0 60%, #7fb3ff);
   color: #fff; border-radius: 20px; padding: 18px 20px; box-shadow: 0 16px 30px rgba(59,123,232,.28); margin-bottom: 12px; }}
.big .num {{ font-size: 88px; line-height: .85; text-align: center; min-width: 88px; color: #fff; }}
.big .num small {{ display: block; font-size: 12.5px; letter-spacing: 1px; margin-top: 8px; color: #e6efff; }}
.big h3 {{ color: #fff !important; font-size: 20px; margin: 0 0 6px; }} .big p {{ color: #eaf2ff; margin: 0; font-size: 15px; }}
.pill {{ display: inline-block; margin-top: 8px; border-radius: 99px; padding: 3px 12px; font-size: 14px; color: #16264d; }}
.insight {{ background: #fff7e3; border-left: 5px solid {GOLD}; border-radius: 14px; padding: 12px 16px; font-size: 15.5px; margin: 12px 0 8px; }}
.muted {{ color: {MUTE}; font-size: 14px; }}
.opt {{ display: flex; gap: 12px; align-items: flex-start; border: 1.5px solid #dfe7f6; border-radius: 16px; padding: 10px 12px;
   margin-bottom: 8px; background: #fff; }}
.opt.main {{ border-color: {GOLD}; background: #fff7e3; }}
.opt .kk {{ flex: none; display: grid; place-items: center; width: 46px; height: 46px; border-radius: 13px; background: #eaf1fe;
   font-size: 23px; color: {NAVY}; }}
.opt.main .kk {{ background: {GOLD}; color: #fff; }}
.groups {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }}
.gcard {{ border-radius: 18px; background: #fff; border: 1px solid #dfe7f6; border-top: 6px solid var(--c); padding: 12px 14px;
   box-shadow: 0 8px 20px rgba(29,63,143,.07); }}
.gcard.mini {{ background: linear-gradient(180deg, #fff7e3, #fff); }}
.gcard h4 {{ margin: 0 0 4px; font-size: 18px; display: flex; justify-content: space-between; gap: 6px; }}
.gcard h4 small {{ color: {MUTE}; font-size: 13px; }}
.share {{ height: 8px; background: #eaf1fe; border-radius: 99px; margin: 4px 0 10px; overflow: hidden; }}
.share i {{ display: block; height: 100%; background: var(--c); }}
.trait {{ display: grid; grid-template-columns: minmax(0, 1fr) 80px; gap: 8px; align-items: center; font-size: 14px; margin: 4px 0; }}
.meter {{ position: relative; height: 9px; background: #eaf1fe; border-radius: 99px; }}
.meter::after {{ content: ""; position: absolute; left: 50%; top: -3px; bottom: -3px; width: 1px; background: {MUTE}; opacity: .5; }}
.meter i {{ position: absolute; top: 0; bottom: 0; border-radius: 99px; }}
.lab {{ margin-top: 8px; font-size: 13.5px; background: #eaf1fe; border-radius: 10px; padding: 5px 10px; }}
.concl {{ list-style: none; margin: 0; padding: 0; }}
.concl li {{ display: flex; gap: 12px; align-items: flex-start; background: #fff; border: 1px solid #dfe7f6; border-radius: 14px;
   padding: 9px 14px; margin-bottom: 8px; font-size: 15.5px; }}
.concl li i {{ flex: none; display: grid; place-items: center; width: 28px; height: 28px; border-radius: 9px; background: #d7e6ff;
   color: {NAVY}; font-style: normal; font-size: 14px; }}
.note {{ display: flex; gap: 10px; align-items: flex-start; border-radius: 14px; padding: 9px 12px; margin-bottom: 8px;
   background: #eaf1fe; font-size: 14.5px; }}
.note .d {{ flex: none; width: 11px; height: 11px; border-radius: 50%; margin-top: 6px; }}
.foot {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; color: {MUTE}; font-size: 13.5px; margin-top: 18px; }}
@media (max-width: 900px) {{ .groups {{ grid-template-columns: minmax(0, 1fr); }} .hero h1 {{ font-size: 36px; }} }}
</style>
""", unsafe_allow_html=True)

SCN = {"S1": "Kelompok terpisah jelas", "S2": "Kelompok saling tumpang tindih",
       "S3": "Ukuran kelompok tidak seimbang", "S4": "Ada nilai pencilan (outlier)"}
BENCH = {"SIPU-S1": "S1: 15 kelompok, sedikit tumpang tindih", "SIPU-S2": "S2: 15 kelompok, tumpang tindih sedang",
         "SIPU-S3": "S3: 15 kelompok, banyak tumpang tindih", "SIPU-S4": "S4: 15 kelompok, tumpang tindih tinggi",
         "SIPU-Unbalance": "Unbalance: 8 kelompok, ukuran sangat timpang", "SIPU-S1+outlier": "S1 + 5% nilai pencilan (outlier)"}
SV = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#1d3f8f" stroke-width="2" stroke-linecap="round">'
IC_UP = SV + '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v4h16v-4"/></svg>'
IC_LINE = SV + '<path d="M3 17l5-6 4 3 6-8 3 3"/></svg>'
IC_BAR = SV + '<rect x="4" y="11" width="4" height="9" rx="1"/><rect x="10" y="5" width="4" height="15" rx="1"/><rect x="16" y="9" width="4" height="11" rx="1"/></svg>'
IC_GRP = SV + '<circle cx="8" cy="9" r="3"/><circle cx="16" cy="8" r="2.5"/><circle cx="12" cy="17" r="3.5"/></svg>'
SRC = ["Contoh: anggur (Wine)", "Contoh: data simulasi", "Contoh: data benchmark SIPU", "Data saya (CSV)"]


def f(v, d=2):
    """Format angka gaya Indonesia (koma desimal)."""
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}".replace(".", ",")


def pct(v):
    return f"{round(v * 100)}%"


def zscore(X):
    """Standarisasi z-score (simpangan baku populasi, sama dengan versi GitHub)."""
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 0, sd, 1)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


_nk = [0]


def kartu(height=None):
    """Kontainer ber-border dengan key 'card..' (diberi gaya kartu putih lewat CSS)."""
    _nk[0] += 1
    if height is None:
        return st.container(border=True, key=f"card{_nk[0]}")
    return st.container(border=True, height=height, key=f"card{_nk[0]}")


# ----------------------------------------------------------------------------- data
@st.cache_data
def data_wine():
    df = pd.read_csv(berkas("data/wine.csv"))
    y = df["Kultivar"].values - 1
    X = df.drop(columns="Kultivar")
    return dict(nama="anggur (Wine)", X=X.values.astype(float), cols=list(X.columns), y=y,
                labNames=["Kultivar 1", "Kultivar 2", "Kultivar 3"], real=True)


@st.cache_data
def data_simulasi(s, seed):
    X, y, _ = core.generate_scenario(s, seed)
    return dict(nama=f"simulasi ({SCN[s].lower()})", X=X, cols=[f"x{j + 1}" for j in range(X.shape[1])],
                y=np.where(y >= 0, y, -1), labNames=[f"Kelompok asli {j + 1}" for j in range(4)], real=False)


@st.cache_data
def data_benchmark(b, seed):
    """Instance benchmark SIPU: subsampel bertingkat (+ outlier) persis seperti di notebook (core.generate_benchmark)."""
    fl = core.BENCHMARK[b]["file"]
    X, y = core.generate_benchmark(b, seed, {fl: core.load_sipu(fl, [str(HERE / "data"), str(HERE)])[:2]})
    k = int(y.max()) + 1
    return dict(nama=f"benchmark SIPU {b.replace('SIPU-', '')}", X=X, cols=["x", "y"], y=np.where(y >= 0, y, -1),
                labNames=[f"Kelompok asli {j + 1}" for j in range(k)], real=False)


def data_csv(raw, name, label_col):
    df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python")
    y, names = None, None
    if label_col and label_col in df.columns:
        y, names = pd.factorize(df[label_col], sort=True)
        names = [f"{label_col} {v}" for v in names]
        df = df.drop(columns=label_col)
    num = df.select_dtypes("number").dropna()
    if y is not None:
        y = y[num.index]
    num = num.loc[:, num.nunique() > 1]
    if num.shape[1] < 1 or len(num) < 10:
        return None
    return dict(nama=name, X=num.values.astype(float), cols=list(num.columns), y=y, labNames=names, real=True)


def ext_share(X):
    """Proporsi sampel yang punya minimal satu nilai |z| > 3 (nilai ekstrem)."""
    return float((np.abs(zscore(X)) > 3).any(1).mean())


def choose_model(d, alg, basis_pilihan):
    """Aturan dari hasil studi: nilai ekstrem > 2% atau data nyata -> PAM; selain itu K-Means."""
    e = ext_share(d["X"])
    nm_alg = "Genetic Algorithm" if alg == "GA" else "Simulated Annealing"
    if basis_pilihan != "Otomatis":
        b = "kmeans" if basis_pilihan.startswith("K-Means") else "pam"
        return dict(alg=alg, basis=b, nm=f"{nm_alg} dengan pusat {'rata-rata' if b == 'kmeans' else 'medoid'}",
                    why="dipilih sendiri di pengaturan lanjutan")
    if e > .02:
        return dict(alg=alg, basis="pam", nm=f"{nm_alg} dengan pusat medoid",
                    why=f"data memiliki {f(e * 100, 1)}% nilai ekstrem, dan pusat medoid paling tahan terhadap nilai ekstrem")
    if d["real"]:
        return dict(alg=alg, basis="pam", nm=f"{nm_alg} dengan pusat medoid",
                    why="pada data nyata yang kelompoknya bisa saling tumpang tindih, pusat medoid paling sering menemukan jumlah kelompok yang tepat")
    return dict(alg=alg, basis="kmeans", nm=f"{nm_alg} dengan pusat rata-rata",
                why=f"nilai ekstrem hanya {f(e * 100, 1)}% (tidak lebih dari 2%), sehingga pusat rata-rata (K-Means) sudah cukup dan paling cepat")


# ----------------------------------------------------------------------------- status (pengaturan disimpan antar-menu)
DEF = dict(menu="Beranda", src=SRC[0], scn="S1", bm="SIPU-S1", zs=True, show_bench=False, alg="GA", basis="Otomatis",
           kmax=0, seed=2026, budget=3000, popsize=50, pc=0.8, pm=0.1, T0=1.0, cooling=0.95, iterT=20, lambat=False, labcol="(tidak ada)")
for k_, v_ in DEF.items():
    if k_ not in st.session_state:
        st.session_state[k_] = v_
    else:  # trik Streamlit: nilai widget tetap tersimpan walau widget tidak tampil di menu lain
        st.session_state[k_] = st.session_state[k_]


def ke(menu):
    st.session_state.menu = menu


def data_aktif():
    s = st.session_state
    if s.src == SRC[0]:
        return data_wine()
    if s.src == SRC[1]:
        return data_simulasi(s.scn, 2026)
    if s.src == SRC[2] and s.show_bench:
        return data_benchmark(s.bm, 2026)
    if s.src == SRC[3] and s.get("csv_raw"):
        return data_csv(s.csv_raw, s.csv_name, None if s.labcol == "(tidak ada)" else s.labcol)
    return None if s.src == SRC[3] else data_wine()


# ----------------------------------------------------------------------------- pencarian langsung
class LiveEvaluator(core.Evaluator):
    """Evaluator yang sama dengan notebook, ditambah 'kait' (hook): setiap `step` evaluasi
    (1 generasi GA atau 1 tahap suhu SA) posisi pencarian dikirim ke halaman."""
    hook, step = None, 50

    def __call__(self, sol):
        fit = super().__call__(sol)
        if LiveEvaluator.hook and (self.n_eval % LiveEvaluator.step == 0 or self.n_eval == self.budget):
            LiveEvaluator.hook(self)
        return fit


def live_fig(xs, sil, ks, kmax, budget, h=190):
    """Grafik proses: Silhouette terbaik (kuning) dan k terbaik (biru, sumbu kanan)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=sil, name="Silhouette terbaik", line=dict(color=GOLD, width=3)))
    fig.add_trace(go.Scatter(x=xs, y=ks, name="k terbaik", yaxis="y2", line=dict(color=BLUE, width=2, shape="hv")))
    fig.update_layout(height=h, margin=dict(t=6, l=44, r=36, b=34), font=dict(family=FONT, size=12), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="evaluasi", range=[0, budget], gridcolor="#e6edf9"),
                      yaxis=dict(title="Silhouette", range=[-0.1, 1], gridcolor="#e6edf9"),
                      yaxis2=dict(title="k", overlaying="y", side="right", range=[0, kmax + 1], showgrid=False,
                                  dtick=4 if kmax > 12 else 2))
    return fig


PH = {}          # tempat tampilan langsung (hanya ada di menu Penentuan k)
_key = [0]


def tampil_live(xs, sil, ks, kmax, budget):
    if not PH:
        return
    _key[0] += 1
    PH["n"].metric("Evaluasi", f"{xs[-1]:,}".replace(",", ".") if xs else "0")
    PH["k"].metric("k terbaik", ks[-1] if ks else "–")
    PH["s"].metric("Silhouette", f(sil[-1], 3) if sil else "–")
    PH["c"].plotly_chart(live_fig(xs, sil, ks, kmax, budget), width="stretch", config={"displayModeBar": False},
                         key=f"live{_key[0]}")


def analisis(d):
    """Jalankan satu konfigurasi (GA/SA x K-Means/PAM) + pembanding klasik, dengan tampilan langsung."""
    s = st.session_state
    t00 = time.time()
    X = zscore(d["X"]) if s.zs else d["X"].copy()
    m = choose_model(d, s.alg, s.basis)
    prob = core.Problem(X, s.kmax or None)
    rng = np.random.default_rng(int(s.seed))
    k0 = int(rng.integers(2, prob.Kmax + 1))
    method = core.default_init_method(m["basis"])
    init = core.make_initial(prob, k0, method, m["basis"], rng)
    xs, sil, ks, last = [], [], [], [0.0]

    def hook(ev):                               # dipanggil setiap generasi / tahap suhu
        xs.append(ev.n_eval); sil.append(float(ev.best_fit)); ks.append(int(ev.best.k))
        if s.lambat:
            time.sleep(0.05)
        now = time.time()
        if s.lambat or now - last[0] > 0.12 or ev.n_eval >= s.budget:
            last[0] = now
            tampil_live(xs, sil, ks, prob.Kmax, s.budget)

    LiveEvaluator.hook, LiveEvaluator.step = hook, (s.popsize if s.alg == "GA" else s.iterT)
    asli, core.Evaluator = core.Evaluator, LiveEvaluator   # run_ga/run_sa memakai Evaluator versi 'langsung'
    try:
        if s.alg == "GA":
            ev, _ = core.run_ga(prob, m["basis"], init, rng, method, s.budget, pop_size=s.popsize, pc=s.pc, pm=s.pm)
        else:
            ev, _ = core.run_sa(prob, m["basis"], init, rng, s.budget, T0=s.T0, cooling=s.cooling, iter_per_T=s.iterT)
    finally:
        core.Evaluator, LiveEvaluator.hook = asli, None
    kl = core.classic_k(X, prob.Kmax, seed=int(s.seed), with_gap=True, B=5)
    lab = np.asarray(ev.best.labels)
    out = dict(d=d, X=X, m=m, zs=s.zs, Kmax=prob.Kmax, k=int(ev.best.k), fit=float(ev.best_fit), labels=lab,
               evals=ev.n_eval, budget=s.budget, xs=xs, sil=sil, ks=ks, kl=kl, k0=k0,
               hop=core.hopkins(X), ext=ext_share(d["X"]), seconds=time.time() - t00,
               pts=PCA(2, random_state=0).fit_transform(X), alg=s.alg)
    if d.get("y") is not None:
        keep = d["y"] >= 0
        out["ari"] = float(adjusted_rand_score(d["y"][keep], lab[keep]))
    return out


# ----------------------------------------------------------------------------- menu atas
c1, c2, c3 = st.columns([1.4, 4.0, 0.6], vertical_alignment="center")
c1.markdown(f'<div class="brand"><img src="data:image/png;base64,{b64("assets/logo_its.png")}" alt="Logo ITS">'
            f'<span>Cluster<b>Evolve</b></span></div>', unsafe_allow_html=True)
with c2:
    st.segmented_control("Menu", MENU, key="menu", label_visibility="collapsed",
                         format_func=lambda m: f"{MENU.index(m) + 1}  {m}")
c3.markdown(f'<div class="statlogo"><img src="data:image/png;base64,{b64("assets/logo_stat.png")}" '
            f'alt="Logo Departemen Statistika ITS"></div>', unsafe_allow_html=True)
menu = st.session_state.menu or st.session_state.get("menu_lama", "Beranda")   # klik ulang menu aktif tidak mengosongkan halaman
st.session_state.menu_lama = menu


def judul(h, p):
    html(f'<div class="vhead"><h2>{h}</h2><p>{p}</p></div>')


# ----------------------------------------------------------------------------- 2. PENENTUAN K (bagian input dulu)
jalan = False
if menu == "Penentuan k":
    judul("Penentuan jumlah kelompok (k)",
          "Pilih data di kolom kiri, tekan tombol, lalu lihat jawaban dan rekomendasinya di kolom tengah dan kanan.")
    pen = st.container(key="pen")              # pembungkus agar tiga kartu sama tinggi (lihat CSS .st-key-pen)
    k1, k2, k3 = pen.columns(3, gap="medium")
    with k1:
        with kartu():
            html('<div class="ttl"><i>1</i>Data &amp; pengaturan</div>')
            pil = [x for x in SRC if x != SRC[2] or st.session_state.show_bench]
            if st.session_state.src not in pil:
                st.session_state.src = SRC[0]
            st.radio("Sumber data", pil, key="src", label_visibility="collapsed")
            st.toggle("Tampilkan data benchmark SIPU", key="show_bench",
                      help="Data uji baku Fränti & Sieranoja (2018) dengan jumlah kelompok asli yang sudah diketahui.")
            if st.session_state.src == SRC[1]:
                st.selectbox("Pola data", list(SCN), key="scn", format_func=lambda k: SCN[k])
            elif st.session_state.src == SRC[2]:
                st.selectbox("Instance benchmark", list(BENCH), key="bm", format_func=lambda k: BENCH[k])
                html('<p class="muted n400">Data uji baku dengan k asli yang sudah diketahui. Pada Unbalance, Silhouette '
                     'cenderung memilih 2 kelompok (keterbatasan fungsi objektif, dibahas di laporan).</p>')
            elif st.session_state.src == SRC[3]:
                up = st.file_uploader("Unggah berkas CSV (kolom angka)", type=["csv", "txt"])
                if up is not None:
                    st.session_state.csv_raw, st.session_state.csv_name = up.getvalue(), up.name
                if st.session_state.get("csv_raw"):
                    head = pd.read_csv(io.BytesIO(st.session_state.csv_raw), sep=None, engine="python", nrows=5)
                    opsi = ["(tidak ada)"] + list(head.columns)
                    if st.session_state.labcol not in opsi:
                        st.session_state.labcol = next((c for c in head.columns
                                                        if str(c).strip().lower() in core.LABEL_CANDIDATES), "(tidak ada)")
                    st.selectbox("Kolom label untuk pembanding (opsional)", opsi, key="labcol")
            st.checkbox("Samakan skala variabel (z-score)", key="zs",
                        help="Disarankan bila satuan variabel berbeda, misalnya gram dan persen.")
            with st.expander("Pengaturan lanjutan"):
                st.radio("Algoritma", ["GA", "SA"], key="alg", horizontal=True,
                         format_func=lambda a: "Genetic Algorithm" if a == "GA" else "Simulated Annealing")
                st.selectbox("Pusat kelompok", ["Otomatis", "K-Means (rata-rata)", "PAM (medoid)"], key="basis")
                a_, b_ = st.columns(2)
                a_.number_input("Batas k (0 = otomatis)", 0, 40, key="kmax")
                b_.number_input("Seed acak", 0, 10**6, key="seed")
                st.slider("Anggaran evaluasi", 500, 6000, step=500, key="budget")
                if st.session_state.alg == "GA":
                    st.slider("Ukuran populasi", 10, 100, step=10, key="popsize")
                    st.slider("Peluang crossover pc", 0.0, 1.0, step=0.1, key="pc")
                    st.slider("Peluang mutasi pm", 0.0, 1.0, step=0.05, key="pm")
                else:
                    st.select_slider("Suhu awal T0", [0.1, 0.5, 1.0, 2.0, 5.0], key="T0")
                    st.select_slider("Laju pendinginan α", [0.80, 0.90, 0.95, 0.99], key="cooling")
                    st.slider("Iterasi per suhu", 5, 50, step=5, key="iterT")
                st.checkbox("Mode demo (perlambat animasi)", key="lambat")
            d_now = data_aktif()
            if d_now is None:
                st.info("Unggah berkas CSV berisi minimal 10 baris angka.")
            else:
                html(f'<p class="muted">Data: <b>{d_now["nama"]}</b> · {len(d_now["X"]):,} sampel · '
                     f'{d_now["X"].shape[1]} variabel</p>'.replace(",", "."))
            jalan = st.button("Temukan jumlah kelompok", type="primary", width="stretch", disabled=d_now is None)
            html('<div class="ttl" style="margin-top:10px;font-size:16px">Proses pencarian</div>')
            m1, m2, m3 = st.columns(3)
            PH.update(n=m1.empty(), k=m2.empty(), s=m3.empty(), c=st.empty(), i=st.empty())
            replay = st.button("▶ Putar ulang", width="stretch")

# ----------------------------------------------------------------------------- menjalankan analisis
if jalan or "hasil" not in st.session_state:
    d_run = data_aktif() or data_wine()
    with st.spinner("Mencari jumlah kelompok terbaik…"):
        st.session_state.hasil = analisis(d_run)
R = st.session_state.hasil

# ----------------------------------------------------------------------------- olah hasil (dipakai semua menu)
d, lab, n, kl, k = R["d"], R["labels"], len(R["labels"]), R["kl"], R["k"]
sz = np.bincount(lab, minlength=k)
is_mini = sz < max(5, round(.05 * n))
n_mini = int(is_mini.sum())
k_rek = k - n_mini                                       # rekomendasi = jumlah kelompok utama
others = [o for o in [("Silhouette sweep", kl["k_silhouette"]), ("Elbow", kl["k_elbow"]), ("Gap statistic", kl.get("k_gap"))]
          if o[1] is not None]
agree = sum(o[1] == k_rek for o in others)
yk, yc = (("Sangat yakin", "#9ad66b") if agree == len(others) and not n_mini else
          ("Cukup yakin", "#ffd76a") if agree >= 1 else ("Perlu dicek", "#ffab91"))
S = R["fit"]
kuat = ("pemisahan antarkelompok jelas" if S >= .51 else "pemisahan antarkelompok sedang" if S >= .26
        else "pemisahan antarkelompok lemah")
Z = zscore(d["X"])
M = np.array([Z[lab == h].mean(0) for h in range(k)])
F = (sz[:, None] * M ** 2).sum(0) / n
top_var = [d["cols"][j] for j in np.argsort(-F)[:3]]
order = sorted(range(k), key=lambda h: (is_mini[h], -sz[h]))
nama, col = {}, {}
for i, h in enumerate(order):
    nama[h] = f"Kelompok kecil {i + 1 - k_rek}" if is_mini[h] else f"Kelompok {i + 1}"
    col[h] = RED if is_mini[h] else CL[i % len(CL)]
big = [h for h in order if not is_mini[h]][0]


def word(z):
    return "jauh lebih tinggi" if z >= 1 else "lebih tinggi" if z >= .5 else "jauh lebih rendah" if z <= -1 else "lebih rendah"


def ciri(h, m=2):
    tr = sorted([(z, j) for j, z in enumerate(M[h]) if abs(z) >= .5], key=lambda x: -abs(x[0]))[:m]
    return ", ".join(f"{d['cols'][j]} {word(z)}" for z, j in tr) or "nilai mendekati rata-rata"


# ----------------------------------------------------------------------------- 1. BERANDA
if menu == "Beranda":
    def hero_svg():
        g = np.random.default_rng(11)
        C = [(130, 120, CL[0]), (300, 90, CL[1]), (440, 170, CL[2]), (210, 250, CL[4]), (390, 290, CL[3])]
        s = ""
        for cx, cy, c in C:
            s += f'<circle cx="{cx}" cy="{cy}" r="64" fill="{c}" opacity=".08"/>'
            for _ in range(46):
                r, t = abs(g.normal()) * 24, g.uniform(0, 2 * np.pi)
                s += (f'<circle cx="{cx + r * np.cos(t):.1f}" cy="{cy + r * np.sin(t):.1f}" r="{3 + 3 * g.random():.1f}" '
                      f'fill="{c}" opacity="{.55 + .4 * g.random():.2f}"/>')
            s += f'<circle cx="{cx}" cy="{cy}" r="9" fill="#fff" stroke="{c}" stroke-width="4"/>'
        return f'<svg viewBox="0 0 560 360">{s}</svg>'

    h1, h2 = st.columns(2, gap="large", vertical_alignment="center")
    with h1:
        html('<div class="hero"><span class="kick">● Genetic Algorithm · Simulated Annealing · Silhouette</span>'
             '<h1>Berapa <em>kelompok</em> yang sebenarnya ada di data Anda?</h1>'
             '<p class="lead">ClusterEvolve mencari jumlah kelompok terbaik secara otomatis. Pilih data, tekan satu tombol, '
             'lalu baca rekomendasi jumlah kelompok, ciri setiap kelompok, dan kesimpulannya.</p></div>')
        b1, b2, _ = st.columns([1.2, 1.2, 1.6])
        b1.button("Mulai tentukan k ›", type="primary", width="stretch", on_click=ke, args=("Penentuan k",))
        b2.button("Lihat contoh hasil", width="stretch", on_click=ke, args=("Kenali kelompok",))
    with h2:
        html(f'<div class="art">{hero_svg()}<div class="badge b"><b>{k_rek}</b><span>kelompok ditemukan<br>'
             f'<span class="muted n400">pada data {d["nama"]}</span></span></div>'
             f'<div class="badge a"><b>{R["budget"]:,}'.replace(",", ".") + '</b><span>evaluasi Silhouette<br>'
             '<span class="muted n400">per pencarian</span></span></div></div>')
    st.write("")
    FT = [(IC_UP, "Langkah 1", "Pilih data", "Contoh data anggur, data simulasi, atau unggah CSV sendiri. Skala variabel bisa disamakan dengan z-score."),
          (IC_LINE, "Langkah 2", "GA / SA mencari", "Jumlah kelompok dan pusatnya dicari bersama. Prosesnya tampil langsung di layar."),
          (IC_BAR, "Langkah 3", "Rekomendasi k", "Jumlah kelompok terbaik, tingkat keyakinan, dan perbandingan dengan Silhouette sweep, Elbow, dan Gap."),
          (IC_GRP, "Langkah 4", "Kenali & unduh", "Ciri setiap kelompok dalam kalimat sederhana, kesimpulan, dan label kelompok dalam CSV.")]
    for c_, (ic, nn, t, p) in zip(st.columns(4, gap="medium"), FT):
        with c_.container(border=True, height=250, key=f"cardft{nn[-1]}"):
            html(f'<div class="feat"><div class="ic">{ic}</div><div class="n" style="margin-top:8px">{nn}</div>'
                 f'<h3>{t}</h3><p>{p}</p></div>')

# ----------------------------------------------------------------------------- 2. PENENTUAN K (hasil)
if menu == "Penentuan k":
    tampil_live(R["xs"], R["sil"], R["ks"], R["Kmax"], R["budget"])
    PH["i"].markdown(f'<p class="muted n400">Selesai dalam {f(R["seconds"], 1)} detik, mulai dari k awal = {R["k0"]}. '
                     'Garis kuning: Silhouette terbaik. Garis biru: k dari solusi terbaik.</p>', unsafe_allow_html=True)
    if replay:
        nn = len(R["xs"])
        for j in range(1, nn + 1, max(1, nn // 40)):
            tampil_live(R["xs"][:j], R["sil"][:j], R["ks"][:j], R["Kmax"], R["budget"])
            time.sleep(0.08)
        tampil_live(R["xs"], R["sil"], R["ks"], R["Kmax"], R["budget"])
    with k2:
        with kartu():
            html('<div class="ttl"><i>2</i>Jawaban utama (hasil GA/SA)</div>')
            kecil = (f"Ada juga {n_mini} kelompok sangat kecil ({' dan '.join(str(sz[h]) for h in range(k) if is_mini[h])} "
                     "sampel) yang sebaiknya dicek terpisah. ") if n_mini else ""
            html(f'<div class="big"><div class="num">{k_rek}<small>KELOMPOK</small></div><div>'
                 f'<h3>Data {d["nama"]} paling cocok dibagi menjadi {k_rek} kelompok{" utama" if n_mini else ""}.</h3>'
                 f'<p>{kecil}' + (f'Skor kecocokan solusi {R["alg"]} ({k} kelompok termasuk {n_mini} kelompok kecil): {f(S)}, {kuat}.' if n_mini else f'Skor kecocokan {f(S)}: {kuat}.') + f'</p><span class="pill" style="background:{yc}">{yk}</span></div></div>')
            a_, b_ = st.columns(2)
            a_.metric("Sampel", f"{n:,}".replace(",", "."))
            b_.metric("Variabel", d["X"].shape[1])
            a_.metric("Kelompok terbesar", pct(sz[big] / n))
            b_.metric("Waktu hitung", f"{f(R['seconds'], 1)} d")
            ins = (f"<b>Insight:</b> <span class='n400'>kelompok terbesar adalah <b>{nama[big]}</b> ({pct(sz[big] / n)} data). "
                   f"Variabel yang paling membedakan antarkelompok: <b>{', '.join(top_var)}</b>.")
            if R.get("ari") is not None:
                a2 = R["ari"]
                ins += (f" Pembagian ini {'sangat sesuai' if a2 >= .8 else 'cukup sesuai' if a2 >= .5 else 'kurang sesuai'} "
                        f"dengan label asli (ARI {f(a2)}).")
            html(f'<div class="insight">{ins}</span></div>')
            html(f'<p class="muted n400">Dihitung dengan {R["m"]["nm"]}, karena {R["m"]["why"]}. '
                 f'Dicoba {R["Kmax"] - 1} kemungkinan jumlah kelompok (2 sampai {R["Kmax"]}).</p>')
    with k3:
        with kartu():
            html('<div class="ttl"><i>3</i>Bukti &amp; alternatif k</div>'
                 '<p class="muted n400">Pembanding klasik: skor K-Means biasa (Silhouette sweep) untuk setiap k. '
                 'Makin tinggi batang, makin jelas pemisahan antarkelompok.</p>')
            ksw, sw = kl["ks"], kl["silhouette"]
            fig = go.Figure(go.Bar(x=ksw, y=sw, text=[f(v) for v in sw], textposition="outside",
                                   marker_color=[GOLD if kk == k_rek else "#8fb5f5" if (kk == k and n_mini) else "#c9dcfb" for kk in ksw],
                                   hovertemplate="%{x} kelompok: skor %{y:.3f}<extra></extra>"))
            fig.update_layout(height=310, margin=dict(t=14, l=48, r=8, b=50), font=dict(family=FONT, size=12),
                              xaxis=dict(title="jumlah kelompok (K-Means biasa)", dtick=2 if len(ksw) > 14 else 1),
                              yaxis=dict(title="skor (Silhouette)", range=[0, max(sw) * 1.25], gridcolor="#e6edf9"),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            html('<div style="height:14px"></div>')       # jarak antara grafik dan kartu rekomendasi
            dukung = [o[0] for o in others if o[1] == k_rek]
            h_ = (f'<div class="opt main"><div class="kk">{k_rek}</div><div><b>Rekomendasi: {k_rek} kelompok</b><br>'
                  f'<span class="muted n400">{"Didukung " + str(agree) + " dari " + str(len(others)) + " cara klasik (" + ", ".join(dukung) + ")." if agree else "Berbeda dengan cara klasik; periksa ciri kelompok sebelum dipakai."}</span></div></div>')
            alt = []
            if n_mini:
                alt.append((k, f"Kalau kelompok kecil ikut dihitung, ada {k} kelompok. Skornya sedikit lebih tinggi, tetapi "
                               f"{n_mini} kelompok hanya berisi beberapa sampel di perbatasan."))
            for nm_, kk in others:
                if kk != k_rek and all(kk != x[0] for x in alt):
                    alt.append((kk, f"Cara {nm_} menyarankan {kk} kelompok."))
            h_ += "".join(f'<div class="opt"><div class="kk">{kk}</div><div><b>Alternatif: {kk} kelompok</b><br>'
                          f'<span class="muted n400">{t}</span></div></div>' for kk, t in alt)
            html(h_ + '<p class="muted">Skor kecocokan berkisar −1 sampai 1. Di atas 0,5 berarti kelompok terpisah jelas, '
                      '0,25–0,5 sedang, di bawah 0,25 lemah.</p>')
    _, nx = st.columns([3, 1])
    nx.button("Lanjut: Kenali setiap kelompok ›", type="primary", width="stretch", on_click=ke, args=("Kenali kelompok",))

# ----------------------------------------------------------------------------- 3. KENALI KELOMPOK
if menu == "Kenali kelompok":
    judul("Kenali setiap kelompok",
          "Ciri dibandingkan dengan rata-rata seluruh data: batang ke kanan berarti lebih tinggi, ke kiri lebih rendah.")
    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with kartu(620):
            html('<div class="ttl"><i>A</i>Ciri setiap kelompok</div>')
            cards = ""
            for h in order:
                tr = sorted([(z, j) for j, z in enumerate(M[h]) if abs(z) >= .5], key=lambda x: -abs(x[0]))[:4]
                rows = "".join(
                    f'<div class="trait"><span><b>{d["cols"][j]}</b> <span class="n400">{word(z)}</span></span><span class="meter">'
                    f'<i style="{"left:50%" if z > 0 else "right:50%"};width:{min(50, abs(z) / 2.5 * 50):.0f}%;'
                    f'background:{BLUE if z > 0 else RED}"></i></span></div>' for z, j in tr) \
                    or '<p class="muted n400">Nilai semua variabel mendekati rata-rata seluruh data.</p>'
                lab_txt = ""
                if d.get("y") is not None and d.get("labNames"):
                    yy = d["y"][(lab == h) & (d["y"] >= 0)]
                    if len(yy):
                        bb = np.bincount(yy).argmax()
                        lab_txt = f'<div class="lab">{pct((yy == bb).mean())} anggotanya berasal dari {d["labNames"][bb]}</div>'
                mini_txt = ('<p class="muted n400">Kelompok sangat kecil, kemungkinan sampel di antara dua kelompok atau nilai '
                            'tidak biasa. Sebaiknya dicek satu per satu.</p>') if is_mini[h] else ""
                cards += (f'<div class="gcard{" mini" if is_mini[h] else ""}" style="--c:{col[h]}"><h4>{nama[h]} '
                          f'<small>{sz[h]} sampel · {pct(sz[h] / n)}</small></h4><div class="share"><i style="width:'
                          f'{sz[h] / n * 100:.1f}%"></i></div>{mini_txt}{rows}{lab_txt}</div>')
            html(f'<div class="groups">{cards}</div>')
    with g2:
        with kartu(620):
            html('<div class="ttl"><i>B</i>Peta sebaran kelompok</div>')
            k_coba = st.select_slider("Coba jumlah kelompok lain", options=list(range(2, R["Kmax"] + 1)), value=k,
                                      help="Geser untuk melihat pembagian dengan k berbeda (dihitung ulang dengan K-Means).")
            P2 = R["pts"]
            if k_coba == k:
                lab_map, nm_map, col_map = lab, nama, col
                info_k = f"Menampilkan hasil {R['alg']} (k = {k}), skor kecocokan {f(S, 3)}."
            else:
                lab_map = KMeans(k_coba, n_init=5, random_state=0).fit(R["X"]).labels_
                nm_map = {h: f"Kelompok {h + 1}" for h in range(k_coba)}
                col_map = {h: CL[h % len(CL)] for h in range(k_coba)}
                s_coba = core.silhouette_fast(core.squareform(core.pdist(R["X"])), lab_map)
                info_k = (f"Pembagian dengan k = {k_coba} (K-Means), skor kecocokan {f(s_coba, 3)} "
                          f"({'lebih tinggi' if s_coba > S else 'lebih rendah'} dari hasil utama {f(S, 3)}).")
            fig = go.Figure()
            for h in sorted(set(lab_map.tolist()), key=lambda h: order.index(h) if k_coba == k else h):
                sel = lab_map == h
                mn = k_coba == k and is_mini[h]
                fig.add_trace(go.Scatter(x=P2[sel, 0], y=P2[sel, 1], mode="markers", name=nm_map[h],
                                         marker=dict(size=11 if mn else 8, color=col_map[h], symbol="diamond" if mn else "circle",
                                                     line=dict(width=.7, color="#fff"))))
            fig.update_layout(height=410, margin=dict(t=6, l=40, r=10, b=60), font=dict(family=FONT, size=12),
                              xaxis=dict(title="arah 1", showticklabels=False, zeroline=False, gridcolor="#e6edf9"),
                              yaxis=dict(title="arah 2", showticklabels=False, zeroline=False, gridcolor="#e6edf9"),
                              legend=dict(orientation="h", y=-0.14), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            html(f'<p class="muted n400">{info_k} Peta dua dimensi ini hanya untuk melihat sebaran; pengelompokan dihitung '
                 'dari semua variabel.</p>')
    _, nx = st.columns([3, 1])
    nx.button("Lanjut: Kesimpulan & unduh ›", type="primary", width="stretch", on_click=ke, args=("Kesimpulan & unduh",))

# ----------------------------------------------------------------------------- 4. KESIMPULAN & UNDUH
if menu == "Kesimpulan & unduh":
    judul("Kesimpulan & unduh hasil",
          "Ringkasan hasil untuk data yang sedang dianalisis, catatan penting, dan label kelompok setiap sampel.")
    s1, s2 = st.columns(2, gap="medium")
    with s1:
        with kartu(680):
            K = [f"Data <b>{d['nama']}</b> paling cocok dibagi menjadi <b>{k_rek} kelompok{' utama' if n_mini else ''}</b> "
                 f"dengan skor kecocokan {f(S)} ({kuat}).",
                 f"Tingkat keyakinan: <b>{yk}</b>. " + (f"Didukung {agree} dari {len(others)} cara klasik." if agree else
                                                     "Berbeda dengan cara klasik, jadi sebaiknya dicek ciri kelompoknya.")]
            K += [f"<b>{nama[h]}</b> ({pct(sz[h] / n)} data): {ciri(h)}." for h in order if not is_mini[h]]
            K.append(f"Variabel yang paling membedakan antarkelompok: <b>{', '.join(top_var)}</b>.")
            if n_mini:
                K.append(f"Ada <b>{n_mini} kelompok sangat kecil</b> yang sebaiknya dicek satu per satu.")
            if R.get("ari") is not None:
                a2 = R["ari"]
                K.append(f"Dibandingkan label asli, pembagian ini {'sangat sesuai' if a2 >= .8 else 'cukup sesuai' if a2 >= .5 else 'kurang sesuai'} (ARI {f(a2)}).")
            K.append(f"Model: {R['m']['nm']}.")
            html('<div class="ttl"><i>A</i>Kesimpulan</div><ul class="concl">' +
                 "".join(f'<li><i>{i + 1}</i><span class="n400">{t}</span></li>' for i, t in enumerate(K)) + "</ul>")
            N = []
            h_ = R["hop"]
            N.append((GREEN, f"Data memang cenderung membentuk kelompok (statistik Hopkins {f(h_)}), jadi hasil pengelompokan layak dipakai.")
                     if h_ >= .7 else (GOLD, f"Kecenderungan data membentuk kelompok tergolong sedang (Hopkins {f(h_)}). Gunakan hasil dengan hati-hati.")
                     if h_ >= .6 else (RED, f"Data hampir tidak menunjukkan kelompok alami (Hopkins {f(h_)}). Hasil pengelompokan mungkin kurang bermakna."))
            if n_mini:
                N.append((RED, f"{n_mini} kelompok sangat kecil terdeteksi. Algoritma memisahkan sampel di perbatasan agar skor naik; "
                               f"karena itu rekomendasi memakai {k_rek} kelompok utama."))
            if R["ext"] > .02:
                N.append((GOLD, f"{f(R['ext'] * 100, 1)}% sampel memiliki nilai ekstrem. Pusat kelompok memakai medoid supaya tidak tertarik oleh nilai ekstrem."))
            if not R["zs"]:
                sd = d["X"].std(0)
                r_ = sd.max() / max(sd.min(), 1e-12)
                if r_ > 10:
                    N.append((RED, f"Skala variabel sangat berbeda (rasio {f(r_, 0)} kali) tetapi standarisasi dimatikan. "
                                   "Aktifkan \"Samakan skala variabel\" agar hasil tidak didominasi satu variabel."))
            N.append((BLUE, f"Cara klasik sebagai pembanding: Silhouette sweep memilih {kl['k_silhouette']}, Elbow {kl['k_elbow']}, "
                            f"dan Gap statistic {kl.get('k_gap', '–')} kelompok."))
            html('<div class="ttl" style="margin-top:14px"><i>B</i>Catatan untuk Anda</div>' +
                 "".join(f'<div class="note"><span class="d" style="background:{c_}"></span><span class="n400">{t}</span></div>'
                         for c_, t in N))
    with s2:
        with kartu(680):
            html('<div class="ttl"><i>C</i>Unduh hasil</div>')
            out = pd.DataFrame(d["X"], columns=d["cols"])
            out.insert(0, "kelompok", [nama[h] for h in lab])
            if d.get("y") is not None:
                out["label_asli"] = ["pencilan" if v < 0 else (d["labNames"][v] if d.get("labNames") else v + 1) for v in d["y"]]
            st.download_button("Unduh kelompok setiap sampel (CSV)", out.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_kelompok_clusterevolve.csv", mime="text/csv", type="primary", width="stretch")
            st.dataframe(out, width="stretch", hide_index=True, height=500)
            html(f'<p class="muted n400">Tabel berisi {n:,} baris; berkas CSV memuat semua baris dan kolom.</p>'.replace(",", "."))

html('<div class="foot"><span>ClusterEvolve · Proyek Akhir Komputasi Statistika Intensif, Magister Statistika ITS</span>'
     '<span>Agustina Dwi Hartati (3006252007) · Dosen pengampu Dr. Irhamah, S.Si., M.Si.</span></div>')
