# -*- coding: utf-8 -*-
# =============================================================================
# ClusterEvolve_analisis.py: versi skrip dari ClusterEvolve_analisis.ipynb
# Penjelasan (sel markdown) ditulis sebagai komentar; kode sama persis dengan notebook.
# Cara menjalankan (dari folder utama repositori):  python notebook/ClusterEvolve_analisis.py
# Disusun oleh Agustina Dwi Hartati (3006252007) · Dosen pengampu: Dr. Irhamah, S.Si., M.Si.
# =============================================================================
try:
    from IPython.display import display      # tampilan tabel bila dijalankan di Jupyter
except ImportError:
    display = print                          # bila dijalankan sebagai skrip biasa

# # ClusterEvolve: Menentukan Jumlah Cluster Optimal dengan GA, SA, dan Basis K-Means/PAM
#
# **Final Project Komputasi Statistika Intensif · Program Magister Statistika ITS**
#
# Disusun oleh **Agustina Dwi Hartati** (NRP 3006252007) · Dosen pengampu **Dr. Irhamah, S.Si., M.Si.**
#
# Masalah yang mau saya selesaikan di project ini sebenarnya sederhana tapi sering bikin bingung: **berapa jumlah cluster (k) yang paling pas untuk suatu data?** Biasanya k ditentukan dengan cara coba-coba, misalnya bikin grafik Elbow atau menghitung Silhouette untuk k = 2, 3, 4, dst. lalu pilih yang paling bagus.
#
# Di project ini saya mencoba pendekatan lain: **k dicari bersamaan dengan posisi pusat cluster** memakai dua algoritma metaheuristik, yaitu **Genetic Algorithm (GA)** dan **Simulated Annealing (SA)**. Jadi pengguna tidak perlu menentukan k di awal, cukup memberi batas atas pencarian (Kmax). Fungsi yang dimaksimumkan adalah **rata-rata Silhouette**.
#
# Setiap algoritma dijalankan dengan dua cara menentukan pusat cluster (basis): **K-Means** (pusat = rata-rata) dan **PAM** (pusat = medoid, titik data asli). Jadi ada 2 × 2 = **4 konfigurasi** yang dibandingkan.
#
# Data yang dipakai ada tiga jenis, dan ketiganya saling melengkapi:
# - **Data simulasi S1–S4** (dibangkitkan sendiri): menguji tiap faktor secara terkontrol, satu faktor diubah per skenario.
# - **Instance benchmark SIPU** (Fränti & Sieranoja, 2018): dataset uji standar yang dipakai banyak penelitian clustering, supaya hasilnya bisa dibandingkan dengan literatur.
# - **Data nyata Wine**: menguji perilaku metode pada data sungguhan.
#
# Alur notebook ini mengikuti 5 langkah di rancangan:
#
# | Langkah | Isi | Bagian di notebook |
# |---|---|---|
# | 1. Data | 4 skenario data simulasi (S1–S4), 6 instance benchmark SIPU, data nyata Wine, EDA, lalu pra-pemrosesan | Langkah 1 |
# | 2. Inisialisasi | k awal acak dari 2 sampai Kmax, pusat awal k-means++ / medoid acak | Langkah 2 |
# | 3. Optimasi k dan pusat | GA dan SA, masing-masing dengan basis K-Means dan PAM | Langkah 3 |
# | 4. Output | k optimal, pusat, label, kurva konvergensi, lintasan k, waktu | Langkah 4 |
# | 5. Evaluasi | Silhouette, DB, CH, ARI, NMI, k recovery rate, uji Friedman–Nemenyi | Langkah 5 |
#
# **Tautan repositori GitHub:** https://github.com/[username]/clusterevolve  ·  **Aplikasi web:** https://[username].github.io/clusterevolve/
#
# ### Cara menjalankan
#
# | | Kaggle | Komputer sendiri |
# |---|---|---|
# | Persiapan | *Add Input* → dataset `agustinadwihartati/datset` | `pip install -r requirements.txt` |
# | Data | dibaca otomatis dari `/kaggle/input/...` | dibaca otomatis dari folder `data/` di samping notebook |
# | Menjalankan | *Run All* | buka di Jupyter/VS Code → *Run All* |
#
# - Waktu jalan penuh (`MODE_CEPAT = False`, 30 replikasi) sekitar 25–40 menit dengan 4 CPU.
# - Untuk sekadar memastikan semua sel bisa jalan, ubah `MODE_CEPAT = True` di bagian 0.2 (3 replikasi, ±3–5 menit). Hasil mode cepat **tidak** untuk dilaporkan.
# - Kalau file data tidak ditemukan sama sekali, notebook memakai Wine bawaan `scikit-learn` dan mengunduh benchmark SIPU dari GitHub (perlu internet).
# - Semua hasil tabel tersimpan di folder `hasil/`.
#

# ## 0. Persiapan
#
# ### 0.1 Library yang dipakai
#
# Saya sengaja hanya memakai library yang sudah ada di Kaggle (di komputer sendiri cukup `pip install -r requirements.txt`):
#
# - **numpy, pandas**: olah angka dan tabel.
# - **scipy**: fungsi distribusi normal dan khi-kuadrat (untuk membangkitkan data), uji Friedman, distribusi studentized range (untuk Nemenyi), dan clustering hierarki Ward.
# - **scikit-learn**: K-Means untuk pembanding klasik, standarisasi z-score, PCA hanya untuk menggambar plot sebaran dua dimensi (visualisasi, bukan bagian metode), dan metrik evaluasi (Silhouette, DB, CH, ARI, NMI).
# - **joblib**: menjalankan replikasi secara paralel supaya lebih cepat.
# - **matplotlib, seaborn**: grafik.
#
# Algoritma GA, SA, dan PAM saya tulis sendiri (tidak pakai library jadi), supaya setiap langkahnya bisa dijelaskan dan dikontrol, terutama soal jumlah evaluasi.

# ==============================================================================
# LANGKAH 0. Persiapan: memuat pustaka (NumPy, SciPy, pandas, scikit-learn, joblib, matplotlib) dan gaya grafik.
# ==============================================================================
import os, glob, time, json, warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2, norm, friedmanchisquare, rankdata, studentized_range
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 250)
WARNA = {"GA-KMeans": "#1f5f8b", "GA-PAM": "#6fa8dc", "SA-KMeans": "#b23a48",
         "SA-PAM": "#f08a8a", "Klasik (Silhouette sweep)": "#8d99ae"}
URUTAN = list(WARNA)
print("Library siap. numpy", np.__version__, "| pandas", pd.__version__)

# ### 0.2 Pengaturan eksperimen
#
# Semua angka penting saya kumpulkan di satu sel supaya gampang diubah:
#
# - `R = 30`: jumlah **replikasi** per skenario. Satu replikasi = satu data baru yang dibangkitkan dengan seed berbeda, lalu dianalisis oleh **semua** konfigurasi. Replikasi ini *bukan* populasi GA (populasi GA adalah 50 solusi di dalam satu kali jalan GA).
# - `BUDGET = 3000`: batas jumlah evaluasi fungsi objektif per jalan. Satu evaluasi = satu kali menghitung Silhouette untuk satu solusi. Saya pakai jumlah evaluasi (bukan jumlah generasi/iterasi) karena satuan ini **setara untuk GA dan SA**: GA = 50 solusi × 60 generasi = 3.000, SA = 20 iterasi × 150 tahap suhu = 3.000.
# - `SEED_AWAL`: titik awal bilangan acak, supaya hasil bisa diulang persis.
# - `MODE_CEPAT`: kalau `True`, replikasi dikurangi (R = 3, R_PARAM = 2) hanya untuk uji jalan.
# - `DATA_PATH`: dicari otomatis, pertama folder dataset Kaggle, lalu folder `data/` lokal.

# ==============================================================================
# Pengaturan eksperimen: mode uji cepat, banyak replikasi, anggaran evaluasi (kriteria penghentian), seed, dan lokasi data.
# ==============================================================================
MODE_CEPAT = False         # True = uji jalan cepat (R = 3); hasil mode cepat tidak untuk dilaporkan
R = 3 if MODE_CEPAT else 30   # replikasi per skenario
BUDGET = 3000              # kriteria penghentian: maksimal evaluasi fungsi objektif (Silhouette) per jalan
SEED_AWAL = 2026           # seed awal supaya hasil bisa diulang persis
N_JOBS = -1                # -1 = pakai semua CPU

# Lokasi data: dataset Kaggle dulu, kalau tidak ada pakai folder data/ lokal (berisi wine.csv dan file SIPU)
KANDIDAT_DATA = ["/kaggle/input/datasets/agustinadwihartati/datset", "data", os.path.join("..", "data")]
DATA_PATH = next((d for d in KANDIDAT_DATA if os.path.isdir(d)), "data")
WINE_PATH = DATA_PATH
OUT_DIR = "hasil"
os.makedirs(OUT_DIR, exist_ok=True)
print(f"R = {R}, budget = {BUDGET} evaluasi, CPU = {os.cpu_count()}, data = {DATA_PATH}, mode cepat = {MODE_CEPAT}")

# ---
# ## Langkah 1 — Data
#
# ### 1.1 Materi: data simulasi dari campuran normal multivariat
#
# Data simulasi dipakai karena di sini **kebenarannya diketahui**: saya tahu ada berapa cluster dan setiap titik berasal dari cluster mana. Dengan begitu saya bisa menilai apakah metode benar-benar menemukan k yang benar, bukan sekadar memberi angka.
#
# Data dibangkitkan dari **campuran normal multivariat** dengan K komponen:
#
# $$f(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \, \phi(\mathbf{x};\, \boldsymbol\mu_k,\, \sigma^2 \mathbf I)$$
#
# dengan $\pi_k$ proporsi tiap cluster, $\boldsymbol\mu_k$ pusatnya, dan $\sigma^2\mathbf I$ kovarians (bentuk cluster bulat dan ukurannya sama).
#
# **Bagaimana mengatur seberapa "susah" datanya?** Saya mengikuti Maitra & Melnykov (2010), yang mengukur kesulitan clustering dengan **overlap**. Overlap antara cluster i dan j adalah jumlah dua peluang salah klasifikasi:
#
# $$\omega_{j|i} = P\big(\pi_i\phi(\mathbf X;\boldsymbol\mu_i,\Sigma_i) < \pi_j\phi(\mathbf X;\boldsymbol\mu_j,\Sigma_j) \;\big|\; \mathbf X \sim N(\boldsymbol\mu_i,\Sigma_i)\big), \qquad \omega_{ij} = \omega_{j|i} + \omega_{i|j}$$
#
# Lalu $\bar\omega$ adalah rata-rata $\omega_{ij}$ untuk semua pasangan. Makin besar $\bar\omega$, makin tumpang tindih clusternya. Karena kovariansnya $\sigma^2\mathbf I$, peluang ini punya rumus tertutup:
#
# $$\omega_{j|i} = \Phi\!\left(-\frac{\Delta_{ij}}{2} + \frac{\ln(\pi_j/\pi_i)}{\Delta_{ij}}\right), \qquad \Delta_{ij} = \frac{\lVert\boldsymbol\mu_i-\boldsymbol\mu_j\rVert}{\sigma}$$
#
# Nilai $\bar\omega$ yang saya pakai **bukan pilihan sendiri**, tapi mengikuti Melnykov & Maitra (2010): **0,001 = separasi tinggi** dan **0,05 = separasi rendah**.
#
# ### 1.2 Rancangan skenario (kerangka ADEMP)
#
# Studi simulasi ini saya susun dengan kerangka **ADEMP** (Morris, White & Crowther, 2019):
#
# | ADEMP | Isi |
# |---|---|
# | **A**ims | Membandingkan GA vs SA (basis K-Means / PAM) dalam menemukan k dan partisi pada berbagai karakter data |
# | **D**ata-generating mechanism | Campuran normal, skenario S1–S4 di bawah |
# | **E**stimand / target | k sebenarnya (= 4) dan label cluster sebenarnya |
# | **M**ethods | 4 konfigurasi (GA/SA × K-Means/PAM) + Silhouette sweep klasik sebagai pembanding |
# | **P**erformance | k recovery rate, ARI, NMI, Silhouette, DB, CH, waktu; uji Friedman–Nemenyi; MCSE |
#
# Skenarionya dibuat **"1 baseline + 3 gangguan"**: S1 adalah data mudah, lalu S2–S4 masing-masing hanya mengubah **satu** hal dari S1. Jadi kalau kinerja metode turun, penyebabnya jelas.
#
# | Skenario | $\bar\omega$ | Proporsi terkecil (PiLow) | Outlier | K, p, n |
# |---|---|---|---|---|
# | S1 Terpisah | **0,001** | 1 (semua sama) | 0 | 4, 5, 300 |
# | S2 Tumpang tindih | **0,05** | 1 | 0 | sama |
# | S3 Tak seimbang | 0,001 | **0,1** | 0 | sama |
# | S4 Outlier | 0,001 | 1 | **5% (15 titik)** | sama |
#
# PiLow = 0,1 dan outlier 5% adalah **pilihan rancangan**. Angka 5% mengikuti nilai bawaan proporsi *trimming* di paket robust clustering tclust (α = 0,05).
#
# ### 1.3 Langkah membangkitkan data
#
# 1. Undi proporsi $\pi$ (sama rata, atau acak dengan proporsi terkecil ≥ PiLow untuk S3).
# 2. Undi pusat $\boldsymbol\mu_k$ secara seragam di kubus $[0,1]^5$.
# 3. Cari $\sigma$ dengan metode akar (Brent) sampai $\bar\omega$ tepat sama dengan target.
# 4. Bangkitkan n = 300 titik: ukuran tiap cluster ~ Multinomial(300, π).
# 5. Khusus S4: tambah 15 outlier yang diundi seragam di kubus [0,1]^5 dan **hanya diterima kalau berada di luar kontur 99,9%** semua cluster, seperti fungsi `simdataset()` di paket MixSim. Outlier diberi label −1.

# ==============================================================================
# LANGKAH 1. Pembangkit data simulasi (Maitra & Melnykov, 2010; MixSim): overlap ω̄ terkontrol, proporsi, outlier.
# ==============================================================================
def overlap_map(pi, mu, sigma):
    """Matriks omega_{j|i}: peluang titik dari komponen i salah masuk ke komponen j.
    Rumus tertutup untuk kovarians sigma^2 I (Maitra & Melnykov, 2010)."""
    K = len(pi)
    om = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if i != j:
                delta = np.linalg.norm(mu[i] - mu[j]) / sigma
                om[i, j] = norm.cdf(-delta / 2 + np.log(pi[j] / pi[i]) / delta)
    return om


def average_overlap(om):
    K = om.shape[0]
    return float(np.mean([om[i, j] + om[j, i] for i, j in combinations(range(K), 2)]))


def generate_pi(K, pi_low, rng):
    """pi_low = 1 -> proporsi sama; pi_low < 1 -> proporsi acak, terkecil >= pi_low."""
    if pi_low >= 1 or pi_low * K >= 1:
        return np.full(K, 1.0 / K)
    return pi_low + (1 - K * pi_low) * rng.dirichlet(np.ones(K))


def mixsim(bar_omega, K, p, pi_low=1.0, rng=None, max_tries=100):
    """Cari pusat (seragam di [0,1]^p) dan sigma agar overlap rata-rata = bar_omega."""
    rng = np.random.default_rng() if rng is None else rng
    for _ in range(max_tries):
        pi = generate_pi(K, pi_low, rng)
        mu = rng.uniform(0, 1, size=(K, p))
        f = lambda s: average_overlap(overlap_map(pi, mu, s)) - bar_omega
        if f(1e-6) < 0 < f(10.0):
            sigma = brentq(f, 1e-6, 10.0, xtol=1e-12)
            return dict(pi=pi, mu=mu, sigma=sigma,
                        bar_omega=average_overlap(overlap_map(pi, mu, sigma)))
    raise RuntimeError("omega_bar target tidak tercapai")


def simdataset(mix, n, n_out=0, alpha=0.001, int_=(0.0, 1.0), rng=None):
    """Bangkitkan n titik dari campuran + n_out outlier (label -1).
    Seperti simdataset() di MixSim: outlier diambil seragam pada hiperkubus int_
    dan hanya diterima jika berada di luar kontur (1 - alpha) semua komponen."""
    rng = np.random.default_rng() if rng is None else rng
    mu, sigma = mix["mu"], mix["sigma"]
    K, p = mu.shape
    sizes = rng.multinomial(n, mix["pi"])
    X = np.vstack([rng.normal(mu[k], sigma, size=(sizes[k], p)) for k in range(K)])
    y = np.repeat(np.arange(K), sizes)
    if n_out > 0:
        lo, hi = np.full(p, int_[0]), np.full(p, int_[1])
        cutoff = chi2.ppf(1 - alpha, df=p)
        out = []
        while len(out) < n_out:
            x = rng.uniform(lo, hi)
            if np.all((((x - mu) / sigma) ** 2).sum(1) > cutoff):
                out.append(x)
        X = np.vstack([X, out])
        y = np.concatenate([y, np.full(n_out, -1)])
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


SCENARIOS = {
    "S1": dict(nama="Terpisah",       bar_omega=0.001, pi_low=1.0, out_frac=0.00),
    "S2": dict(nama="Tumpang tindih", bar_omega=0.05,  pi_low=1.0, out_frac=0.00),
    "S3": dict(nama="Tak seimbang",   bar_omega=0.001, pi_low=0.1, out_frac=0.00),
    "S4": dict(nama="Outlier",        bar_omega=0.001, pi_low=1.0, out_frac=0.05),
}
K_TRUE, P_DIM, N_OBS = 4, 5, 300


def generate_scenario(name, seed, K=K_TRUE, p=P_DIM, n=N_OBS):
    cfg = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    mix = mixsim(cfg["bar_omega"], K, p, cfg["pi_low"], rng)
    X, y = simdataset(mix, n, n_out=int(round(cfg["out_frac"] * n)), rng=rng)
    return X, y, mix

# **Cek hasil pembangkitan.** Sebelum dipakai, saya cek dulu satu contoh data dari tiap skenario: apakah $\bar\omega$ yang tercapai sudah sesuai target, dan seperti apa bentuk datanya. Karena datanya 5 dimensi, untuk plot saya proyeksikan ke 2 dimensi dengan PCA.

# ==============================================================================
# Cek hasil pembangkitan: satu contoh data per skenario S1–S4 (proyeksi PCA) dan ω̄ yang tercapai.
# ==============================================================================
contoh = {}
info = []
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, (s, cfg) in zip(axes, SCENARIOS.items()):
    X, y, mix = generate_scenario(s, seed=1)
    contoh[s] = (X, y, mix)
    Z = PCA(2).fit_transform(X)
    ax.scatter(Z[y >= 0, 0], Z[y >= 0, 1], c=y[y >= 0], cmap="tab10", s=14, alpha=.8)
    if (y < 0).any():
        ax.scatter(Z[y < 0, 0], Z[y < 0, 1], marker="x", c="black", s=40, label="outlier")
        ax.legend(loc="best")
    ax.set_title(f"{s} – {cfg['nama']}")
    ax.set_xticks([]); ax.set_yticks([])
    info.append(dict(skenario=s, target_omega=cfg["bar_omega"], omega_tercapai=round(mix["bar_omega"], 5),
                     sigma=round(mix["sigma"], 4), proporsi=np.round(mix["pi"], 3).tolist(),
                     n_baris=len(y), n_outlier=int((y < 0).sum())))
fig.suptitle("Contoh satu data per skenario (proyeksi PCA 2D, warna = cluster sebenarnya)", y=1.03)
pd.DataFrame(info)

# **Interpretasi.** Nilai $\bar\omega$ yang tercapai sama persis dengan target (0,001 dan 0,05), jadi fungsi pembangkitnya bekerja sesuai rancangan. Untuk mencapai overlap 0,05, simpangan baku di S2 harus hampir dua kali lipat S1 (σ ≈ 0,165 vs 0,091), sehingga di plot S2 cluster-clusternya saling menempel. Di S3, proporsi yang terundi adalah (0,19; 0,13; 0,55; 0,13): ada satu cluster besar berisi lebih dari separuh data dan dua cluster kecil sekitar 13%. Di S4, 15 outlier tersebar di sela-sela cluster dan tidak ada yang jatuh di dalam cluster, sesuai aturan kontur 99,9%.

# ### 1.4 Data benchmark: Clustering basic benchmark (SIPU)
#
# Selain data simulasi buatan sendiri, saya memakai **instance benchmark**, yaitu dataset uji standar yang sudah dipakai banyak penelitian clustering. Tujuannya supaya hasil project ini bisa dibandingkan dengan literatur, bukan hanya dengan data yang saya bangkitkan sendiri.
#
# Sumbernya adalah **Clustering basic benchmark** dari kelompok SIPU, University of Eastern Finland: https://cs.uef.fi/sipu/datasets/ (Fränti & Sieranoja, 2018). Benchmark ini dirancang untuk mengukur pengaruh **overlap, jumlah cluster, dimensi, dan ketidakseimbangan ukuran cluster**, sejalan dengan logika skenario S1–S4 saya. Semua instance punya label asli (ground truth), jadi ARI, NMI, dan k recovery tetap bisa dihitung.
#
# File yang dipakai adalah salinan resmi dari koleksi *clustering-benchmarks* (Gagolewski, 2022): https://github.com/gagolews/clustering-data-v1 (folder `sipu`). Isinya sama dengan situs SIPU tetapi formatnya sudah seragam (`.data.gz` + `.labels0.gz`).
#
# | Instance | n asli | k | Yang diuji | Padanan di simulasi |
# |---|---|---|---|---|
# | S1, S2, S3, S4 (Fränti & Virmajoki, 2006) | 5.000 | 15 | overlap yang makin tinggi dari S1 ke S4 | S1 vs S2 |
# | Unbalance (Rezaei & Fränti, 2016) | 6.500 | 8 | 3 cluster besar (2.000) dan 5 cluster kecil (100) | S3 |
# | S1 + 5% outlier (outlier disisipkan) | 5.000 | 15 | pengaruh outlier | S4 |
#
# **Benchmark dasar SIPU tidak punya instance khusus outlier**, jadi saya menyisipkan 5% outlier ke S1 dengan aturan yang sama seperti S4: titik acak seragam di kotak pembatas data, dan hanya diterima kalau berada di luar kontur 99,9% (jarak Mahalanobis) setiap cluster.
#
# **Subsampel bertingkat.** Silhouette butuh jarak antar semua pasangan titik, jadi biayanya tumbuh sebanding n². Supaya 30 replikasi × 4 konfigurasi × 3.000 evaluasi tetap masuk akal, setiap replikasi memakai **subsampel bertingkat** (proporsi tiap cluster dipertahankan):
# - S1–S4: 10% → n = 500 (sekitar 33 titik per cluster).
# - Unbalance: 15% → n = 1.000, supaya 5 cluster kecilnya tetap berisi sekitar 15 titik.
#
# Ukuran ini saya pilih setelah mengecek bahwa satu replikasi S1 dengan n = 500 dan n = 1.000 memberi hasil yang praktis sama (semua konfigurasi menemukan k = 15, ARI 0,983–0,987), sedangkan waktunya 8,5 vs 18,8 detik. Setiap replikasi memakai subsampel baru, jadi variasi antar-replikasi berasal dari pengambilan sampel dan dari keacakan algoritma.
#
# **Tanpa standarisasi.** Kedua koordinat di data SIPU satuannya sama dan rentangnya mirip (dicek di EDA), jadi data dipakai dalam skala aslinya.

# ==============================================================================
# Pembaca instance benchmark SIPU (S1–S4, Unbalance) + subsampel bertingkat + instance SIPU-S1 + outlier.
# ==============================================================================
BENCH_URL = "https://raw.githubusercontent.com/gagolews/clustering-data-v1/master/sipu/"
BENCHMARK = {
    "SIPU-S1":          dict(file="s1",        nama="S1 Fränti (overlap rendah)",  n_sub=500,  out_frac=0.00),
    "SIPU-S2":          dict(file="s2",        nama="S2 Fränti",                   n_sub=500,  out_frac=0.00),
    "SIPU-S3":          dict(file="s3",        nama="S3 Fränti",                   n_sub=500,  out_frac=0.00),
    "SIPU-S4":          dict(file="s4",        nama="S4 Fränti (overlap tinggi)",  n_sub=500,  out_frac=0.00),
    "SIPU-Unbalance":   dict(file="unbalance", nama="Unbalance (tak seimbang)",    n_sub=1000, out_frac=0.00),
    "SIPU-S1+outlier":  dict(file="s1",        nama="S1 Fränti + 5% outlier",      n_sub=500,  out_frac=0.05),
}


def _cari_file(folder, nama_dasar):
    """Cari file benchmark dengan nama dasar tertentu, dalam bentuk .gz maupun yang sudah diekstrak."""
    if not os.path.exists(folder):
        return None
    ok = {nama_dasar + e for e in (".gz", "", ".txt", ".csv")}
    for f in sorted(glob.glob(os.path.join(folder, "**", nama_dasar + "*"), recursive=True)):
        if os.path.isfile(f) and os.path.basename(f).lower() in ok:
            return f
    return None


def _baca_angka(f):
    import gzip
    return np.loadtxt(gzip.open(f) if f.endswith(".gz") else f, ndmin=2, delimiter=None)


def load_sipu(file, folders=(), cache_dir="data_benchmark"):
    """Baca instance benchmark SIPU (data + label). Urutan pencarian: folder yang diberikan
    (mis. dataset Kaggle), folder cache lokal, lalu unduh dari salinan resmi di GitHub
    (Gagolewski, 2022). File boleh masih .gz atau sudah diekstrak."""
    import urllib.request
    for folder in list(folders) + [cache_dir]:
        fx, fy = _cari_file(folder, f"{file}.data"), _cari_file(folder, f"{file}.labels0")
        if fx and fy:
            X = _baca_angka(fx)
            y = _baca_angka(fy).ravel().astype(int)
            return X, y - y.min(), fx
    os.makedirs(cache_dir, exist_ok=True)
    for nm in (f"{file}.data.gz", f"{file}.labels0.gz"):
        urllib.request.urlretrieve(BENCH_URL + nm, os.path.join(cache_dir, nm))
    return load_sipu(file, (), cache_dir)


def subsampel_bertingkat(X, y, n, rng):
    """Ambil kira-kira n titik dengan proporsi tiap cluster dipertahankan."""
    idx = []
    for c in np.unique(y):
        m = np.where(y == c)[0]
        k = max(1, int(round(n * len(m) / len(y))))
        idx.extend(rng.choice(m, min(k, len(m)), replace=False))
    return np.sort(np.array(idx))


def tambah_outlier_benchmark(X, y, frac, rng, alpha=0.001):
    """Sisipkan outlier seragam di kotak pembatas data; diterima hanya jika berada di luar
    kontur (1 - alpha) setiap cluster (jarak Mahalanobis dari rata-rata dan kovarians cluster)."""
    n_out = int(round(frac * len(X)))
    p = X.shape[1]
    cutoff = chi2.ppf(1 - alpha, df=p)
    par = [(X[y == c].mean(0), np.linalg.inv(np.cov(X[y == c].T))) for c in np.unique(y)]
    lo, hi = X.min(0), X.max(0)
    out = []
    while len(out) < n_out:
        x = rng.uniform(lo, hi)
        if all((x - m) @ S @ (x - m) > cutoff for m, S in par):
            out.append(x)
    return np.vstack([X, out]), np.concatenate([y, np.full(n_out, -1)])


def generate_benchmark(name, seed, data):
    """Satu replikasi benchmark: subsampel bertingkat baru (+ outlier bila ada)."""
    cfg = BENCHMARK[name]
    X, y = data[cfg["file"]]
    rng = np.random.default_rng(seed)
    idx = subsampel_bertingkat(X, y, cfg["n_sub"], rng)
    Xs, ys = X[idx], y[idx]
    if cfg["out_frac"] > 0:
        Xs, ys = tambah_outlier_benchmark(Xs, ys, cfg["out_frac"], rng)
    perm = rng.permutation(len(ys))
    return Xs[perm], ys[perm]

# ==============================================================================
# Mencari berkas benchmark di dataset Kaggle; bila tidak ada, diunduh dari repositori clustering-data-v1.
# ==============================================================================
BENCH_DIRS = [DATA_PATH, "/kaggle/input", "data_benchmark"]   # urutan folder yang dicari
BENCH_DATA, sumber_bench = {}, {}
for f in sorted({cfg["file"] for cfg in BENCHMARK.values()}):
    X_, y_, src_ = load_sipu(f, BENCH_DIRS)
    BENCH_DATA[f] = (X_, y_)
    sumber_bench[f] = src_
BENCH_K = {nm: int(len(np.unique(BENCH_DATA[cfg["file"]][1]))) for nm, cfg in BENCHMARK.items()}
pd.DataFrame([dict(instance=nm, keterangan=cfg["nama"], n_asli=len(BENCH_DATA[cfg["file"]][1]), k=BENCH_K[nm],
                   n_subsampel=cfg["n_sub"], outlier=f"{cfg['out_frac']:.0%}", file=os.path.basename(sumber_bench[cfg["file"]]))
              for nm, cfg in BENCHMARK.items()])

# ### 1.5 Data nyata: Wine
#
# Selain data simulasi, saya juga memakai **data nyata Wine** (Aeberhard & Forina, 1991; UCI Machine Learning Repository). Isinya 178 sampel anggur dari 3 kultivar di Italia, dengan 13 variabel hasil analisis kimia (alkohol, asam malat, flavonoid, prolin, dll.).
#
# Kenapa data ini cocok:
# - **Ada label asli (kultivar)**, jadi ARI, NMI, dan k recovery tetap bisa dihitung (k sebenarnya = 3).
# - **Skala variabelnya beda jauh**, misalnya prolin ratusan sampai ribuan, sedangkan hue sekitar 1. Ini pas untuk menunjukkan kenapa standarisasi z-score diperlukan pada data nyata.
# - **Ukurannya kecil (n = 178)**, jadi komputasinya ringan.
#
# Satu hal yang perlu diingat: label kultivar adalah label **eksternal**. Label ini tidak menjamin bahwa struktur cluster di datanya memang persis 3. Jadi ARI di data nyata dibaca sebagai "seberapa cocok dengan kelompok yang diketahui".
#
# **Langkah membaca data:**
# 1. Cari file CSV di folder Kaggle.
# 2. Cari kolom label (nama seperti `class`, `Wine`, `target`, `Customer_Segment`, dst.).
# 3. Kalau tidak ada kolom label (versi Kaggle untuk clustering biasanya tanpa label), label kultivar dicocokkan baris per baris dengan data UCI asli dari `sklearn`.
# 4. Ambil hanya kolom numerik sebagai variabel.

# ==============================================================================
# Pembaca data nyata Wine: mencari berkas, mengenali kolom label kultivar, memisahkan X dan y.
# ==============================================================================
LABEL_CANDIDATES = ["class", "kelas", "label", "target", "cultivar", "wine", "type",
                    "customer_segment", "kultivar", "jenis"]


def _baca_tabel_wine(f):
    """Baca satu file kandidat Wine. Bisa CSV ber-header atau file UCI asli (wine.data, tanpa header,
    kolom pertama = kelas). Hasil: (DataFrame, nama kolom label atau None) atau (None, None)."""
    for header in (0, None):
        try:
            cand = pd.read_csv(f, header=header)
        except Exception:
            continue
        if header == 0:
            def _angka(c):
                try:
                    float(str(c)); return True
                except ValueError:
                    return False
            if sum(_angka(c) for c in cand.columns) > cand.shape[1] // 2:
                continue                      # baris pertama ternyata data, bukan header
        if header is None:
            cand.columns = [f"x{j}" for j in range(cand.shape[1])]
        lab = next((c for c in cand.columns if str(c).strip().lower() in LABEL_CANDIDATES), None)
        num = cand.drop(columns=[lab] if lab else []).select_dtypes("number")
        num = num.loc[:, [c for c in num.columns if not str(c).lower().startswith("unnamed")]]
        if lab is None and num.shape[1] == 14:
            # kolom label tanpa nama baku: kolom pertama/terakhir yang isinya hanya 3 nilai bulat
            for c in (num.columns[0], num.columns[-1]):
                v = num[c].dropna()
                if v.nunique() == 3 and (v == v.round()).all():
                    lab = c
                    num = num.drop(columns=[c])
                    break
        if num.shape[1] == 13 and len(num) >= 100:
            return cand, lab
    return None, None


def load_wine_data(path):
    """Baca data Wine dari folder dataset Kaggle. Yang dicari: file CSV/.data/.txt (nama mengandung
    'wine' didahulukan) dengan 13 variabel numerik, termasuk file UCI asli wine.data tanpa header.
    Kalau kolom label tidak ada, label kultivar dicocokkan dengan versi UCI (sklearn) baris per baris.
    Kalau tidak ada file yang cocok, dipakai salinan Wine bawaan scikit-learn (isinya sama dengan UCI)."""
    from sklearn.datasets import load_wine
    uci = load_wine()
    files = []
    if os.path.exists(path):
        for ext in ("*.csv", "*.data", "*.txt"):
            files += glob.glob(os.path.join(path, "**", ext), recursive=True)
    files = [f for f in files if not f.endswith(".gz")]
    files = sorted(set(files), key=lambda f: ("wine" not in os.path.basename(f).lower(), f))
    df, sumber, label_col = None, None, None
    for f in files:
        cand, lab = _baca_tabel_wine(f)
        if cand is not None:
            df, sumber, label_col = cand, f, lab
            break
    if df is None:
        df = pd.DataFrame(uci.data, columns=uci.feature_names)
        df["class"] = uci.target + 1
        label_col = "class"
        sumber = "sklearn.datasets.load_wine (cadangan, file Wine tidak ditemukan di folder dataset)"
    feats = df.drop(columns=[label_col] if label_col else []).select_dtypes("number")
    feats = feats.loc[:, [c for c in feats.columns if not str(c).lower().startswith("unnamed")]]
    if list(feats.columns) == [f"x{j}" for j in range(1, 14)] or list(feats.columns) == [f"x{j}" for j in range(13)]:
        feats.columns = uci.feature_names          # file UCI tanpa header: pakai nama variabel resmi
    if label_col is not None:
        y = pd.factorize(df[label_col], sort=True)[0]
        label_info = f"kolom '{label_col}'"
    elif feats.shape == (178, 13):
        dist = cdist(feats.values, uci.data)
        if dist.min(1).max() < 1e-3:
            y = uci.target[dist.argmin(1)]
            label_info = "dicocokkan dengan data UCI (sklearn)"
        else:
            y, label_info = None, "tidak ada"
    else:
        y, label_info = None, "tidak ada"
    return feats, y, sumber, label_info

# ==============================================================================
# Memuat data Wine dan menampilkan ringkasannya.
# ==============================================================================
wine_X, wine_y, wine_sumber, wine_label_info = load_wine_data(WINE_PATH)
print("Sumber data :", wine_sumber)
print("Label       :", wine_label_info)
print("Ukuran      :", wine_X.shape)
print("Nilai hilang:", int(wine_X.isna().sum().sum()))
if wine_y is not None:
    print("Jumlah per kultivar:", np.bincount(wine_y).tolist())
wine_X.head()

# ### 1.6 Eksplorasi Data (EDA)
#
# Sebelum masuk ke analisis, saya periksa dulu karakter **semua** data yang dipakai. Dalam clustering, EDA terutama menjawab enam pertanyaan:
#
# 1. **Kualitas data**: ada nilai hilang? Semua variabel numerik?
# 2. **Skala**: apakah simpangan baku antar-variabel jauh berbeda (rasio skala besar), sehingga perlu standarisasi?
# 3. **Outlier**: berapa baris yang punya nilai ekstrem (|z| > 3 di salah satu variabel)?
# 4. **Kecenderungan cluster**: apakah datanya memang mengelompok, atau sebenarnya acak? Ini diukur dengan **statistik Hopkins** (Hopkins & Skellam, 1954; Lawson & Jurs, 1990):
#    $$H = \frac{\sum u_i}{\sum u_i + \sum w_i}$$
#    dengan $u_i$ jarak titik acak seragam ke titik data terdekat, dan $w_i$ jarak titik data sampel ke tetangga terdekatnya. $H \approx 0{,}5$ berarti data acak, $H$ mendekati 1 berarti ada struktur cluster.
# 5. **Struktur kelompok**: berapa kelompok di label asli, dan seberapa tidak seimbang ukurannya?
# 6. **Silhouette partisi asli**: Silhouette kalau datanya dibagi persis menurut label asli. Angka ini menjadi **acuan**: kalau algoritma menemukan Silhouette lebih tinggi dengan k yang berbeda, itu tanda Silhouette "lebih suka" partisi lain.
#
# Untuk data simulasi saya pakai satu contoh per skenario (seed 1), untuk benchmark dipakai data lengkapnya, dan untuk Wine data mentahnya (sebelum z-score).

# ==============================================================================
# EDA: statistik Hopkins (kecenderungan mengelompok) dan ringkasan per data (skala, |z| > 3, Silhouette label asli).
# ==============================================================================
def hopkins(X, m=None, seed=0):
    """Statistik Hopkins: sekitar 0,5 = acak (tidak ada struktur cluster), mendekati 1 = ada cluster.
    H = sum(u) / (sum(u) + sum(w)); u = jarak titik acak seragam ke data terdekat,
    w = jarak titik data sampel ke tetangga terdekatnya."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    m = m or max(10, int(0.1 * n))
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    u = nn.kneighbors(rng.uniform(X.min(0), X.max(0), size=(m, p)), 1)[0][:, 0]
    w = nn.kneighbors(X[rng.choice(n, m, replace=False)], 2)[0][:, 1]
    return float(u.sum() / (u.sum() + w.sum()))


def ringkasan_eda(nama, X, y=None):
    """Satu baris ringkasan EDA untuk satu data."""
    X = np.asarray(X, dtype=float)
    sd = X.std(0)
    z = (X - X.mean(0)) / np.where(sd > 0, sd, 1)
    out = dict(data=nama, n=X.shape[0], p=X.shape[1], nilai_hilang=int(np.isnan(X).sum()),
               rasio_skala=round(float(sd.max() / max(sd.min(), 1e-12)), 1),
               baris_outlier_z3=int((np.abs(z) > 3).any(1).sum()),
               hopkins=round(hopkins(X), 3))
    if y is not None:
        y = np.asarray(y)
        keep = y >= 0
        ukuran = np.bincount(y[keep])
        out.update(k_label=int(len(ukuran)), ukuran_min=int(ukuran.min()), ukuran_max=int(ukuran.max()),
                   rasio_tak_seimbang=round(float(ukuran.max() / ukuran.min()), 1),
                   outlier_label=int((~keep).sum()),
                   silhouette_label_asli=round(float(silhouette_score(X[keep], y[keep])), 3))
    return out

# ==============================================================================
# Menyusun tabel EDA untuk data simulasi, benchmark, dan Wine.
# ==============================================================================
eda = [ringkasan_eda(f"Simulasi {s}", *contoh[s][:2]) for s in SCENARIOS]
eda += [ringkasan_eda(f"SIPU {f}", *BENCH_DATA[f]) for f in BENCH_DATA]
Xo, yo = generate_benchmark("SIPU-S1+outlier", 1, BENCH_DATA)
eda.append(ringkasan_eda("SIPU s1 + outlier (1 subsampel)", Xo, yo))
eda.append(ringkasan_eda("Wine (mentah)", wine_X.values, wine_y))
tabel_eda = pd.DataFrame(eda)
tabel_eda.to_csv(f"{OUT_DIR}/tabel_eda.csv", index=False)
tabel_eda

# **Interpretasi EDA:**
#
# - **Kualitas data:** tidak ada nilai hilang di semua data, dan semua variabel numerik. Jadi tidak perlu imputasi.
# - **Skala:** rasio simpangan baku terbesar dan terkecil di data simulasi (1,6–2,6) dan SIPU (1,0–4,5) kecil, karena semua variabelnya bersatuan sama. Data ini dipakai tanpa standarisasi. **Wine mentah rasionya 2.530**, sehingga z-score wajib (diterapkan di bagian 1.7).
# - **Outlier univariat (|z| > 3):** di S4 simulasi hanya 9 dari 15 outlier asli yang tertangkap aturan ini, dan di S1 + outlier SIPU tidak ada satu pun (0 dari 25). Ini menunjukkan outlier di data clustering sering **tidak ekstrem per variabel**, melainkan berada di "ruang kosong" di antara cluster. Sebaliknya, di Unbalance ada 372 baris yang ditandai padahal bukan outlier. Penyebabnya sebaran yang sangat tidak seimbang (tiga kelompok padat di satu sisi), sehingga aturan z-score tidak cocok untuk data bermodus banyak. Pelajaran: deteksi outlier untuk clustering perlu dilihat secara multivariat, bukan per variabel.
# - **Kecenderungan cluster (Hopkins):** semua data bernilai di atas 0,7 (0,707–0,989), jadi semua data memang punya struktur kelompok dan layak di-cluster. Nilai tertinggi ada di Unbalance (0,989) dan terendah di simulasi S2 (0,707), sesuai dengan tingkat overlap-nya.
# - **Silhouette partisi asli:** di SIPU nilainya turun dari 0,708 (S1) ke 0,324 (S4). Ini mengonfirmasi bahwa overlap makin tinggi dari S1 ke S4, seperti rancangan benchmark-nya. Simulasi S2 (0,283) setara dengan SIPU S4, jadi skenario "tumpang tindih" buatan saya memang termasuk sulit. Wine mentah hanya 0,200, artinya kultivar-kultivarnya tidak terpisah jelas dalam ruang 13 variabel aslinya.
# - **Ketidakseimbangan:** rasio cluster terbesar/terkecil di Unbalance 20, jauh lebih ekstrem daripada S3 simulasi (4,9). Jadi Unbalance menguji ketidakseimbangan yang lebih berat.

# **Visualisasi instance benchmark.** Data SIPU berdimensi 2, jadi bisa diplot langsung tanpa PCA. Warna menunjukkan cluster asli; tanda silang hitam adalah outlier sisipan.

# ==============================================================================
# Visualisasi subsampel instance benchmark SIPU.
# ==============================================================================
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
panel = [("s1", None), ("s2", None), ("s3", None), ("s4", None), ("unbalance", None), ("s1", "outlier")]
for ax, (f, mode) in zip(axes.ravel(), panel):
    if mode == "outlier":
        Xp, yp = Xo, yo; judul = "S1 + 5% outlier (satu subsampel, n = 500 + 25)"
    else:
        Xp, yp = BENCH_DATA[f]; judul = f"SIPU {f} (n = {len(yp)}, k = {len(np.unique(yp))})"
    ax.scatter(Xp[yp >= 0, 0], Xp[yp >= 0, 1], c=yp[yp >= 0], cmap="tab20", s=4 if mode is None else 10, alpha=.7)
    if (yp < 0).any():
        ax.scatter(Xp[yp < 0, 0], Xp[yp < 0, 1], marker="x", c="black", s=40)
    ax.set_title(judul); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()

# **Cek subsampel bertingkat.** Apakah subsampel masih mewakili proporsi cluster data aslinya? Tabel di bawah membandingkan proporsi cluster terkecil dan terbesar di data asli dan di satu subsampel.

# ==============================================================================
# Cek subsampel bertingkat: proporsi cluster dan Silhouette label asli dibanding data lengkap.
# ==============================================================================
cek_sub = []
for nm, cfg in BENCHMARK.items():
    if cfg["out_frac"] > 0:
        continue
    Xf, yf = BENCH_DATA[cfg["file"]]
    Xs_, ys_ = generate_benchmark(nm, 1, BENCH_DATA)
    pa, ps = np.bincount(yf) / len(yf), np.bincount(ys_) / len(ys_)
    cek_sub.append(dict(instance=nm, n_subsampel=len(ys_), prop_min_asli=round(pa.min(), 3), prop_min_sub=round(ps.min(), 3),
                        prop_max_asli=round(pa.max(), 3), prop_max_sub=round(ps.max(), 3),
                        cluster_terkecil_sub=int(np.bincount(ys_).min()),
                        silhouette_asli=round(silhouette_score(Xf, yf), 3), silhouette_sub=round(silhouette_score(Xs_, ys_), 3)))
pd.DataFrame(cek_sub)

# **Interpretasi.** Subsampel bertingkat mempertahankan proporsi cluster **persis sama** dengan data aslinya (misalnya Unbalance: cluster terkecil 1,5% dan terbesar 30,8% di keduanya). Silhouette partisi aslinya juga hampir tidak berubah (selisih ≤ 0,015). Cluster terkecil di subsampel berisi 30 titik (S1–S4) dan 15 titik (Unbalance). Jadi subsampel ini mewakili struktur instance benchmark dengan baik, dan hasil analisis pada subsampel bisa dibaca sebagai hasil pada instance tersebut.

# **EDA khusus data nyata Wine.** Karena Wine data nyata dengan 13 variabel, saya lihat lebih detail: sebaran tiap variabel setelah z-score (untuk melihat outlier), korelasi antar-variabel, dan perbedaan beberapa variabel penting antar-kultivar.

# Lalu saya cek skala tiap variabel. Kalau simpangan bakunya beda jauh, variabel berskala besar akan **mendominasi jarak Euclidean**, dan clustering pada dasarnya hanya akan melihat variabel itu.

# ==============================================================================
# EDA Wine: ringkasan rata-rata, simpangan baku, minimum, dan maksimum tiap variabel.
# ==============================================================================
ringkas = wine_X.describe().T[["mean", "std", "min", "max"]].sort_values("std", ascending=False)
ringkas.round(2)

# ==============================================================================
# EDA Wine: boxplot setelah z-score (batas |z| = 3) dan matriks korelasi Pearson.
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(18, 5.5), gridspec_kw=dict(width_ratios=[1.4, 1]))
wz_df = (wine_X - wine_X.mean()) / wine_X.std(ddof=0)   # z-score di sini hanya untuk melihat nilai ekstrem
sns.boxplot(data=wz_df, ax=axes[0], color="#6fa8dc", fliersize=3)
axes[0].axhline(3, ls="--", c="gray"); axes[0].axhline(-3, ls="--", c="gray")
axes[0].set(title="Sebaran 13 variabel Wine setelah z-score (garis putus: |z| = 3)", ylabel="z-score")
axes[0].tick_params(axis="x", rotation=60)
sns.heatmap(wine_X.corr(), cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=axes[1], cbar_kws=dict(shrink=.8))
axes[1].set_title("Korelasi Pearson antar-variabel")
plt.tight_layout()

kor = wine_X.corr().where(np.triu(np.ones((13, 13), dtype=bool), 1)).stack().sort_values(key=abs, ascending=False)
print("Tiga pasangan dengan korelasi terkuat:")
for (a, b), r in kor.head(3).items():
    print(f"  {a} – {b}: r = {r:.2f}")
print("Jumlah nilai |z| > 3 per variabel:", {c: int(v) for c, v in (np.abs(wz_df) > 3).sum().items() if v > 0})

# ==============================================================================
# EDA Wine: variabel yang paling membedakan kultivar.
# ==============================================================================
if wine_y is not None:
    kelas = np.unique(wine_y)
    rasio_f = {c: float(np.var([wine_X[c][wine_y == k].mean() for k in kelas]) /
                        np.mean([wine_X[c][wine_y == k].var() for k in kelas])) for c in wine_X.columns}
    urut_f = sorted(rasio_f, key=rasio_f.get, reverse=True)
    print("Rasio ragam antar-kultivar / dalam-kultivar (makin besar = makin membedakan), 5 teratas:")
    print({c: round(rasio_f[c], 2) for c in urut_f[:5]})
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, c in zip(axes, urut_f[:4]):
        for k in kelas:
            sns.kdeplot(wine_X[c][wine_y == k], ax=ax, fill=True, alpha=.35, label=f"kultivar {k + 1}")
        ax.set(title=f"{c} (rasio {rasio_f[c]:.2f})", ylabel="")
    axes[0].legend(fontsize=8)
    plt.tight_layout()

# **Interpretasi EDA Wine:**
#
# - **Outlier:** setelah z-score, hanya sedikit nilai yang melewati |z| > 3 (paling banyak 3 per variabel; magnesium punya nilai paling ekstrem, z ≈ 4,4). Jadi Wine bukan data yang didominasi outlier. Perbedaan K-Means dan PAM di data ini kemungkinan kecil kalau dilihat dari sisi outlier.
# - **Korelasi:** beberapa variabel berkorelasi kuat, yaitu fenol total dengan flavonoid (r = 0,86), flavonoid dengan OD280/OD315 (r = 0,79), dan fenol total dengan OD280/OD315 (r = 0,70). Artinya ada informasi yang berulang. Kelompok variabel ini ikut "berbobot ganda" dalam jarak Euclidean, dan ini salah satu alasan struktur cluster Wine tidak sesederhana tiga bola terpisah.
# - **Variabel pembeda:** flavonoid adalah pembeda kultivar terkuat (rasio ragam antar/dalam kultivar 3,3), diikuti OD280/OD315 (2,62) dan prolin (2,31). Grafik kepadatan menunjukkan kultivar 3 terpisah jelas di flavonoid dan OD280/OD315, kultivar 1 terpisah di prolin, sedangkan kultivar 2 berada di tengah dan tumpang tindih dengan keduanya. Jadi tidak ada satu variabel yang memisahkan ketiganya sekaligus, dan ini sejalan dengan Silhouette partisi asli yang rendah.

# ### 1.7 Pra-pemrosesan
#
# Keputusan pra-pemrosesan saya ambil dari hasil EDA di atas:
#
# | Data | Nilai hilang | Rasio skala (EDA) | Keputusan |
# |---|---|---|---|
# | Simulasi S1–S4 | 0 | 1,6–2,6 | Tanpa standarisasi: semua variabel dibangkitkan dengan skala yang sama |
# | Benchmark SIPU | 0 | 1,0–4,5 | Tanpa standarisasi: kedua koordinat bersatuan sama |
# | Wine | 0 | **2.530** | **Standarisasi z-score** |
#
# **Standarisasi z-score.** Setiap variabel diubah menjadi $z = (x - \bar x)/s$, sehingga semua variabel punya rata-rata 0 dan simpangan baku 1, dan bobotnya dalam perhitungan jarak menjadi setara. Tanpa langkah ini, prolin (simpangan baku sekitar 315) akan mendominasi jarak Euclidean.
#
# Dua keputusan lain:
# - **Tidak ada imputasi**, karena tidak ada nilai hilang di data mana pun.
# - **Outlier tidak dibuang.** Di S4 dan SIPU-S1 + outlier, outlier justru bagian yang diuji (untuk membandingkan K-Means dan PAM). Di Wine jumlahnya sedikit (paling banyak 3 nilai |z| > 3 per variabel).
#
# Wine tanpa z-score tetap ikut dijalankan di bagian eksperimen, sebagai pembanding untuk melihat pengaruh standarisasi.

# ==============================================================================
# Pra-pemrosesan: standarisasi z-score untuk Wine (skala variabel sangat berbeda).
# ==============================================================================
wine_Z = StandardScaler().fit_transform(wine_X.values)
Kmax_wine = int(np.sqrt(len(wine_X)))
print("Wine setelah z-score -> rata-rata maks |mean| =", f"{np.abs(wine_Z.mean(0)).max():.1e}",
      "| simpangan baku:", f"{wine_Z.std(0).min():.3f}–{wine_Z.std(0).max():.3f}")
print("Kmax Wine = floor(sqrt(178)) =", Kmax_wine)

# ---
# ## Langkah 2 — Inisialisasi
#
# ### 2.1 Materi: representasi solusi
#
# Supaya k bisa dicari bersama pusat cluster, satu **solusi** saya tulis sebagai pasangan:
#
# $$\text{solusi} = (k,\; \text{pusat}_1, \dots, \text{pusat}_k), \qquad 2 \le k \le K_{\max}$$
#
# Jumlah pusat boleh berubah-ubah selama pencarian. Itulah cara GA dan SA "mencari k". Batas atasnya $K_{\max} = \lfloor\sqrt n\rfloor$ (n = 300 → Kmax = 17; Wine n = 178 → Kmax = 13), aturan praktis yang umum dipakai sebagai batas atas jumlah cluster.
#
# - Pada basis **K-Means**, pusat disimpan sebagai koordinat bebas.
# - Pada basis **PAM**, pusat disimpan sebagai **indeks titik data** (medoid), karena pusat di PAM harus titik data asli.
#
# Kelas `Problem` menyimpan data dan hal-hal yang dipakai berulang: matriks jarak antar titik (dihitung sekali saja karena Silhouette dan PAM butuh ini terus), Kmax, dan daftar 10 tetangga terdekat tiap titik (untuk langkah "geser medoid" di SA).

# ==============================================================================
# LANGKAH 2. Representasi masalah dan solusi: Problem (X, D, Kmax) dan Solution (k, pusat/medoid, label, fitness).
# ==============================================================================
class Problem:
    """Menyimpan data dan hal-hal yang dipakai berulang (matriks jarak, Kmax, dll.)."""
    def __init__(self, X, Kmax=None, n_neighbors=10):
        self.X = np.asarray(X, dtype=float)
        self.n, self.p = self.X.shape
        self.D = squareform(pdist(self.X))
        self.Kmax = int(Kmax) if Kmax else max(2, int(np.floor(np.sqrt(self.n))))
        self.scale = self.X.std(0) + 1e-12
        self.knn = np.argsort(self.D, axis=1)[:, 1:n_neighbors + 1]
        self._ward = None

    def ward_labels(self, k):
        if self._ward is None:
            self._ward = linkage(self.X, method="ward")
        return fcluster(self._ward, t=k, criterion="maxclust") - 1


class Solution:
    """Satu solusi = (k, pusat cluster). Basis K-Means menyimpan koordinat C,
    basis PAM menyimpan indeks medoid idx (C = X[idx])."""
    __slots__ = ("C", "idx", "labels", "fit")

    def __init__(self, C, idx=None, labels=None, fit=None):
        self.C, self.idx, self.labels, self.fit = C, idx, labels, fit

    @property
    def k(self):
        return len(self.C)

    def copy(self):
        return Solution(self.C.copy(), None if self.idx is None else self.idx.copy(),
                        self.labels, self.fit)

# ### 2.2 Materi: cara membuat solusi awal
#
# Supaya perbandingannya adil, **GA dan SA mulai dari titik awal yang sama** pada replikasi yang sama:
#
# 1. **k awal diundi acak dari 2 sampai Kmax.** Jadi pengguna tidak menetapkan k, dan metode harus menemukannya sendiri.
# 2. **Pusat awal** dipilih sesuai basis:
#    - **K-Means → k-means++** (Arthur & Vassilvitskii, 2007): pusat pertama diambil acak, lalu pusat berikutnya diambil dengan peluang sebanding **kuadrat jarak** ke pusat terdekat yang sudah terpilih. Hasilnya, pusat awal cenderung menyebar dan tidak menumpuk.
#    - **PAM → medoid acak**: k titik data diambil acak tanpa pengembalian.
#    - Ada juga opsi **Hierarki Ward**: data dipotong menjadi k kelompok dengan clustering hierarki Ward, lalu pusatnya dihitung dari kelompok itu. Opsi ini juga tersedia di mesin aplikasi web (`docs/assets/engine.js`).
#
# Untuk GA, solusi awal bersama ini menjadi anggota pertama populasi. 49 anggota lain dibuat dengan cara yang sama tetapi k-nya diundi masing-masing.

# ==============================================================================
# Solusi awal (initial solution): k-means++ (basis K-Means), medoid acak (basis PAM), atau hierarki Ward.
# ==============================================================================
def kmeanspp_idx(X, k, rng):
    n = len(X)
    idx = [int(rng.integers(n))]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(1, k):
        tot = d2.sum()
        j = int(rng.choice(n, p=d2 / tot)) if tot > 0 else int(rng.integers(n))
        idx.append(j)
        d2 = np.minimum(d2, ((X - X[j]) ** 2).sum(1))
    return np.array(idx)


def medoids_from_labels(D, lab):
    out = []
    for c in np.unique(lab):
        mem = np.where(lab == c)[0]
        out.append(mem[D[np.ix_(mem, mem)].sum(1).argmin()])
    return np.array(out)


def make_initial(prob, k, method, basis, rng):
    """Solusi awal dengan k cluster. method: 'acak', 'kmeans++', atau 'ward'."""
    X = prob.X
    if method == "ward":
        lab = prob.ward_labels(k)
        if basis == "kmeans":
            return Solution(np.array([X[lab == c].mean(0) for c in np.unique(lab)]))
        idx = medoids_from_labels(prob.D, lab)
    elif method == "kmeans++":
        idx = kmeanspp_idx(X, k, rng)
    else:
        idx = rng.choice(prob.n, k, replace=False)
    return Solution(X[idx].copy(), idx.copy() if basis == "pam" else None)


def default_init_method(basis):
    """Sesuai rancangan: K-Means pakai k-means++, PAM pakai medoid acak."""
    return "kmeans++" if basis == "kmeans" else "acak"

# ---
# ## Langkah 3 — Optimasi k dan pusat cluster
#
# ### 3.1 Materi: fungsi objektif rata-rata Silhouette
#
# Untuk setiap titik $i$:
#
# - $a(i)$ = rata-rata jarak $i$ ke anggota lain di cluster-nya sendiri (seberapa rapat),
# - $b(i)$ = rata-rata jarak $i$ ke anggota cluster **lain yang terdekat** (seberapa terpisah),
#
# $$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1], \qquad \bar s = \frac1n\sum_i s(i)$$
#
# Nilai $\bar s$ dekat 1 berarti cluster rapat dan terpisah jelas. Saya pakai Silhouette (Rousseeuw, 1987) karena **bisa dibandingkan antar-k yang berbeda**. Ini berbeda dari jumlah kuadrat dalam cluster (SSE), yang selalu turun kalau k ditambah sehingga akan selalu memilih k sebesar mungkin.
#
# Fungsi `silhouette_fast` di bawah ini menghitung Silhouette dari matriks jarak dengan perkalian matriks, supaya cepat karena akan dipanggil ribuan kali. Setelah itu saya cek apakah hasilnya sama dengan `sklearn`.

# ==============================================================================
# FUNGSI OBJEKTIF: rata-rata Silhouette dihitung cepat dari matriks jarak D (operasi matriks).
# ==============================================================================
def silhouette_fast(D, labels):
    """Rata-rata Silhouette dari matriks jarak D (n x n).
    a(i) = rata-rata jarak ke anggota cluster sendiri,
    b(i) = rata-rata jarak terkecil ke cluster lain,
    s(i) = (b - a) / max(a, b); titik di cluster berisi 1 titik diberi s = 0."""
    uniq, lab = np.unique(labels, return_inverse=True)
    k, n = len(uniq), len(lab)
    if k < 2 or k >= n:
        return -1.0
    onehot = np.zeros((n, k))
    onehot[np.arange(n), lab] = 1.0
    S = D @ onehot                      # jumlah jarak titik i ke tiap cluster
    cnt = onehot.sum(0)
    own_cnt = cnt[lab]
    a = S[np.arange(n), lab] / np.maximum(own_cnt - 1, 1)
    M = S / cnt
    M[np.arange(n), lab] = np.inf
    b = M.min(1)
    s = np.where(own_cnt > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float(s.mean())

# ==============================================================================
# Cek: silhouette_fast harus sama dengan sklearn.metrics.silhouette_score.
# ==============================================================================
X_cek, _, _ = contoh["S2"]
D_cek = squareform(pdist(X_cek))
for k in [2, 4, 8]:
    lab = KMeans(k, n_init=3, random_state=0).fit_predict(X_cek)
    print(f"k={k}: silhouette_fast = {silhouette_fast(D_cek, lab):.6f} | sklearn = {silhouette_score(X_cek, lab):.6f}")
import timeit
lab = KMeans(4, n_init=3, random_state=0).fit_predict(X_cek)
t = timeit.timeit(lambda: silhouette_fast(D_cek, lab), number=200) / 200
print(f"Waktu satu evaluasi ≈ {t*1000:.2f} ms")

# ### 3.2 Materi: basis pusat cluster (K-Means vs PAM)
#
# Setiap kali sebuah solusi dievaluasi, solusi itu "dirapikan" dulu sesuai basisnya:
#
# | | Basis K-Means | Basis PAM |
# |---|---|---|
# | Pusat | rata-rata anggota (koordinat bebas) | **medoid** = titik data asli yang total jaraknya ke anggota lain paling kecil |
# | Langkah rapikan | titik → pusat terdekat, lalu pusat = rata-rata anggota (1 langkah Lloyd) | titik → medoid terdekat, lalu medoid diganti titik anggota yang paling representatif |
# | Sifat | cepat, tapi rata-rata mudah tertarik outlier | lebih tahan outlier karena pusatnya harus titik data |
#
# Cluster yang jadi kosong otomatis dibuang, jadi k bisa turun sendiri. Hasil rapikan ini disimpan kembali ke solusi.
#
# Kelas `Evaluator` adalah "penghitung" yang dipakai GA dan SA. Setiap dipanggil, ia merapikan solusi, menghitung Silhouette, menambah **jumlah evaluasi**, dan mencatat solusi terbaik sejauh ini. Dari catatan ini nanti dibuat **kurva konvergensi** dan **lintasan k**. Pencarian berhenti kalau jumlah evaluasi sudah mencapai 3.000.

# ==============================================================================
# LANGKAH 3. Basis pusat (decode K-Means / PAM) dan Evaluator (menghitung evaluasi fungsi objektif + riwayat).
# ==============================================================================
def decode_kmeans(X, C):
    """Basis K-Means: tempatkan titik ke pusat terdekat, lalu pusat = rata-rata anggota
    (satu langkah Lloyd). Cluster yang kosong dibuang."""
    lab = cdist(X, C, "sqeuclidean").argmin(1)      # tempatkan ke pusat terdekat
    used = np.unique(lab)
    C = np.array([X[lab == c].mean(0) for c in used])
    lab = cdist(X, C, "sqeuclidean").argmin(1)
    used = np.unique(lab)
    return C[used], np.searchsorted(used, lab)


def decode_pam(D, idx):
    """Basis PAM: tempatkan titik ke medoid terdekat, lalu medoid tiap cluster diganti
    titik anggota yang total jaraknya ke anggota lain paling kecil."""
    idx = np.unique(idx)                             # medoid ganda dibuang
    lab = D[:, idx].argmin(1)
    new = []
    for c in range(len(idx)):
        mem = np.where(lab == c)[0]
        if len(mem):
            new.append(mem[D[np.ix_(mem, mem)].sum(1).argmin()])
    idx = np.array(new)
    lab = D[:, idx].argmin(1)
    used = np.unique(lab)
    return idx[used], np.searchsorted(used, lab)


class Evaluator:
    """Menghitung fungsi objektif (rata-rata Silhouette) dan mencatat jumlah evaluasi,
    solusi terbaik, kurva konvergensi, dan lintasan k."""
    def __init__(self, prob, basis, budget=3000):
        self.prob, self.basis, self.budget = prob, basis, budget
        self.n_eval, self.best, self.best_fit = 0, None, -np.inf
        self.hist_best, self.hist_k_best, self.hist_k_cur = [], [], []

    def __call__(self, sol):
        if self.basis == "kmeans":
            sol.C, sol.labels = decode_kmeans(self.prob.X, sol.C)
        else:
            sol.idx, sol.labels = decode_pam(self.prob.D, sol.idx)
            sol.C = self.prob.X[sol.idx]
        sol.fit = silhouette_fast(self.prob.D, sol.labels) if sol.k >= 2 else -1.0
        self.n_eval += 1
        if sol.fit > self.best_fit:
            self.best_fit, self.best = sol.fit, sol.copy()
        self.hist_best.append(self.best_fit)
        self.hist_k_best.append(self.best.k)
        self.hist_k_cur.append(sol.k)
        return sol.fit

    @property
    def exhausted(self):
        return self.n_eval >= self.budget

# ### 3.3 Materi: Genetic Algorithm (GA)
#
# GA meniru seleksi alam: ada **populasi** banyak solusi, yang bagus lebih sering "berkembang biak", dan anaknya mewarisi sifat induk dengan sedikit variasi.
#
# | Komponen | Pengaturan |
# |---|---|
# | Populasi | 50 solusi |
# | Generasi | 60 (termasuk populasi awal) → 50 × 60 = 3.000 evaluasi |
# | Seleksi | **turnamen**: ambil acak 3 solusi, yang Silhouette-nya tertinggi menjadi induk |
# | Crossover (pc = 0,8) | dua induk **saling menukar pusat cluster** |
# | Mutasi (pm = 0,1) | **mengubah k**: tambah satu pusat atau hapus satu pusat |
# | Elitisme | solusi terbaik selalu dibawa ke generasi berikutnya |
#
# **Langkah per generasi:**
# 1. Pilih dua induk dengan seleksi turnamen. Solusi bagus lebih sering terpilih, tapi solusi biasa tetap punya peluang, jadi keragaman populasi terjaga.
# 2. Dengan peluang 0,8 lakukan crossover. Ukuran anak diundi di antara k kedua induk, lalu pusat-pusatnya diambil sebagian dari induk 1 dan sebagian dari induk 2. Kalau tidak terjadi crossover, anak = salinan induk 1.
# 3. Dengan peluang 0,1 lakukan mutasi k. Pusat baru diambil dari titik data, dengan peluang sebanding kuadrat jarak ke pusat terdekat (seperti k-means++), supaya pusat baru muncul di daerah yang belum terwakili.
# 4. Ulangi sampai ada 50 anak, evaluasi semuanya, lalu ganti anak terburuk dengan solusi terbaik generasi sebelumnya (elitisme).

# ==============================================================================
# Operator GA pada kromosom panjang variabel: crossover (campur pusat dua induk) dan mutasi k (tambah/hapus pusat).
# ==============================================================================
def _genes(sol, basis):
    return list(sol.C) if basis == "kmeans" else list(sol.idx)


def _from_genes(genes, prob, basis):
    if basis == "kmeans":
        return Solution(np.array(genes))
    idx = np.unique(np.array(genes, dtype=int))
    return Solution(prob.X[idx].copy(), idx)


def _new_gene(sol, prob, basis, rng):
    """Calon pusat baru: titik data, dengan peluang sebanding jarak kuadrat ke pusat terdekat."""
    d2 = cdist(prob.X, sol.C, "sqeuclidean").min(1)
    j = int(rng.choice(prob.n, p=d2 / d2.sum())) if d2.sum() > 0 else int(rng.integers(prob.n))
    return prob.X[j].copy() if basis == "kmeans" else j


def crossover(a, b, prob, basis, rng):
    """Anak mengambil campuran pusat dari kedua induk.
    Ukuran anak diundi di antara k induk supaya k tidak condong naik/turun."""
    ga, gb = _genes(a, basis), _genes(b, basis)
    k_child = int(rng.integers(min(len(ga), len(gb)), max(len(ga), len(gb)) + 1))
    k_child = int(np.clip(k_child, 2, prob.Kmax))
    na = int(rng.integers(1, min(len(ga), k_child - 1) + 1))
    nb = min(k_child - na, len(gb))
    pick = [ga[i] for i in rng.choice(len(ga), na, replace=False)]
    pick += [gb[i] for i in rng.choice(len(gb), nb, replace=False)]
    child = _from_genes(pick, prob, basis)
    while child.k < 2:
        child = _from_genes(_genes(child, basis) + [_new_gene(child, prob, basis, rng)], prob, basis)
    return child


def mutate_k(sol, prob, basis, rng):
    """Mutasi GA: ubah jumlah cluster, tambah satu pusat atau hapus satu pusat."""
    g = _genes(sol, basis)
    add = (rng.random() < 0.5 and len(g) < prob.Kmax) or len(g) <= 2
    if add:
        g.append(_new_gene(sol, prob, basis, rng))
    else:
        g.pop(int(rng.integers(len(g))))
    return _from_genes(g, prob, basis)

# ==============================================================================
# GENETIC ALGORITHM: populasi 50, seleksi turnamen 3, pc = 0,8, pm = 0,1, elitisme 1, berhenti di 3.000 evaluasi.
# ==============================================================================
def run_ga(prob, basis, init_sol, rng, init_method=None, budget=3000,
           pop_size=50, pc=0.8, pm=0.1, tour_size=3):
    """Genetic Algorithm: populasi 50 solusi x 60 generasi = 3.000 evaluasi."""
    init_method = init_method or default_init_method(basis)
    ev = Evaluator(prob, basis, budget)
    pop = [init_sol.copy()]                          # anggota pertama = solusi awal bersama GA/SA
    while len(pop) < pop_size:
        k0 = int(rng.integers(2, prob.Kmax + 1))
        pop.append(make_initial(prob, k0, init_method, basis, rng))
    fits = np.array([ev(s) for s in pop])            # fitness = rata-rata Silhouette (50 evaluasi)
    init_best = pop[int(fits.argmax())]
    info = dict(k_init_shared=pop[0].k, sil_init_shared=float(fits[0]),
                k_init_best=init_best.k, sil_init_best=float(fits.max()))

    def tournament():                                # seleksi turnamen berukuran tour_size
        cand = rng.choice(len(pop), tour_size, replace=False)
        return pop[cand[fits[cand].argmax()]]

    while ev.n_eval + pop_size <= budget:            # kriteria penghentian: sisa anggaran >= 1 generasi
        e = int(fits.argmax())
        elite, elite_fit = pop[e].copy(), fits[e]
        children = []
        while len(children) < pop_size:
            p1, p2 = tournament(), tournament()
            # crossover dengan peluang pc, selain itu anak = salinan induk 1
            child = crossover(p1, p2, prob, basis, rng) if rng.random() < pc else p1.copy()
            if rng.random() < pm:                    # mutasi k dengan peluang pm
                child = mutate_k(child, prob, basis, rng)
            children.append(child)
        cf = np.array([ev(c) for c in children])
        w = int(cf.argmin())
        children[w], cf[w] = elite, elite_fit      # elitisme: solusi terbaik tidak hilang
        pop, fits = children, cf
    return ev, info

# ### 3.4 Materi: Simulated Annealing (SA)
#
# SA meniru proses pendinginan logam. Berbeda dengan GA, SA hanya memegang **satu solusi**. Di setiap iterasi dibuat satu **solusi usulan (kandidat)**, yaitu perubahan kecil (perturbasi) dari solusi sekarang:
#
# | Gerakan | Basis K-Means | Basis PAM |
# |---|---|---|
# | **geser** | satu pusat digeser acak (simpangan 10% simpangan baku data) | satu medoid diganti salah satu dari 10 tetangga terdekatnya |
# | **tambah** | tambah 1 pusat (titik jauh lebih mungkin terpilih) | sama, berupa titik data |
# | **hapus** | hapus 1 pusat acak | hapus 1 medoid acak |
# | **gabung** | 2 pusat terdekat dilebur jadi rata-rata berbobot | medoid dari cluster yang lebih kecil dibuang |
# | **pecah** | cluster dengan SSE terbesar diberi pusat kedua di anggota terjauhnya | sama |
#
# **Kriteria Metropolis** untuk menerima usulan, dengan $\Delta = \bar s_{\text{usulan}} - \bar s_{\text{sekarang}}$:
#
# $$P(\text{terima}) = \begin{cases} 1 & \Delta \ge 0 \\ e^{\Delta / T} & \Delta < 0 \end{cases}$$
#
# Jadi usulan yang lebih baik selalu diterima, dan usulan yang **lebih buruk pun masih bisa diterima**. Ini supaya SA bisa keluar dari optimum lokal. Peluang menerima yang lebih buruk mengecil seiring suhu T turun.
#
# **Pengaturan:** suhu awal T₀ = 1, laju pendinginan 0,95 (T ← 0,95·T), 20 iterasi per suhu, berhenti di 3.000 evaluasi (= 150 tahap suhu, suhu akhir ≈ 0,95¹⁵⁰ ≈ 0,0005).

# ==============================================================================
# Gerakan SA: geser, tambah, hapus, gabung, pecah (hanya gerakan yang sah untuk k saat ini).
# ==============================================================================
MOVES = ["geser", "tambah", "hapus", "gabung", "pecah"]


def perturb(sol, prob, basis, rng):
    """Solusi usulan SA: satu perubahan kecil pada solusi sekarang."""
    k = sol.k
    valid = [m for m in MOVES
             if not ((m in ("tambah", "pecah") and k >= prob.Kmax) or
                     (m in ("hapus", "gabung") and k <= 2))]
    move = valid[int(rng.integers(len(valid)))]
    g = _genes(sol, basis)
    if move == "geser":
        j = int(rng.integers(k))
        if basis == "kmeans":
            g[j] = g[j] + rng.normal(0, 0.1 * prob.scale)
        else:
            g[j] = int(rng.choice(prob.knn[g[j]]))
    elif move == "tambah":
        g.append(_new_gene(sol, prob, basis, rng))
    elif move == "hapus":
        g.pop(int(rng.integers(k)))
    elif move == "gabung":
        dc = cdist(sol.C, sol.C)
        np.fill_diagonal(dc, np.inf)
        i, j = np.unravel_index(dc.argmin(), dc.shape)
        size = np.bincount(sol.labels, minlength=k)
        if basis == "kmeans":
            w = size[[i, j]] + 1e-9
            g[i] = (w[0] * sol.C[i] + w[1] * sol.C[j]) / w.sum()
            g.pop(j)
        else:
            g.pop(i if size[i] < size[j] else j)
    else:  # pecah: cluster dengan SSE terbesar mendapat pusat kedua di anggota terjauhnya
        sse = np.array([((prob.X[sol.labels == c] - sol.C[c]) ** 2).sum() for c in range(k)])
        c = int(sse.argmax())
        mem = np.where(sol.labels == c)[0]
        far = mem[((prob.X[mem] - sol.C[c]) ** 2).sum(1).argmax()]
        g.append(prob.X[far].copy() if basis == "kmeans" else int(far))
    return _from_genes(g, prob, basis), move

# ==============================================================================
# SIMULATED ANNEALING: T0 = 1, α = 0,95, 20 iterasi per suhu, kriteria Metropolis, berhenti di 3.000 evaluasi.
# ==============================================================================
def run_sa(prob, basis, init_sol, rng, budget=3000, T0=1.0, cooling=0.95, iter_per_T=20):
    """Simulated Annealing: 20 iterasi per suhu, suhu turun x0,95 tiap tahap."""
    ev = Evaluator(prob, basis, budget)
    cur = init_sol.copy()
    f_cur = ev(cur)
    info = dict(k_init_shared=cur.k, sil_init_shared=float(f_cur),
                k_init_best=cur.k, sil_init_best=float(f_cur))
    T, accepted, worse_accepted = T0, 0, 0
    while not ev.exhausted:                          # kriteria penghentian: 3.000 evaluasi
        for _ in range(iter_per_T):
            if ev.exhausted:
                break
            cand, _ = perturb(cur, prob, basis, rng)  # solusi usulan dari satu gerakan acak
            f = ev(cand)
            delta = f - f_cur                        # Δf > 0 berarti lebih baik (maksimisasi)
            if delta >= 0 or rng.random() < np.exp(delta / T):   # kriteria Metropolis
                worse_accepted += delta < 0
                cur, f_cur = cand, f
                accepted += 1
        T *= cooling                                 # pendinginan geometris T <- α·T
    info.update(accept_rate=accepted / max(ev.n_eval - 1, 1),
                worse_accept_rate=worse_accepted / max(ev.n_eval - 1, 1), T_end=T)
    return ev, info

# ### 3.5 Materi singkat: pembanding klasik
#
# Hasil GA/SA dibandingkan dengan tiga cara klasik menentukan k. Ketiganya menjalankan K-Means untuk setiap k = 2, …, Kmax:
#
# - **Silhouette sweep**: pilih k dengan rata-rata Silhouette terbesar (Rousseeuw, 1987). Kriterianya sama dengan GA/SA, bedanya k dicoba satu per satu.
# - **Elbow**: plot WSS (jumlah kuadrat dalam cluster) terhadap k, pilih titik "siku" tempat penurunan WSS mulai melambat (Thorndike, 1953).
# - **Gap statistic**: $\text{Gap}(k) = E^*[\log W_k] - \log W_k$, yaitu selisih log WSS data acak seragam dan data asli; pilih k terkecil dengan $\text{Gap}(k) \ge \text{Gap}(k+1) - s_{k+1}$ (Tibshirani et al., 2001).
#

# ==============================================================================
# PEMBANDING KLASIK: Silhouette sweep, Elbow (titik lutut WSS), dan Gap statistic untuk k = 2..Kmax.
# ==============================================================================
def classic_k(X, Kmax, seed=0, with_gap=False, B=10):
    """Pembanding k klasik: Silhouette sweep, Elbow (titik lutut), dan Gap statistic."""
    D = squareform(pdist(X))
    ks = np.arange(2, Kmax + 1)
    sil, inertia = [], []
    for k in ks:
        km = KMeans(k, n_init=5, random_state=seed).fit(X)
        sil.append(silhouette_fast(D, km.labels_))
        inertia.append(km.inertia_)
    sil, inertia = np.array(sil), np.array(inertia)
    # Elbow: titik dengan jarak terjauh dari garis lurus ujung-ke-ujung kurva (normalisasi)
    xs = (ks - ks[0]) / (ks[-1] - ks[0])
    ys = (inertia - inertia.min()) / (inertia.max() - inertia.min() + 1e-12)
    k_elbow = int(ks[np.argmax(np.abs((1 - xs) - ys))])   # garis dari (0,1) ke (1,0)
    out = dict(ks=ks.tolist(), silhouette=sil.tolist(), inertia=inertia.tolist(),
               k_silhouette=int(ks[sil.argmax()]), k_elbow=k_elbow)
    if with_gap:
        rng = np.random.default_rng(seed)
        kg = np.arange(1, Kmax + 1)
        logW = np.array([np.log(KMeans(k, n_init=3, random_state=seed).fit(X).inertia_) for k in kg])
        lo, hi = X.min(0), X.max(0)
        ref = np.array([[np.log(KMeans(k, n_init=3, random_state=seed).fit(
            rng.uniform(lo, hi, size=X.shape)).inertia_) for k in kg] for _ in range(B)])
        gap = ref.mean(0) - logW
        s = ref.std(0) * np.sqrt(1 + 1 / B)
        k_gap = int(kg[-1])
        for i in range(len(kg) - 1):
            if gap[i] >= gap[i + 1] - s[i + 1]:
                k_gap = int(kg[i])
                break
        out.update(gap_ks=kg.tolist(), gap=gap.tolist(), gap_se=s.tolist(), k_gap=k_gap)
    return out

# ---
# ## Langkah 4 — Output satu replikasi
#
# Sebelum menjalankan simulasi besar, saya coba dulu **satu replikasi** pada contoh data S2 (tumpang tindih) supaya terlihat apa saja output yang dihasilkan.
#
# Fungsi `run_replication` melakukan:
# 1. Membuat `Problem` dan mengundi **satu k awal** untuk replikasi ini.
# 2. Untuk tiap basis (K-Means, PAM): membuat **satu solusi awal**, lalu menjalankan GA dan SA dari titik awal yang sama.
# 3. Mencatat untuk tiap konfigurasi: k optimal, nilai objektif, k dan Silhouette awal, waktu, jumlah evaluasi, metrik evaluasi, kurva konvergensi, dan lintasan k.
# 4. Menjalankan **pembanding klasik** (Silhouette sweep) pada data yang sama.
#
# Fungsi `evaluate_partition` menghitung metrik evaluasi (dijelaskan di Langkah 5). Fungsi `classic_k` (sel pertama di bawah) adalah pembanding klasik, isinya: Silhouette sweep, Elbow (titik lutut, yaitu titik terjauh dari garis lurus ujung-ke-ujung kurva SSE), dan Gap statistic (Tibshirani dkk., 2001).

# ==============================================================================
# Satu replikasi eksperimen: keempat konfigurasi dari solusi awal yang sama + pembanding klasik + semua metrik.
# ==============================================================================
CONFIGS = [("GA", "kmeans"), ("GA", "pam"), ("SA", "kmeans"), ("SA", "pam")]
CONFIG_NAMES = {c: f"{c[0]}-{'KMeans' if c[1] == 'kmeans' else 'PAM'}" for c in CONFIGS}


def _downsample(h, m=100):
    h = np.asarray(h, dtype=float)
    pos = np.linspace(0, len(h) - 1, m).round().astype(int)
    return h[pos].tolist()


def evaluate_partition(X, labels, y_true=None):
    """Metrik kualitas partisi (internal) dan ketepatan terhadap label asli (eksternal)."""
    out = dict(k=int(len(np.unique(labels))))
    if out["k"] >= 2:
        out.update(silhouette=float(silhouette_score(X, labels)),
                   db=float(davies_bouldin_score(X, labels)),
                   ch=float(calinski_harabasz_score(X, labels)))
    if y_true is not None:
        keep = y_true >= 0                    # outlier (-1) tidak ikut dihitung
        out.update(ari=float(adjusted_rand_score(y_true[keep], labels[keep])),
                   nmi=float(normalized_mutual_info_score(y_true[keep], labels[keep])))
    return out


def run_replication(X, y_true, seed, k_true=None, budget=3000, scenario="-",
                    Kmax=None, init_methods=None):
    """Satu replikasi: semua konfigurasi dijalankan pada data yang sama,
    dengan titik awal yang sama (k awal dan pusat awal) untuk GA dan SA."""
    prob = Problem(X, Kmax)
    rng0 = np.random.default_rng(seed)
    k0 = int(rng0.integers(2, prob.Kmax + 1))          # k awal diundi dari 2..Kmax
    rows, curves = [], []
    for basis in ("kmeans", "pam"):
        method = (init_methods or {}).get(basis, default_init_method(basis))
        init_sol = make_initial(prob, k0, method, basis, np.random.default_rng(seed + 10_000))
        for algo in ("GA", "SA"):
            rng = np.random.default_rng([seed, 1 if algo == "GA" else 2, 1 if basis == "kmeans" else 2])
            t0 = time.perf_counter()
            if algo == "GA":
                ev, info = run_ga(prob, basis, init_sol.copy(), rng, method, budget)
            else:
                ev, info = run_sa(prob, basis, init_sol.copy(), rng, budget)
            dt = time.perf_counter() - t0
            best = ev.best
            row = dict(skenario=scenario, replikasi=seed, metode=algo, basis=basis,
                       konfigurasi=CONFIG_NAMES[(algo, basis)], k_awal_undian=k0,
                       waktu_detik=dt, n_evaluasi=ev.n_eval, Kmax=prob.Kmax,
                       objektif=float(ev.best_fit), **info)
            row.update(evaluate_partition(X, best.labels, y_true))
            if k_true is not None:
                row["k_benar"] = int(row["k"] == k_true)
                row["k_true"] = k_true
            row["k_di_batas"] = int(row["k"] in (2, prob.Kmax))
            rows.append(row)
            curves.append(dict(skenario=scenario, replikasi=seed, konfigurasi=row["konfigurasi"],
                               best=_downsample(ev.hist_best), k_best=_downsample(ev.hist_k_best),
                               k_cur=_downsample(ev.hist_k_cur), labels=best.labels.tolist()))
    cl = classic_k(X, prob.Kmax, seed=seed)
    km = KMeans(cl["k_silhouette"], n_init=5, random_state=seed).fit(X)
    row = dict(skenario=scenario, replikasi=seed, metode="Klasik", basis="kmeans",
               konfigurasi="Klasik (Silhouette sweep)", Kmax=prob.Kmax,
               k_elbow=cl["k_elbow"], objektif=float(max(cl["silhouette"])))
    row.update(evaluate_partition(X, km.labels_, y_true))
    if k_true is not None:
        row["k_benar"] = int(row["k"] == k_true)
        row["k_true"] = k_true
    rows.append(row)
    return rows, curves

# ==============================================================================
# Uji coba satu replikasi pada data simulasi S2.
# ==============================================================================
X_demo, y_demo, _ = contoh["S2"]
t0 = time.time()
rows_demo, curves_demo = run_replication(X_demo, y_demo, seed=1, k_true=K_TRUE, budget=BUDGET, scenario="S2")
print(f"Satu replikasi (4 konfigurasi + klasik) selesai dalam {time.time()-t0:.1f} detik")
kolom = ["konfigurasi", "k_init_shared", "sil_init_shared", "k", "objektif", "n_evaluasi", "waktu_detik", "ari", "nmi"]
pd.DataFrame(rows_demo)[kolom].round(3)

# Tabel di atas adalah **hasil satu replikasi**: dari k awal yang sama, ke mana tiap konfigurasi bergerak (k awal → k akhir), Silhouette yang dicapai, waktunya, dan seberapa tepat hasilnya dibanding label asli.
#
# Grafik di bawah adalah output pendukungnya:
# - **Kurva konvergensi**: Silhouette terbaik sejauh ini terhadap jumlah evaluasi. Kurva ini menunjukkan apakah 3.000 evaluasi sudah cukup (kurva sudah datar) atau masih naik.
# - **Lintasan k**: k dari solusi terbaik selama pencarian.
# - **Plot PCA 2D** dari hasil konfigurasi dengan Silhouette tertinggi.

# ==============================================================================
# Grafik satu replikasi: kurva konvergensi dan lintasan k keempat konfigurasi.
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
x_eval = np.linspace(0, BUDGET, 100)
for c in curves_demo:
    axes[0].plot(x_eval, c["best"], label=c["konfigurasi"], color=WARNA[c["konfigurasi"]], lw=2)
    axes[1].step(x_eval, c["k_best"], label=c["konfigurasi"], color=WARNA[c["konfigurasi"]], lw=2, where="post")
axes[0].set(title="Kurva konvergensi", xlabel="jumlah evaluasi", ylabel="Silhouette terbaik")
axes[1].axhline(K_TRUE, ls="--", c="gray"); axes[1].text(BUDGET*0.98, K_TRUE+.2, "k benar", ha="right", color="gray")
axes[1].set(title="Lintasan k (solusi terbaik)", xlabel="jumlah evaluasi", ylabel="k")
axes[0].legend()
terbaik = max(curves_demo, key=lambda c: c["best"][-1])
Z = PCA(2).fit_transform(X_demo)
axes[2].scatter(Z[:, 0], Z[:, 1], c=terbaik["labels"], cmap="tab10", s=14)
axes[2].set(title=f"PCA 2D – {terbaik['konfigurasi']} (k = {len(set(terbaik['labels']))})", xticks=[], yticks=[])
plt.tight_layout()

# **Interpretasi.** Contoh S2 ini termasuk kasus sulit. Dari k awal 9 (Silhouette awal 0,18 untuk basis K-Means dan 0,10 untuk PAM), keempat konfigurasi turun ke **k = 2** dalam kurang dari 200 evaluasi, dengan Silhouette sekitar 0,36. Padahal k sebenarnya 4, dan ARI-nya hanya sekitar 0,24.
#
# Apakah algoritmanya gagal? Ternyata tidak. Silhouette dari **partisi aslinya** (4 cluster) hanya **0,283**, lebih rendah daripada 0,365 yang ditemukan. Jadi menurut Silhouette, membagi data menjadi 2 kelompok memang "lebih bagus" daripada 4 kelompok yang sebenarnya. GA dan SA sudah melakukan tugasnya, yaitu memaksimumkan Silhouette. Masalahnya ada di Silhouette sebagai penentu k ketika cluster tumpang tindih. Temuan ini akan saya cek secara sistematis di Langkah 5.

# ---
# ## Menjalankan eksperimen
#
# Urutannya sama dengan urutan data: simulasi, lalu benchmark, lalu Wine.
#
# ### Simulasi Monte Carlo: 30 replikasi × 4 skenario
#
# **Kenapa perlu diulang?** GA, SA, dan pembangkitan data sama-sama mengandung unsur acak, jadi hasil satu kali jalan bisa saja kebetulan. Karena itu tiap skenario diulang **30 kali**. Setiap replikasi memakai seed berbeda: datanya baru, k awalnya baru, dan GA/SA-nya juga berjalan dengan bilangan acak baru. Hasilnya adalah **sebaran** kinerja, bukan satu angka.
#
# Seed setiap replikasi dibuat dari `SEED_AWAL + 100 × nomor_skenario + r`, jadi semuanya bisa diulang persis.
#
# Total jalan: 4 skenario × 30 replikasi × 4 konfigurasi = 480 jalan × 3.000 evaluasi. Replikasi dijalankan paralel dengan `joblib`.

# ==============================================================================
# MENJALANKAN EKSPERIMEN. Studi simulasi: R replikasi × 4 skenario, dijalankan paralel dengan joblib.
# ==============================================================================
def satu_replikasi(s, r):
    seed = SEED_AWAL + 100 * list(SCENARIOS).index(s) + r
    X, y, mix = generate_scenario(s, seed)
    rows, curves = run_replication(X, y, seed, k_true=K_TRUE, budget=BUDGET, scenario=s)
    for d in rows + curves:
        d["replikasi"] = r
    for d in rows:
        d["omega_tercapai"] = mix["bar_omega"]
    return rows, curves

t0 = time.time()
keluaran = Parallel(n_jobs=N_JOBS)(delayed(satu_replikasi)(s, r) for s in SCENARIOS for r in range(R))
print(f"Simulasi selesai dalam {(time.time()-t0)/60:.1f} menit")

hasil = pd.DataFrame([row for rows, _ in keluaran for row in rows])
kurva = [c for _, curves in keluaran for c in curves]
hasil.to_csv(f"{OUT_DIR}/hasil_simulasi.csv", index=False)
print("Ukuran tabel hasil:", hasil.shape)
hasil.head()

# ### Benchmark SIPU: 30 replikasi × 6 instance
#
# Setiap replikasi mengambil **subsampel bertingkat baru** dari instance benchmark (ditambah outlier baru untuk S1 + outlier), lalu keempat konfigurasi dan pembanding klasik dijalankan dari titik awal yang sama, persis seperti pada data simulasi. k sebenarnya = 15 untuk S1–S4 dan 8 untuk Unbalance.

# ==============================================================================
# 30 replikasi × 6 instance benchmark SIPU.
# ==============================================================================
def satu_benchmark(nm, r):
    seed = SEED_AWAL + 500 + 100 * list(BENCHMARK).index(nm) + r
    X, y = generate_benchmark(nm, seed, BENCH_DATA)
    rows, curves = run_replication(X, y, seed, k_true=BENCH_K[nm], budget=BUDGET, scenario=nm)
    for d in rows + curves:
        d["replikasi"] = r
    return rows, curves

t0 = time.time()
kel_bench = Parallel(n_jobs=N_JOBS)(delayed(satu_benchmark)(nm, r) for nm in BENCHMARK for r in range(R))
hasil_bench = pd.DataFrame([row for rows, _ in kel_bench for row in rows])
kurva_bench = [c for _, curves in kel_bench for c in curves]
hasil_bench.to_csv(f"{OUT_DIR}/hasil_benchmark.csv", index=False)
print(f"Benchmark selesai dalam {(time.time()-t0)/60:.1f} menit; ukuran tabel: {hasil_bench.shape}")

# ### Data nyata Wine: 30 kali jalan
#
# Pada data Wine, datanya **selalu sama** (178 sampel). Yang berubah antar-jalan hanya seed, yaitu k awal, pusat awal, dan keacakan GA/SA. Jadi variasi hasil di sini murni berasal dari **keacakan algoritma**.
#
# Saya jalankan dua versi: **dengan z-score** (versi utama, karena skala variabelnya beda jauh) dan **tanpa z-score** (sebagai pembanding, untuk menunjukkan pengaruh standarisasi).

# ==============================================================================
# 30 jalan pada data nyata Wine, dengan dan tanpa z-score.
# ==============================================================================
def wine_rep(r, data, label):
    rows, curves = run_replication(data, wine_y, seed=SEED_AWAL + 900 + r,
                                   k_true=3 if wine_y is not None else None, budget=BUDGET, scenario=label)
    for d in rows + curves:
        d["replikasi"] = r
    return rows, curves

t0 = time.time()
kel_wine = Parallel(n_jobs=N_JOBS)(delayed(wine_rep)(r, d, lab) for lab, d in
                                   [("Wine (z-score)", wine_Z), ("Wine (tanpa z-score)", wine_X.values)] for r in range(R))
hasil_wine = pd.DataFrame([row for rows, _ in kel_wine for row in rows])
kurva_wine = [c for _, curves in kel_wine for c in curves]
hasil_wine.to_csv(f"{OUT_DIR}/hasil_wine.csv", index=False)
print(f"Wine selesai dalam {(time.time()-t0)/60:.1f} menit; ukuran tabel: {hasil_wine.shape}")

# ---
# ## Langkah 5 — Evaluasi
#
# ### 5.1 Materi: ukuran kinerja
#
# Evaluasi menjawab tiga pertanyaan:
#
# **(a) Seberapa baik partisinya?** (metrik internal, tanpa label asli)
# - **Silhouette**: makin besar makin baik (rumus di Langkah 3.1).
# - **Davies–Bouldin (DB)**: rata-rata rasio "sebaran dalam cluster / jarak antar-pusat" untuk pasangan cluster yang paling mirip. **Makin kecil makin baik.**
# - **Calinski–Harabasz (CH)**: rasio keragaman antar-cluster terhadap dalam-cluster, disesuaikan dengan k dan n. **Makin besar makin baik.**
#
# **(b) Seberapa tepat terhadap kebenaran?** (metrik eksternal, butuh label asli)
# - **ARI** (Adjusted Rand Index, Hubert & Arabie 1985): kesesuaian pasangan titik antara partisi hasil dan partisi asli, dikoreksi peluang. 1 = sama persis, sekitar 0 = seperti acak.
# - **NMI** (Normalized Mutual Information): informasi bersama antara dua partisi, dinormalisasi ke 0–1.
# - **k recovery rate**: proporsi replikasi yang menemukan k = k sebenarnya.
# - Pada S4, ARI dan NMI dihitung **hanya pada titik non-outlier**, karena outlier memang tidak punya cluster asli.
#
# **(c) Apakah bedanya nyata atau kebetulan?**
# - **Uji Friedman**: uji nonparametrik untuk membandingkan beberapa metode yang diukur pada blok yang sama (di sini blok = replikasi, karena keempat konfigurasi dijalankan pada data yang sama). Dalam tiap replikasi, keempat konfigurasi diberi peringkat. $H_0$: semua konfigurasi punya peringkat rata-rata yang sama.
# - **Post-hoc Nemenyi** (Demšar, 2006): kalau Friedman signifikan, pasangan mana yang berbeda. Dua konfigurasi dianggap berbeda nyata kalau selisih peringkat rata-ratanya melebihi *critical difference*: $CD = \frac{q_\alpha}{\sqrt 2}\sqrt{\frac{k(k+1)}{6N}}$.
#
# **Monte Carlo standard error (MCSE).** Karena hasil simulasi juga estimasi, setiap rata-rata saya laporkan beserta MCSE-nya (Morris dkk., 2019): $\text{MCSE}(\bar x) = s/\sqrt R$ untuk rata-rata dan $\sqrt{\hat p(1-\hat p)/R}$ untuk proporsi (k recovery rate). Dengan R = 30, selisih k recovery yang kecil (di bawah sekitar 15–20 poin persen) **belum bisa dianggap beda**.

# ==============================================================================
# LANGKAH 5. Evaluasi: MCSE untuk rata-rata dan proporsi, uji Friedman dan post-hoc Nemenyi (CD).
# ==============================================================================
def mcse_mean(x):
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def mcse_prop(p, R):
    return float(np.sqrt(p * (1 - p) / R))


def friedman_nemenyi(df, metric, higher_is_better=True,
                     configs=("GA-KMeans", "GA-PAM", "SA-KMeans", "SA-PAM")):
    """Uji Friedman (blok = replikasi) + post-hoc Nemenyi (Demsar, 2006)."""
    wide = df.pivot_table(index="replikasi", columns="konfigurasi", values=metric)[list(configs)].dropna()
    N, k = wide.shape
    vals = wide.values if higher_is_better else -wide.values
    ranks = np.array([rankdata(-r) for r in vals])     # peringkat 1 = terbaik
    mean_rank = pd.Series(ranks.mean(0), index=wide.columns)
    if np.allclose(vals, vals[:, [0]]):
        return dict(stat=np.nan, p=1.0, mean_rank=mean_rank, nemenyi=None, cd=np.nan, N=N,
                    catatan="semua konfigurasi memberi nilai sama di setiap replikasi")
    stat, p = friedmanchisquare(*[wide[c].values for c in wide.columns])
    se = np.sqrt(k * (k + 1) / (6 * N))
    pm = pd.DataFrame(np.ones((k, k)), index=wide.columns, columns=wide.columns)
    for i, j in combinations(range(k), 2):
        q = abs(mean_rank.iloc[i] - mean_rank.iloc[j]) / se * np.sqrt(2)
        pm.iloc[i, j] = pm.iloc[j, i] = studentized_range.sf(q, k, np.inf)
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * se
    return dict(stat=float(stat), p=float(p), mean_rank=mean_rank, nemenyi=pm, cd=float(cd), N=N,
                catatan="")

# ### 5.2 Tabel ringkasan per skenario dan konfigurasi
#
# Format setiap sel: **rata-rata ± MCSE** dari 30 replikasi.

# ==============================================================================
# Tabel ringkasan per skenario dan konfigurasi (rata-rata ± MCSE).
# ==============================================================================
def ringkas_tabel(df):
    out = []
    for (s, c), g in df.groupby(["skenario", "konfigurasi"], sort=False):
        R_ = len(g)
        p = g["k_benar"].mean() if "k_benar" in g else np.nan
        baris = {"skenario": s, "konfigurasi": c,
                 "k recovery": f"{p:.2f} ± {mcse_prop(p, R_):.2f}" if p == p else "-",
                 "k (median)": g["k"].median()}
        for m, nama in [("ari", "ARI"), ("nmi", "NMI"), ("silhouette", "Silhouette"), ("db", "DB"), ("ch", "CH")]:
            if m in g and g[m].notna().any():
                baris[nama] = f"{g[m].mean():.3f} ± {mcse_mean(g[m]):.3f}"
        if g["waktu_detik"].notna().any():
            baris["waktu (dtk)"] = f"{g['waktu_detik'].mean():.2f}"
        out.append(baris)
    return pd.DataFrame(out)

hasil["konfigurasi"] = pd.Categorical(hasil["konfigurasi"], URUTAN, ordered=True)
hasil = hasil.sort_values(["skenario", "konfigurasi"])
tabel_ringkas = ringkas_tabel(hasil)
tabel_ringkas.to_csv(f"{OUT_DIR}/tabel_ringkasan.csv", index=False)
tabel_ringkas

# **Interpretasi tabel ringkasan:**
#
# - **S1 (terpisah):** keempat konfigurasi, termasuk Silhouette sweep klasik, memberi hasil yang **praktis identik**: k recovery 0,73, ARI 0,914, Silhouette 0,567. Jadi pada data mudah, cara mencari k (GA/SA/sweep) tidak berpengaruh.
# - **S2 (tumpang tindih):** k recovery turun tajam ke **0,23** (klasik 0,27), median k = 3, dan ARI sekitar 0,58–0,61. Metode cenderung **menggabungkan** cluster yang menempel.
# - **S3 (tak seimbang):** k recovery **0,50**, median k = 3,5, ARI 0,84. Cluster kecil sering ikut tergabung ke cluster tetangganya.
# - **S4 (outlier):** k recovery hanya **0,23–0,30** (klasik 0,13), tetapi ARI tetap cukup tinggi (0,80–0,84). Ini karena k yang meleset kebanyakan berasal dari outlier yang dijadikan cluster sendiri, sementara 4 cluster aslinya tetap terpisah dengan benar. Basis PAM memberi **DB lebih kecil** (0,766 dan 0,757 vs 0,807 dan 0,804).
#
# **Catatan MCSE:** dengan R = 30, MCSE k recovery sekitar ±0,08. Jadi selisih antar-konfigurasi, misalnya GA-PAM 0,30 vs GA-KMeans 0,23 di S4, **masih dalam batas galat simulasi** dan belum bisa disebut berbeda.

# ### 5.3 Ketepatan menemukan k
#
# Grafik kiri: **k recovery rate** per skenario, dengan garis galat ± 1 MCSE. Grafik kanan: **sebaran k yang ditemukan**, supaya terlihat apakah kesalahan k cenderung terlalu kecil atau terlalu besar.

# ==============================================================================
# k recovery rate per skenario dan konfigurasi (± MCSE).
# ==============================================================================
rec = hasil.groupby(["skenario", "konfigurasi"], observed=True)["k_benar"].agg(["mean", "count"]).reset_index()
rec["mcse"] = np.sqrt(rec["mean"] * (1 - rec["mean"]) / rec["count"])
fig, axes = plt.subplots(1, 2, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 1.4]))
lebar = 0.16
for i, c in enumerate(URUTAN):
    d = rec[rec["konfigurasi"] == c]
    xpos = np.arange(len(d)) + (i - 2) * lebar
    axes[0].bar(xpos, d["mean"], lebar, yerr=d["mcse"], color=WARNA[c], label=c, capsize=2)
axes[0].set_xticks(range(4), [f"{s}\n{SCENARIOS[s]['nama']}" for s in SCENARIOS])
axes[0].set(ylabel="k recovery rate", ylim=(0, 1.08), title="Proporsi replikasi yang menemukan k = 4")
axes[0].legend(fontsize=8, loc="lower left")

dist = hasil.groupby(["skenario", "konfigurasi", "k"], observed=True).size().unstack(fill_value=0)
dist = dist.reindex(columns=range(2, int(hasil["k"].max()) + 1), fill_value=0)
dist.index = [f"{s} | {c}" for s, c in dist.index]
sns.heatmap(dist, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1], annot_kws={"size": 7})
axes[1].set(title="Banyaknya replikasi menurut k yang ditemukan (k benar = 4)", xlabel="k ditemukan", ylabel="")
axes[1].tick_params(axis="y", labelsize=7)
plt.tight_layout()

# **Interpretasi.** Arah kesalahan k ternyata bergantung pada karakter datanya:
#
# - **S1, S2, S3 → k terlalu kecil.** Di S1, 8 dari 30 replikasi menemukan k = 3 atau 2. Di S2, k = 2 justru yang paling sering (13 kali). Di S3, cluster kecil sering tergabung (k = 3 sebanyak 10 kali).
# - **S4 → k terlalu besar.** Sebarannya melebar sampai k = 8, karena kelompok outlier dijadikan cluster tambahan. Pembanding klasik paling sering memberi k = 5 (10 kali), sedangkan GA-PAM paling sering memberi k = 4 (9 kali).
# - Untuk S1–S3, distribusi k dari keempat konfigurasi **sama persis**. Ini tanda bahwa semuanya sampai di optimum Silhouette yang sama.

# **Pertanyaan penting: kalau k meleset, apakah GA/SA gagal mencari, atau memang Silhouette yang "memilih" k lain?**
#
# Untuk menjawabnya, saya hitung Silhouette dari **partisi sebenarnya** (label asli) di setiap replikasi, lalu saya bandingkan dengan Silhouette yang ditemukan algoritma. Kalau Silhouette hasil temuan ≥ Silhouette partisi asli, artinya algoritma sudah berhasil memaksimumkan fungsi objektif, dan menurut Silhouette partisi temuan itu memang "lebih bagus" daripada kebenarannya. S4 tidak diikutkan karena outlier tidak punya cluster asli.

# ==============================================================================
# Diagnostik: apakah Silhouette partisi temuan ≥ Silhouette partisi asli?
# ==============================================================================
diag = []
for s in ["S1", "S2", "S3"]:
    for r in range(R):
        X, y, _ = generate_scenario(s, SEED_AWAL + 100 * list(SCENARIOS).index(s) + r)
        diag.append(dict(skenario=s, replikasi=r, sil_label_asli=silhouette_score(X, y)))
diag = pd.DataFrame(diag)
cek = hasil[hasil["konfigurasi"] == "GA-KMeans"].merge(diag, on=["skenario", "replikasi"])
cek["k_tepat"] = np.where(cek["k_benar"] == 1, "k tepat", "k meleset")
ringkas_diag = cek.groupby(["skenario", "k_tepat"]).agg(
    jumlah_replikasi=("replikasi", "size"),
    sil_ditemukan=("objektif", "mean"),
    sil_partisi_asli=("sil_label_asli", "mean"),
    persen_temuan_lebih_tinggi=("objektif", lambda v: 100 * np.mean(v.values >= cek.loc[v.index, "sil_label_asli"].values - 1e-9)))
ringkas_diag.round(3)

# **Interpretasi.** Hasilnya sangat tegas: di **100% replikasi** S1–S3, Silhouette yang ditemukan GA **lebih tinggi atau sama** dengan Silhouette partisi aslinya. Pada replikasi yang k-nya meleset, selisihnya cukup besar, misalnya S2: 0,394 vs 0,294, dan S3: 0,649 vs 0,584.
#
# Artinya, **ketika k meleset, penyebabnya bukan pencarian yang gagal**, tetapi karena **optimum Silhouette memang tidak berada di k yang benar**. Ini kesimpulan terpenting dari studi simulasi ini, dan sejalan dengan sifat Silhouette yang cenderung menyukai cluster yang sedikit tetapi terpisah jauh.

# ### 5.4 Ketepatan partisi: ARI dan NMI
#
# k yang benar belum tentu berarti pembagiannya benar, dan sebaliknya k yang meleset satu bisa saja tetap memberi partisi yang hampir benar. Karena itu ARI dan NMI juga dilihat sebarannya.

# ==============================================================================
# Sebaran ARI dan NMI per replikasi.
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(17, 4.3))
for ax, m in zip(axes, ["ari", "nmi"]):
    sns.boxplot(data=hasil, x="skenario", y=m, hue="konfigurasi", hue_order=URUTAN, palette=WARNA, ax=ax,
                fliersize=2, linewidth=.8)
    ax.set(title=m.upper() + " per skenario (30 replikasi)", ylabel=m.upper(), xlabel="")
    ax.legend_.remove()
axes[1].legend(fontsize=8, loc="lower left")
plt.tight_layout()

# **Interpretasi.** Di S1 hampir semua replikasi punya ARI mendekati 1. Titik-titik rendah di boxplot berasal dari replikasi dengan k = 3. S2 punya sebaran ARI paling lebar (sekitar 0,2–1), sesuai dengan sulitnya membedakan cluster yang menempel. Di S4, meskipun k sering meleset, ARI pada titik non-outlier tetap tinggi, sehingga cluster aslinya sebenarnya tetap terpisah dengan benar. Antar-konfigurasi, kotak-kotaknya hampir bertumpuk, jadi tidak ada konfigurasi yang jelas lebih tepat.

# ### 5.5 Konvergensi dan lintasan k
#
# Kurva di bawah adalah **rata-rata dari 30 replikasi**. Pertanyaan utamanya: apakah 3.000 evaluasi sudah cukup? Kalau kurva sudah datar jauh sebelum 3.000, anggaran itu cukup. Kalau masih naik di ujung, anggarannya perlu ditambah.

# ==============================================================================
# Kurva konvergensi rata-rata dan eval99 (jumlah evaluasi sampai 99% kenaikan akhir).
# ==============================================================================
kv = pd.DataFrame(kurva)
fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
for j, s in enumerate(SCENARIOS):
    for c in URUTAN[:4]:
        g = kv[(kv["skenario"] == s) & (kv["konfigurasi"] == c)]
        axes[0, j].plot(x_eval, np.mean(np.vstack(g["best"]), 0), color=WARNA[c], label=c, lw=2)
        axes[1, j].plot(x_eval, np.mean(np.vstack(g["k_best"]), 0), color=WARNA[c], lw=2)
    axes[0, j].set_title(f"{s} – {SCENARIOS[s]['nama']}")
    axes[1, j].axhline(K_TRUE, ls="--", c="gray")
    axes[1, j].set_xlabel("jumlah evaluasi")
axes[0, 0].set_ylabel("rata-rata Silhouette terbaik"); axes[1, 0].set_ylabel("rata-rata k solusi terbaik")
axes[0, 0].legend(fontsize=8)
plt.tight_layout()

# kapan 99% peningkatan akhir tercapai?
cap = []
for (s, c), g in kv.groupby(["skenario", "konfigurasi"]):
    m = np.mean(np.vstack(g["best"]), 0)
    target = m[0] + 0.99 * (m[-1] - m[0])
    cap.append(dict(skenario=s, konfigurasi=c, eval_capai_99persen=int(x_eval[np.argmax(m >= target)])))
pd.DataFrame(cap).pivot(index="skenario", columns="konfigurasi", values="eval_capai_99persen")

# **Interpretasi.** Semua kurva sudah **datar jauh sebelum 3.000 evaluasi**. Tabel di atas menunjukkan kapan 99% kenaikan akhir sudah tercapai:
#
# - **GA: 60–181 evaluasi.** GA sangat cepat karena di populasi awal sudah ada 50 solusi dengan k yang beragam, jadi k yang bagus cepat "ketemu".
# - **SA: 242–818 evaluasi.** SA lebih lambat karena hanya bergerak satu langkah per iterasi, dan di awal (suhu tinggi) banyak usulan yang lebih buruk masih diterima.
#
# Jadi **anggaran 3.000 evaluasi sudah lebih dari cukup**, sekitar 4 kali lipat kebutuhan SA yang paling lambat. Anggaran bisa diperkecil supaya lebih cepat tanpa banyak kehilangan kualitas.
#
# Lintasan k (baris bawah) menunjukkan bahwa k turun cepat dari k awal (sekitar 9–11) menuju 3–4. Di S4, k pada basis K-Means pelan-pelan **naik** setelah evaluasi ke-500, karena algoritma terus menemukan sedikit kenaikan Silhouette dengan memecah kelompok outlier.

# ### 5.6 Seberapa jauh pencarian memperbaiki titik awal
#
# Bagian ini membandingkan k dari inisiasi dengan k akhir. k ini **bukan k optimal**, melainkan titik mulai. Tabel ini membandingkan Silhouette dan k di titik awal dengan hasil akhir.

# ==============================================================================
# Perbaikan dari solusi awal ke solusi akhir (k awal -> k akhir, Silhouette awal -> akhir).
# ==============================================================================
meta = hasil[hasil["metode"] != "Klasik"].copy()
meta["konfigurasi"] = meta["konfigurasi"].astype(str)
perbaikan = meta.groupby(["skenario", "konfigurasi"]).agg(
    k_awal_median=("k_init_shared", "median"), sil_awal=("sil_init_shared", "mean"),
    k_akhir_median=("k", "median"), sil_akhir=("objektif", "mean")).round(3)
perbaikan["kenaikan_sil"] = (perbaikan["sil_akhir"] - perbaikan["sil_awal"]).round(3)
perbaikan

# ### 5.7 Uji Friedman dan post-hoc Nemenyi
#
# Uji dilakukan per skenario untuk dua metrik: **ARI** (ketepatan) dan **Silhouette** (nilai objektif yang dicapai). Taraf nyata α = 0,05. Peringkat 1 = terbaik.

# ==============================================================================
# Uji Friedman–Nemenyi untuk ARI dan Silhouette pada data simulasi.
# ==============================================================================
uji, nemenyi_sig = [], {}
for nama_data, df_ in [("sim", hasil[hasil["metode"] != "Klasik"])]:
    for s in SCENARIOS:
        for m in ["ari", "silhouette"]:
            r_ = friedman_nemenyi(df_[df_["skenario"] == s].assign(konfigurasi=lambda d: d["konfigurasi"].astype(str)), m)
            pasangan = []
            if r_["nemenyi"] is not None and r_["p"] < 0.05:
                for a, b in combinations(r_["nemenyi"].index, 2):
                    if r_["nemenyi"].loc[a, b] < 0.05:
                        pasangan.append(f"{a} vs {b} (p={r_['nemenyi'].loc[a, b]:.3f})")
            nemenyi_sig[(s, m)] = r_
            uji.append({"skenario": s, "metrik": m.upper(),
                        "chi2 Friedman": None if np.isnan(r_["stat"]) else round(r_["stat"], 2),
                        "p-value": round(r_["p"], 4),
                        **{f"rank {c}": round(v, 2) for c, v in r_["mean_rank"].items()},
                        "CD Nemenyi": round(r_["cd"], 2) if r_["cd"] == r_["cd"] else None,
                        "pasangan berbeda nyata": "; ".join(pasangan) if pasangan else (r_["catatan"] or "-")})
tabel_uji = pd.DataFrame(uji)
tabel_uji.to_csv(f"{OUT_DIR}/uji_friedman_nemenyi.csv", index=False)
tabel_uji

# **Interpretasi uji Friedman–Nemenyi:**
#
# - **S1 dan S3:** tidak signifikan (p ≈ 0,11 dan 0,30). Keempat konfigurasi tidak berbeda.
# - **S2, ARI:** Friedman signifikan (p = 0,0014), tetapi Nemenyi hanya menemukan satu pasangan yang berbeda: **SA-KMeans (peringkat 2,00) lebih baik dari GA-PAM (2,98)**.
# - **S2 dan S4, Silhouette:** signifikan (p < 0,001), dengan pola yang konsisten: **basis K-Means memberi Silhouette lebih tinggi daripada basis PAM**. Ini wajar, karena pusat PAM dibatasi harus titik data, sedangkan pusat K-Means bebas.
# - **GA vs SA pada basis yang sama tidak pernah berbeda nyata** di skenario simulasi mana pun. Di data benchmark polanya berbeda (lihat bagian 5.8).
#
# Satu hal yang perlu dicatat: **signifikan secara statistik belum tentu penting secara praktis.** Selisih Silhouette antara basis K-Means dan PAM hanya sekitar 0,002 (misalnya 0,375 vs 0,373 di S2). Uji menjadi signifikan karena keempat konfigurasi dijalankan pada data yang sama, sehingga perbedaan kecil yang konsisten pun bisa terdeteksi.

# ### 5.8 Hasil benchmark SIPU
#
# Bagian ini menjawab dua hal: (1) bagaimana kinerja keempat konfigurasi pada dataset uji standar, dan (2) apakah pola yang ditemukan di data simulasi juga muncul di benchmark. Format sel: **rata-rata ± MCSE** dari 30 replikasi.

# ==============================================================================
# Hasil benchmark SIPU: urutan kategori konfigurasi untuk tabel dan grafik.
# ==============================================================================
hasil_bench["konfigurasi"] = pd.Categorical(hasil_bench["konfigurasi"], URUTAN, ordered=True)
hasil_bench["skenario"] = pd.Categorical(hasil_bench["skenario"], list(BENCHMARK), ordered=True)
hasil_bench = hasil_bench.sort_values(["skenario", "konfigurasi"])
tabel_bench = ringkas_tabel(hasil_bench)
tabel_bench.to_csv(f"{OUT_DIR}/tabel_ringkasan_benchmark.csv", index=False)
tabel_bench

# **Interpretasi tabel benchmark:**
#
# - **SIPU-S1 dan SIPU-S2 (overlap rendah):** hampir sempurna. k recovery 0,97–1,00 dan ARI 0,98 (S1) dan 0,93 (S2). Semua konfigurasi setara, termasuk pembanding klasik.
# - **SIPU-S3 dan SIPU-S4 (overlap tinggi):** kinerja turun tajam. Di S3 k recovery 0,37–0,67 dengan ARI sekitar 0,71; di S4 k recovery 0,03–0,43 dengan ARI sekitar 0,60. **GA-PAM paling tinggi di keduanya** (0,67 dan 0,43).
# - **SIPU-Unbalance:** semua konfigurasi gagal. k = 2 di hampir semua replikasi (hanya 1 replikasi SA-PAM menemukan k = 8), dan ARI 0,12.
# - **SIPU-S1 + outlier:** ARI pada titik non-outlier tetap sangat tinggi (0,987), tetapi k recovery bervariasi: **GA-PAM 0,80**, GA-KMeans 0,60, SA 0,33.
# - **Waktu:** sekitar 2–3 detik per jalan untuk n = 500, dan sampai sekitar 7 detik untuk basis PAM pada Unbalance (n = 1.000).

# ==============================================================================
# k recovery rate dan sebaran k pada benchmark SIPU.
# ==============================================================================
rb = hasil_bench.groupby(["skenario", "konfigurasi"], observed=True)["k_benar"].agg(["mean", "count"]).reset_index()
rb["mcse"] = np.sqrt(rb["mean"] * (1 - rb["mean"]) / rb["count"])
fig, axes = plt.subplots(2, 1, figsize=(17, 14), gridspec_kw=dict(height_ratios=[1, 2.2]))
for i, c in enumerate(URUTAN):
    d = rb[rb["konfigurasi"] == c]
    axes[0].bar(np.arange(len(d)) + (i - 2) * 0.16, d["mean"], 0.16, yerr=d["mcse"], color=WARNA[c], label=c, capsize=2)
axes[0].set_xticks(range(len(BENCHMARK)), [f"{nm}\nk = {BENCH_K[nm]}" for nm in BENCHMARK])
axes[0].set(ylabel="k recovery rate", ylim=(0, 1.08), title="Benchmark SIPU: proporsi replikasi yang menemukan k sebenarnya")
axes[0].legend(fontsize=8, ncol=5, loc="upper right")
db_ = hasil_bench.groupby(["skenario", "konfigurasi", "k"], observed=True).size().unstack(fill_value=0)
db_.index = [f"{s} | {c}".replace(" (Silhouette sweep)", "") for s, c in db_.index]
sns.heatmap(db_, annot=db_.astype(str).replace("0", ""), fmt="", cmap="Blues", cbar=False, ax=axes[1],
            yticklabels=True, annot_kws={"size": 8})
axes[1].set(title="Banyaknya replikasi menurut k yang ditemukan", xlabel="k ditemukan", ylabel="")
axes[1].tick_params(axis="y", labelsize=7)
plt.tight_layout()

# **Interpretasi.** Arah kesalahan k di benchmark berbeda menurut instance-nya:
#
# - **SIPU-S3, S4, dan S1 + outlier: k cenderung terlalu besar** (16–21), terutama pada SA. Dugaan saya, di data dengan banyak cluster yang saling menempel atau berbentuk lonjong (terlihat di plot EDA), Silhouette bisa dinaikkan sedikit dengan memecah satu cluster menjadi dua. SA, yang paling teliti mencari, paling sering melakukannya. Pada S1 + outlier, k tambahan berasal dari outlier yang dikelompokkan menjadi cluster sendiri.
# - **SIPU-Unbalance: k terlalu kecil secara ekstrem** (2). Plot EDA menjelaskan penyebabnya: tiga cluster padat berada di sisi kiri dan lima cluster jarang di sisi kanan, dipisahkan celah yang sangat lebar. Silhouette melihat dua "kelompok besar" ini sebagai pembagian terbaik.
# - Ini berbeda dari simulasi S2, di mana overlap membuat k **terlalu kecil**. Jadi overlap tidak selalu menggeser k ke arah yang sama; arahnya bergantung pada bentuk dan jumlah cluster.

# ==============================================================================
# Grafik k recovery rate benchmark.
# ==============================================================================
fig, ax = plt.subplots(figsize=(17, 4.5))
sns.boxplot(data=hasil_bench, x="skenario", y="ari", hue="konfigurasi", hue_order=URUTAN, palette=WARNA, ax=ax,
            fliersize=2, linewidth=.8)
ax.set(title="ARI per instance benchmark (30 replikasi)", xlabel="", ylabel="ARI")
ax.legend(fontsize=8, ncol=5, loc="lower left")
plt.tight_layout()

# **Interpretasi.** Pola ARI mengikuti tingkat overlap: tinggi di SIPU-S1 dan S2, turun di S3 (sekitar 0,71) dan S4 (sekitar 0,60). Di setiap instance, kotak-kotak antar-konfigurasi hampir bertumpuk, jadi perbedaan ketepatan partisi antar-konfigurasi kecil, meskipun k recovery-nya bisa berbeda cukup jauh. Unbalance muncul sebagai garis datar di 0,12 karena hampir semua replikasi menghasilkan partisi yang sama (k = 2). Di S1 + outlier, ARI tetap sekitar 0,99, artinya outlier tidak merusak pembagian 15 cluster aslinya. Yang terpengaruh hanya jumlah k.

# ==============================================================================
# Uji Friedman–Nemenyi pada benchmark SIPU.
# ==============================================================================
uji_b = []
meta_b = hasil_bench[hasil_bench["metode"] != "Klasik"]
for nm in BENCHMARK:
    for m in ["ari", "silhouette"]:
        r_ = friedman_nemenyi(meta_b[meta_b["skenario"] == nm].assign(konfigurasi=lambda d: d["konfigurasi"].astype(str)), m)
        pasangan = []
        if r_["nemenyi"] is not None and r_["p"] < 0.05:
            for a, b in combinations(r_["nemenyi"].index, 2):
                if r_["nemenyi"].loc[a, b] < 0.05:
                    pasangan.append(f"{a} vs {b} (p={r_['nemenyi'].loc[a, b]:.3f})")
        uji_b.append({"skenario": nm, "metrik": m.upper(),
                      "chi2 Friedman": None if np.isnan(r_["stat"]) else round(r_["stat"], 2),
                      "p-value": round(r_["p"], 4),
                      **{f"rank {c}": round(v, 2) for c, v in r_["mean_rank"].items()},
                      "CD Nemenyi": round(r_["cd"], 2) if r_["cd"] == r_["cd"] else None,
                      "pasangan berbeda nyata": "; ".join(pasangan) if pasangan else (r_["catatan"] or "-")})
tabel_uji_bench = pd.DataFrame(uji_b)
tabel_uji_bench.to_csv(f"{OUT_DIR}/uji_friedman_nemenyi_benchmark.csv", index=False)
tabel_uji_bench

# **Interpretasi uji Friedman–Nemenyi di benchmark:**
#
# - **ARI:** tidak berbeda nyata di SIPU-S1, S2, Unbalance, dan S1 + outlier. Berbeda nyata di **SIPU-S3** (GA-PAM lebih baik dari GA-KMeans, p = 0,017) dan **SIPU-S4** (GA-PAM lebih baik dari SA-KMeans, p = 0,004, dan dari SA-PAM, p = 0,026).
# - **Silhouette:** berbeda nyata di semua instance kecuali Unbalance. **SA-KMeans hampir selalu peringkat 1** (misalnya 1,10 di SIPU-S4), sedangkan GA-PAM paling rendah. Berbeda dengan data simulasi, di sini **GA dan SA berbeda nyata** pada basis K-Means (SIPU-S2: p = 0,006; S3: p = 0,035; S4: p < 0,001).
#
# Jadi di masalah yang lebih besar (k = 15, Kmax = 22), SA lebih baik dalam memaksimumkan Silhouette. Namun yang lebih tepat menemukan k dan partisi asli justru GA-PAM, yang Silhouette-nya paling rendah. Ini kembali menegaskan bahwa Silhouette tertinggi belum tentu berarti partisi yang paling benar.

# **Apakah pola di data simulasi juga muncul di benchmark?** Tabel ini memasangkan setiap faktor dengan skenario simulasi dan instance benchmark padanannya. Nilai yang ditampilkan adalah rata-rata keempat konfigurasi GA/SA.

# ==============================================================================
# Perbandingan pola data simulasi vs benchmark per faktor (overlap, tak seimbang, outlier).
# ==============================================================================
pasang = [("Baseline (terpisah)", "S1", "SIPU-S1"), ("Overlap tinggi", "S2", "SIPU-S4"),
          ("Tak seimbang", "S3", "SIPU-Unbalance"), ("Outlier", "S4", "SIPU-S1+outlier")]
gab = pd.concat([hasil, hasil_bench])
gab = gab[gab["metode"] != "Klasik"]
gab["skenario"] = gab["skenario"].astype(str)
banding = []
for faktor, s_sim, s_b in pasang:
    for jenis, s_ in [("Simulasi", s_sim), ("Benchmark", s_b)]:
        g = gab[gab["skenario"] == s_]
        kmeans_, pam_ = g[g["basis"] == "kmeans"], g[g["basis"] == "pam"]
        banding.append(dict(faktor=faktor, jenis=jenis, data=s_, k_benar=int(g["k_true"].iloc[0]),
                            k_recovery=round(g["k_benar"].mean(), 2),
                            arah_salah=("terlalu kecil" if (g["k"] < g["k_true"]).mean() > (g["k"] > g["k_true"]).mean() else "terlalu besar")
                                       if g["k_benar"].mean() < 1 else "-",
                            ARI=round(g["ari"].mean(), 3),
                            ARI_KMeans=round(kmeans_["ari"].mean(), 3), ARI_PAM=round(pam_["ari"].mean(), 3),
                            DB_KMeans=round(kmeans_["db"].mean(), 3), DB_PAM=round(pam_["db"].mean(), 3)))
tabel_banding = pd.DataFrame(banding)
tabel_banding.to_csv(f"{OUT_DIR}/simulasi_vs_benchmark.csv", index=False)

# Diagnostik seperti bagian 5.3: Silhouette temuan GA-KMeans vs Silhouette partisi asli (subsampel yang sama)
diag_b = []
for nm in [n for n, cfg in BENCHMARK.items() if cfg["out_frac"] == 0]:
    i = list(BENCHMARK).index(nm)
    g = hasil_bench[(hasil_bench["skenario"] == nm) & (hasil_bench["konfigurasi"] == "GA-KMeans")]
    for _, row in g.iterrows():
        Xb, yb = generate_benchmark(nm, SEED_AWAL + 500 + 100 * i + int(row["replikasi"]), BENCH_DATA)
        diag_b.append(dict(instance=nm, k_tepat=bool(row["k_benar"]), sil_temuan=row["objektif"], sil_asli=silhouette_score(Xb, yb)))
diag_b = pd.DataFrame(diag_b)
diag_b["temuan_lebih_tinggi"] = diag_b["sil_temuan"] >= diag_b["sil_asli"] - 1e-9
print("Silhouette temuan (GA-KMeans) vs Silhouette partisi asli di benchmark:")
display(diag_b.groupby(["instance", "k_tepat"]).agg(jumlah_replikasi=("sil_temuan", "size"), sil_temuan=("sil_temuan", "mean"),
                                                   sil_partisi_asli=("sil_asli", "mean"),
                                                   persen_temuan_lebih_tinggi=("temuan_lebih_tinggi", lambda v: 100 * v.mean())).round(3))
tabel_banding

# **Interpretasi perbandingan simulasi dan benchmark:**
#
# - **Pola utama terkonfirmasi.** Diagnostik di atas menunjukkan 100% replikasi benchmark (tanpa outlier) punya Silhouette temuan ≥ Silhouette partisi asli, termasuk di SIPU-S4 (0,486 vs 0,320) dan Unbalance (0,879 vs 0,858). Kesimpulan dari data simulasi berlaku juga untuk data benchmark dari literatur.
# - **Baseline:** SIPU-S1 lebih mudah daripada simulasi S1 (k recovery 0,99 vs 0,73), karena cluster di SIPU-S1 tersebar merata, sedangkan pusat acak di simulasi kadang menghasilkan dua cluster yang berdekatan.
# - **Overlap tinggi:** tingkat kesulitannya setara (k recovery sekitar 0,22–0,23), tetapi arah kesalahannya berlawanan: simulasi terlalu kecil, SIPU terlalu besar.
# - **Tak seimbang:** sama-sama terlalu kecil, tetapi Unbalance jauh lebih ekstrem (0,01 vs 0,50) karena rasio ukurannya 20 (vs 4,9) dan strukturnya bertingkat.
# - **Outlier:** sama-sama terlalu besar, karena outlier membentuk cluster tambahan. DB basis PAM lebih kecil di simulasi (0,761 vs 0,806); di benchmark keduanya setara. Yang konsisten di kedua sumber data adalah **k recovery GA-PAM selalu yang tertinggi**.

# ### 5.9 Hasil data nyata Wine
#
# Ringkasan 30 kali jalan pada Wine, untuk versi dengan dan tanpa z-score (k sebenarnya = 3 kultivar):

# ==============================================================================
# Hasil data nyata Wine: urutan kategori konfigurasi.
# ==============================================================================
hasil_wine["konfigurasi"] = pd.Categorical(hasil_wine["konfigurasi"], URUTAN, ordered=True)
hasil_wine = hasil_wine.sort_values(["skenario", "konfigurasi"])
ringkas_tabel(hasil_wine)

# **Pengaruh standarisasi pada pembanding klasik.** Untuk melihat langsung pengaruh keputusan z-score di bagian 1.7, saya bandingkan Silhouette sweep klasik (K-Means untuk k = 2 sampai Kmax) **tanpa** dan **dengan** z-score:

# ==============================================================================
# Pengaruh standarisasi pada pembanding klasik untuk Wine.
# ==============================================================================
banding = []
for nama, data in [("Tanpa z-score", wine_X.values), ("Dengan z-score", wine_Z)]:
    cl = classic_k(data, Kmax_wine, seed=0)
    lab = KMeans(cl["k_silhouette"], n_init=10, random_state=0).fit_predict(data)
    banding.append(dict(data=nama, k_terpilih=cl["k_silhouette"],
                        silhouette=round(max(cl["silhouette"]), 3),
                        ARI=round(adjusted_rand_score(wine_y, lab), 3) if wine_y is not None else np.nan))
pd.DataFrame(banding)

# **Interpretasi.** Tanpa z-score, Silhouette sweep memilih **k = 2 dengan Silhouette 0,657**. Angka ini terlihat "bagus", tapi ARI-nya hanya **0,369**. Penyebabnya, prolin (simpangan baku ≈ 315) mendominasi jarak, jadi data pada dasarnya hanya dibelah berdasarkan prolin. Setelah z-score, k yang terpilih menjadi **3**, sesuai jumlah kultivar, dengan **ARI 0,897**.
#
# Pelajaran pentingnya: **Silhouette yang tinggi belum tentu berarti cluster-nya bermakna.** Pada data nyata dengan skala berbeda, standarisasi wajib dilakukan. Karena itu di aplikasi web opsi z-score aktif secara bawaan untuk data unggahan.

# ==============================================================================
# Ringkasan k, ARI, Silhouette, DB per konfigurasi untuk Wine (z-score).
# ==============================================================================
wz = hasil_wine[hasil_wine["skenario"] == "Wine (z-score)"]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
dk = wz.groupby(["konfigurasi", "k"], observed=True).size().unstack(fill_value=0)
dk.plot(kind="bar", stacked=True, ax=axes[0], colormap="viridis", width=.7)
axes[0].set(title="Wine (z-score): k yang ditemukan dalam 30 jalan", xlabel="", ylabel="jumlah jalan")
axes[0].tick_params(axis="x", rotation=20); axes[0].legend(title="k", fontsize=8)

cl_wine = classic_k(wine_Z, Kmax_wine, seed=0, with_gap=True, B=10)
axes[1].plot(cl_wine["ks"], cl_wine["silhouette"], "o-", label="Silhouette")
ax2 = axes[1].twinx(); ax2.plot(cl_wine["ks"], cl_wine["inertia"], "s--", color="gray", label="SSE (Elbow)")
axes[1].set(title=f"Pembanding klasik: Silhouette k={cl_wine['k_silhouette']}, Elbow k={cl_wine['k_elbow']}, Gap k={cl_wine['k_gap']}",
            xlabel="k", ylabel="Silhouette"); ax2.set_ylabel("SSE"); ax2.grid(False)

kw = pd.DataFrame(kurva_wine)
for c in URUTAN[:4]:
    g = kw[(kw["skenario"] == "Wine (z-score)") & (kw["konfigurasi"] == c)]
    axes[2].plot(x_eval, np.mean(np.vstack(g["best"]), 0), color=WARNA[c], label=c, lw=2)
axes[2].set(title="Wine (z-score): kurva konvergensi rata-rata", xlabel="jumlah evaluasi", ylabel="Silhouette terbaik")
axes[2].legend(fontsize=8)
plt.tight_layout()

# Untuk melihat cluster yang dihasilkan dari sisi kultivar, saya ambil jalan dengan **Silhouette tertinggi** dari semua konfigurasi (dengan z-score), lalu saya silangkan dengan kultivar aslinya:

# ==============================================================================
# Tabel silang jalan terbaik vs kultivar (melihat cluster mini) dan plot PCA.
# ==============================================================================
kwz = kw[kw["skenario"] == "Wine (z-score)"].reset_index(drop=True)
idx_best = int(np.argmax([c["best"][-1] for c in kwz.to_dict("records")]))
terbaik_w = kwz.iloc[idx_best]
lab_w = np.array(terbaik_w["labels"])
print(f"Jalan terbaik: {terbaik_w['konfigurasi']} (replikasi {terbaik_w['replikasi']}), "
      f"k = {len(set(lab_w))}, Silhouette = {terbaik_w['best'][-1]:.3f}")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
Zw = PCA(2).fit_transform(wine_Z)
axes[0].scatter(Zw[:, 0], Zw[:, 1], c=lab_w, cmap="tab10", s=18); axes[0].set_title("Cluster hasil (PCA 2D)")
if wine_y is not None:
    axes[1].scatter(Zw[:, 0], Zw[:, 1], c=wine_y, cmap="Set1", s=18); axes[1].set_title("Kultivar asli (PCA 2D)")
for a in axes: a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
pd.crosstab(pd.Series(lab_w, name="cluster"), pd.Series(wine_y + 1, name="kultivar")) if wine_y is not None else None

# **Interpretasi data Wine:**
#
# - **Tanpa z-score:** semua konfigurasi di semua 30 jalan memberi **k = 2** dengan ARI 0,36. Hasil ini sama dengan perbandingan Silhouette sweep di atas dan menegaskan bahwa standarisasi wajib dilakukan.
# - **Dengan z-score:** pembanding klasik selalu memilih **k = 3** (ARI 0,898). Elbow dan Gap memberi k = 4. Basis K-Means (GA dan SA) justru lebih sering menemukan **k = 5**, dan Silhouette-nya (≈ 0,295) **lebih tinggi** daripada Silhouette sweep klasik (0,285). Basis PAM menemukan k = 3–4. GA-PAM yang paling sering tepat (12 dari 30 jalan).
# - **Kenapa k = 5?** Tabel silang jalan terbaik menunjukkan **3 cluster besar yang hampir persis sama dengan 3 kultivar** (58, 61, dan 51 anggota), ditambah **2 cluster mini yang masing-masing hanya berisi 4 titik**. Titik-titik ini berada di perbatasan antar-kultivar. Dengan memisahkan titik ambigu ke cluster mini, rata-rata Silhouette titik lainnya naik. Jadi lagi-lagi algoritmanya berhasil memaksimumkan Silhouette, tetapi Silhouette "dicurangi" oleh cluster kecil. Karena itu ARI-nya tetap tinggi (0,88).
#
# Implikasinya untuk pengguna: pada data nyata, k dari GA/SA sebaiknya dibaca bersama **ukuran tiap cluster**. Kalau ada cluster yang sangat kecil, kemungkinan besar itu titik-titik perbatasan, bukan kelompok baru.

# ### 5.10 Waktu komputasi

# ==============================================================================
# Waktu komputasi per konfigurasi dan data.
# ==============================================================================
semua = pd.concat([hasil, hasil_wine, hasil_bench])
semua = semua[semua["metode"] != "Klasik"]
semua["konfigurasi"] = semua["konfigurasi"].astype(str)
semua.pivot_table(index="skenario", columns="konfigurasi", values="waktu_detik", aggfunc="mean").round(2)

# **Interpretasi.** Pada data simulasi dan Wine, satu jalan (3.000 evaluasi) butuh **kurang dari 1,1 detik**. Pada benchmark (n = 500) sekitar 2–3 detik, dan paling lama sekitar 7 detik untuk basis PAM pada Unbalance (n = 1.000), karena biaya Silhouette dan pembaruan medoid tumbuh sebanding n². GA-KMeans hampir selalu yang tercepat. Basis PAM sedikit lebih lambat karena memperbarui medoid butuh jarak antar-anggota setiap cluster, dan SA sedikit lebih lambat dari GA karena overhead Python per iterasi. Angka waktu ini bergantung pada mesin dan beban CPU saat dijalankan, jadi yang penting adalah perbandingannya, bukan nilai mutlaknya. Karena GA sudah konvergen dalam sekitar 200 evaluasi (bagian 5.5), waktu efektifnya bisa jauh lebih singkat.

# ### 5.11 Analisis variasi parameter GA dan SA
#
# Sampai bagian ini, parameter GA dan SA dibuat tetap (nilai bawaan rancangan). Pertanyaannya: **seberapa sensitif hasil terhadap pilihan parameter itu?** Untuk menjawabnya, saya ubah **satu parameter dalam satu waktu**, sedangkan parameter lainnya tetap di nilai bawaan:
#
# | Metode | Parameter | Nilai yang dicoba (bawaan dicetak tebal) |
# |---|---|---|
# | GA | ukuran populasi | 20, **50**, 100 |
# | GA | peluang crossover (pc) | 0,6, **0,8**, 1,0 |
# | GA | peluang mutasi (pm) | 0,05, **0,1**, 0,3 |
# | SA | suhu awal (T₀) | 0,1, **1**, 10 |
# | SA | laju pendinginan (α) | 0,90, **0,95**, 0,99 |
# | SA | iterasi per suhu | 10, **20**, 50 |
# | GA dan SA | anggaran evaluasi (*stopping criteria*) | 500, 1.000, **3.000** |
#
# **Rancangan:**
# - Data: simulasi **S2** (k = 4, tumpang tindih) dan benchmark **SIPU-S3** (k = 15, overlap tinggi). Keduanya dipilih karena di data yang mudah semua parameter akan memberi hasil yang sama, sehingga pengaruh parameter tidak terlihat.
# - Basis pusat: **K-Means** saja, karena yang diuji adalah perilaku algoritma pencarian.
# - **20 replikasi** per nilai parameter. Dalam satu replikasi, semua nilai parameter memakai data, k awal, dan solusi awal yang sama, jadi perbedaannya murni karena parameter.
# - Ukuran yang dicatat: Silhouette akhir, k recovery rate, ARI, dan **jumlah evaluasi sampai 99% kenaikan akhir tercapai** (kecepatan konvergensi).

# ==============================================================================
# LANGKAH 5.11 Analisis variasi parameter: satu parameter diubah, lainnya tetap (S2 dan SIPU-S3, R_PARAM replikasi).
# ==============================================================================
PARAM_BAWAAN = {"GA": dict(pop_size=50, pc=0.8, pm=0.1), "SA": dict(T0=1.0, cooling=0.95, iter_per_T=20)}
VARIASI = [("GA", "pop_size", [20, 50, 100]), ("GA", "pc", [0.6, 0.8, 1.0]), ("GA", "pm", [0.05, 0.1, 0.3]),
           ("SA", "T0", [0.1, 1.0, 10.0]), ("SA", "cooling", [0.90, 0.95, 0.99]), ("SA", "iter_per_T", [10, 20, 50]),
           ("GA", "budget", [500, 1000, 3000]), ("SA", "budget", [500, 1000, 3000])]
R_PARAM = 2 if MODE_CEPAT else 20     # replikasi per nilai parameter


def data_param(nama, r):
    if nama == "S2":
        X, y, _ = generate_scenario("S2", SEED_AWAL + 100 * list(SCENARIOS).index("S2") + r)
        return X, y, K_TRUE
    X, y = generate_benchmark(nama, SEED_AWAL + 500 + 100 * list(BENCHMARK).index(nama) + r, BENCH_DATA)
    return X, y, BENCH_K[nama]


def eval_99(hist):
    h = np.asarray(hist)
    target = h[0] + 0.99 * (h[-1] - h[0])
    return int(np.argmax(h >= target - 1e-12)) + 1


def satu_param(nama, r):
    X, y, k_true = data_param(nama, r)
    prob = Problem(X)
    seed = SEED_AWAL + 7000 + r
    k0 = int(np.random.default_rng(seed).integers(2, prob.Kmax + 1))
    init = make_initial(prob, k0, "kmeans++", "kmeans", np.random.default_rng(seed + 10_000))
    rows = []
    for algo, param, nilai_list in VARIASI:
        for nilai in nilai_list:
            kw = dict(PARAM_BAWAAN[algo])
            budget = BUDGET
            if param == "budget":
                budget = int(nilai)
            else:
                kw[param] = nilai
            rng = np.random.default_rng([seed, 1 if algo == "GA" else 2])
            if algo == "GA":
                ev, _ = run_ga(prob, "kmeans", init.copy(), rng, "kmeans++", budget, **kw)
            else:
                ev, _ = run_sa(prob, "kmeans", init.copy(), rng, budget, **kw)
            lab = ev.best.labels
            rows.append(dict(data=nama, replikasi=r, metode=algo, parameter=param, nilai=nilai,
                             bawaan=(budget == BUDGET and all(kw[p] == PARAM_BAWAAN[algo][p] for p in kw)),
                             k=ev.best.k, k_benar=int(ev.best.k == k_true), silhouette=float(ev.best_fit),
                             ari=float(adjusted_rand_score(y[y >= 0], lab[y >= 0])),
                             eval_99=eval_99(ev.hist_best), n_evaluasi=ev.n_eval))
    return rows


t0 = time.time()
kel_param = Parallel(n_jobs=N_JOBS)(delayed(satu_param)(nm, r) for nm in ["S2", "SIPU-S3"] for r in range(R_PARAM))
hasil_param = pd.DataFrame([row for rows in kel_param for row in rows])
hasil_param.to_csv(f"{OUT_DIR}/hasil_variasi_parameter.csv", index=False)
print(f"Analisis parameter selesai dalam {(time.time()-t0)/60:.1f} menit; {len(hasil_param)} jalan")

# ==============================================================================
# Ringkasan hasil variasi parameter + uji Friedman per parameter.
# ==============================================================================
def ringkas_param(df):
    g = df.groupby(["data", "metode", "parameter", "nilai"], sort=False)
    t = g.agg(k_recovery=("k_benar", "mean"), silhouette=("silhouette", "mean"), sil_mcse=("silhouette", mcse_mean),
              ARI=("ari", "mean"), eval_99=("eval_99", "median")).reset_index()
    t["k_recovery"] = t["k_recovery"].round(2)
    for c in ["silhouette", "sil_mcse", "ARI"]:
        t[c] = t[c].round(3)
    t["eval_99"] = t["eval_99"].astype(int)
    return t

tabel_param = ringkas_param(hasil_param)
tabel_param.to_csv(f"{OUT_DIR}/tabel_variasi_parameter.csv", index=False)
tabel_param.pivot_table(index=["metode", "parameter", "nilai"], columns="data",
                        values=["k_recovery", "silhouette", "ARI", "eval_99"])

# **Interpretasi.** Di **S2**, semua nilai parameter memberi Silhouette akhir yang praktis sama (0,374–0,375), dan k recovery tetap rendah (0,20–0,25). Artinya, pada data yang clusternya tumpang tindih, mengubah parameter GA/SA tidak bisa memperbaiki k yang meleset, karena masalahnya ada di Silhouette (bagian 5.3), bukan di pencarian.
#
# Di **SIPU-S3** (k = 15), parameter mulai berpengaruh. GA dengan pc = 1,0 memberi Silhouette terendah (0,488) dan k recovery 0,40, sedangkan pc = 0,6 memberi 0,494 dan 0,55. Yang paling berpengaruh adalah anggaran evaluasi: GA dengan 500 evaluasi hanya mencapai k recovery 0,10 (Silhouette 0,484), lalu naik ke 0,40 dengan 1.000 evaluasi dan 0,50 dengan 3.000 evaluasi.
#
# Catatan MCSE: dengan 20 replikasi, MCSE k recovery sekitar ±0,11, jadi selisih kecil antar-nilai parameter belum bisa dibaca sebagai beda nyata. Untuk itu dipakai uji Friedman di bawah.

# ==============================================================================
# Tabel pengaruh parameter.
# ==============================================================================
urutan_param = [("GA", "pop_size", "GA: ukuran populasi"), ("GA", "pc", "GA: peluang crossover"),
                ("GA", "pm", "GA: peluang mutasi"), ("SA", "T0", "SA: suhu awal T0"),
                ("SA", "cooling", "SA: laju pendinginan"), ("SA", "iter_per_T", "SA: iterasi per suhu"),
                ("GA", "budget", "GA: anggaran evaluasi"), ("SA", "budget", "SA: anggaran evaluasi")]
fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
for ax, (algo, param, judul) in zip(axes.ravel(), urutan_param):
    for nama, warna in [("S2", "#1f5f8b"), ("SIPU-S3", "#b23a48")]:
        d = tabel_param[(tabel_param["metode"] == algo) & (tabel_param["parameter"] == param) & (tabel_param["data"] == nama)]
        xs = np.arange(len(d))
        ax.plot(xs, d["k_recovery"], "o-", color=warna, lw=2, label=f"{nama}: k recovery")
        ax.plot(xs, d["ARI"], "s--", color=warna, lw=1.4, alpha=.7, label=f"{nama}: ARI")
        ax.set_xticks(xs, [f"{v:g}" for v in d["nilai"]])
    ax.set(title=judul, ylim=(0, 1.02))
axes[0, 0].legend(fontsize=8, loc="lower left")
plt.tight_layout()

# **Interpretasi.** Garis-garis yang hampir datar menunjukkan bahwa hasil **tidak sensitif** terhadap sebagian besar parameter. Hanya ada dua pola yang jelas:
# 1. Pada SIPU-S3, k recovery GA naik tajam seiring bertambahnya anggaran evaluasi (dari 0,10 ke 0,50), sedangkan SA sudah cukup baik sejak 500 evaluasi (0,45).
# 2. Peluang crossover yang terlalu tinggi (pc = 1,0) menurunkan k recovery GA di SIPU-S3.
#
# ARI hampir tidak berubah di semua panel (S2 sekitar 0,59–0,63; SIPU-S3 sekitar 0,69–0,72).

# ==============================================================================
# Grafik pengaruh parameter (k recovery rate, ARI, eval99).
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
for ax, nama in zip(axes, ["S2", "SIPU-S3"]):
    d = tabel_param[(tabel_param["data"] == nama) & (tabel_param["parameter"] != "budget")]
    label = [f"{m} {p}={v:g}" for m, p, v in zip(d["metode"], d["parameter"], d["nilai"])]
    warna = ["#1f5f8b" if m == "GA" else "#b23a48" for m in d["metode"]]
    ax.barh(range(len(d)), d["eval_99"], color=warna)
    ax.set_yticks(range(len(d)), label, fontsize=8); ax.invert_yaxis()
    ax.set(title=f"{nama}: median evaluasi sampai 99% kenaikan akhir", xlabel="jumlah evaluasi")
plt.tight_layout()

# uji Friedman per parameter (blok = replikasi): apakah nilai parameter berpengaruh pada Silhouette akhir?
uji_p = []
for (nama, algo, param), g in hasil_param.groupby(["data", "metode", "parameter"], sort=False):
    wide = g.pivot_table(index="replikasi", columns="nilai", values="silhouette")
    if np.allclose(wide.values, wide.values[:, [0]]):
        uji_p.append(dict(data=nama, metode=algo, parameter=param, chi2=None, p_value=1.0)); continue
    st_, p_ = friedmanchisquare(*[wide[c].values for c in wide.columns])
    uji_p.append(dict(data=nama, metode=algo, parameter=param, chi2=round(st_, 2), p_value=round(p_, 4)))
tabel_uji_param = pd.DataFrame(uji_p)
tabel_uji_param["berpengaruh (α=0,05)"] = np.where(tabel_uji_param["p_value"] < 0.05, "ya", "tidak")
tabel_uji_param

# **Interpretasi kecepatan konvergensi dan uji Friedman:**
#
# - **Konvergensi.** Di S2 kedua algoritma konvergen dalam kurang dari 140 evaluasi untuk semua nilai parameter. Di SIPU-S3 kebutuhannya jauh lebih besar: GA 661–2.113 evaluasi dan SA 489–1.022 evaluasi. Jadi pada masalah dengan banyak cluster, **SA justru konvergen lebih cepat daripada GA**, kebalikan dari temuan di data simulasi k = 4 (bagian 5.5).
# - Populasi kecil (20) dan pendinginan cepat (α = 0,90) mempercepat konvergensi, tetapi tidak meningkatkan k recovery.
# - GA dengan pc = 1,0 paling lambat (2.113 evaluasi). Dugaan saya, karena semua anak dibentuk lewat crossover tanpa ada salinan induk, solusi-solusi bagus di populasi lebih cepat "terpecah", sehingga pencarian menjadi lebih acak.
# - **Uji Friedman (blok = replikasi).** Anggaran evaluasi berpengaruh nyata terhadap Silhouette akhir di kedua data dan kedua algoritma (p < 0,001), dan pc berpengaruh nyata pada GA di SIPU-S3 (p < 0,001). Parameter lain, termasuk semua parameter SA, tidak berpengaruh nyata (p > 0,05).
#
# Kesimpulannya, **SA lebih robust terhadap pilihan parameternya**, sedangkan GA butuh pc yang tidak terlalu tinggi dan anggaran evaluasi yang cukup. Anggaran 3.000 evaluasi terbukti tepat: di SIPU-S3, median evaluasi sampai 99% kenaikan akhir untuk GA bawaan adalah 1.361, sehingga anggaran 1.000 belum cukup.

# ---
# ## Kesimpulan
#
# Kesimpulan ini disusun dari tiga sumber data: **data simulasi** (faktor dikontrol satu per satu), **benchmark SIPU** (dataset uji standar dari literatur), dan **data nyata Wine**.
#
# **1. Yang membatasi ketepatan k adalah Silhouette sebagai fungsi objektif, bukan algoritma pencariannya.** Di 100% replikasi simulasi S1–S3 **dan** di 100% replikasi semua instance SIPU tanpa outlier, Silhouette partisi temuan ≥ Silhouette partisi aslinya. Bahkan pada replikasi yang k-nya meleset, algoritma tetap sudah menemukan partisi yang menurut Silhouette "lebih bagus" daripada kebenarannya. Arah kesalahannya mengikuti karakter data:
#
# | Karakter data | Simulasi (k = 4) | Benchmark SIPU | Arah kesalahan k |
# |---|---|---|---|
# | Terpisah | S1: 0,73 | S1: 0,97–1,00 | kadang terlalu kecil |
# | Overlap tinggi | S2: 0,23 | S3: 0,37–0,67; S4: 0,03–0,43 | simulasi terlalu kecil; SIPU terlalu besar |
# | Tak seimbang | S3: 0,50 | Unbalance: 0,00–0,03 (k = 2 hampir selalu) | terlalu kecil |
# | Outlier | S4: 0,23–0,30 | S1 + outlier: 0,33–0,80 | terlalu besar (outlier jadi cluster sendiri) |
#
# Penurunan kinerja dari SIPU-S1 ke SIPU-S4 sejalan dengan temuan Fränti & Sieranoja (2018) bahwa **overlap adalah faktor yang paling menentukan**. Kasus Unbalance menunjukkan kelemahan Silhouette yang paling jelas: kalau beberapa kelompok cluster terpisah jauh satu sama lain (struktur bertingkat), Silhouette memilih "kelompok besar"-nya (k = 2), bukan cluster-cluster di dalamnya.
#
# **2. GA vs SA: setara di data kecil, berbeda di masalah yang lebih besar.** Di simulasi (k = 4) GA dan SA tidak pernah berbeda nyata, dan GA konvergen jauh lebih cepat (60–181 vs 242–818 evaluasi). Di benchmark (k = 15, Kmax = 22), **SA-KMeans mencapai Silhouette tertinggi secara signifikan** (peringkat 1,10–2,00), tetapi k recovery-nya justru jauh lebih buruk (SIPU-S4: SA-KMeans 0,07 vs GA-KMeans 0,33). Artinya, makin baik algoritma memaksimumkan Silhouette, makin terlihat bias Silhouette terhadap k yang keliru. Selisih Silhouette-nya sendiri sangat kecil (sekitar 0,004).
#
# **3. K-Means vs K-Medoids (PAM): PAM lebih unggul untuk outlier dan overlap tinggi.** Di data simulasi keunggulan PAM masih dalam MCSE, tetapi benchmark memperjelasnya:
# - **Outlier:** GA-PAM punya k recovery tertinggi, baik di simulasi S4 (0,30) maupun di SIPU-S1 + outlier (0,80, vs GA-KMeans 0,60 dan SA 0,33). Arahnya konsisten di kedua sumber data.
# - **Overlap tinggi:** GA-PAM memberi k recovery tertinggi di SIPU-S3 (0,67) dan SIPU-S4 (0,43), dan ARI-nya lebih baik secara signifikan (SIPU-S3: vs GA-KMeans, p = 0,017; SIPU-S4: vs SA-KMeans, p = 0,004).
# - Ini sesuai teori: medoid harus berupa titik data asli, sehingga pusat cluster tidak mudah "tertarik" ke outlier atau ke daerah perbatasan. Harganya adalah Silhouette yang sedikit lebih rendah daripada basis K-Means.
#
# **4. Pengaruh variasi parameter (bagian 5.11).** Pada simulasi S2 tidak ada parameter GA/SA yang berpengaruh nyata selain anggaran evaluasi, dan k recovery tetap 0,20–0,25 apa pun parameternya. Ini menegaskan bahwa batasnya ada di Silhouette. Pada SIPU-S3, anggaran evaluasi dan pc (GA) berpengaruh nyata: GA dengan 500 evaluasi hanya mencapai k recovery 0,10 (vs 0,50 dengan 3.000), dan pc = 1,0 lebih buruk daripada pc = 0,6. Semua parameter SA tidak berpengaruh nyata, jadi **SA lebih robust terhadap pilihan parameter**.
#
# **5. Data nyata Wine:** z-score wajib (rasio skala 2.530; tanpa z-score ARI 0,36, dengan z-score 0,82–0,90). Basis K-Means cenderung membuat cluster mini dari titik-titik perbatasan (k = 5), sedangkan GA-PAM paling sering tepat di antara konfigurasi GA/SA (k = 3 pada 12 dari 30 jalan; k yang paling sering ditemukannya adalah 4).
#
# **Rekomendasi konfigurasi menurut karakter data:**
#
# | Karakter data | Rekomendasi | Dasar |
# |---|---|---|
# | Cluster terpisah jelas | **GA-KMeans** | Semua konfigurasi setara (SIPU-S1/S2: k recovery ≈ 1); GA-KMeans paling cepat |
# | Overlap tinggi / banyak cluster | **GA-PAM** | k recovery dan ARI terbaik di SIPU-S3 dan SIPU-S4 |
# | Ada outlier | **GA-PAM** | k recovery tertinggi di simulasi S4 dan SIPU-S1 + outlier |
# | Ketidakseimbangan ekstrem / struktur bertingkat | **Tidak ada yang berhasil dengan Silhouette**; bandingkan dengan Elbow/Gap dan lihat plot datanya | Unbalance: semua konfigurasi memilih k = 2 |
# | Data nyata dengan skala berbeda | **z-score + GA-PAM**, lalu periksa ukuran cluster | k recovery tertinggi di antara GA/SA pada Wine (0,40); basis K-Means membuat cluster mini |
#
# **Keterbatasan:** (a) data benchmark dianalisis pada subsampel bertingkat (n = 500 atau 1.000), bukan data penuh; (b) semua data numerik, sedangkan data nominal/ordinal memerlukan jarak lain (misalnya Gower) dan berada di luar cakupan; (c) R = 30 membuat MCSE k recovery sekitar ±0,09; (d) analisis variasi parameter hanya memakai basis K-Means, dua data, dan 20 replikasi, serta mengubah satu parameter dalam satu waktu sehingga interaksi antar-parameter tidak diuji.
#
# **Saran pengembangan:** (a) tambahkan batas **ukuran cluster minimum** supaya Silhouette tidak bisa dinaikkan dengan cluster mini; (b) coba fungsi objektif lain atau gabungan beberapa indeks validitas, terutama untuk data dengan struktur bertingkat seperti Unbalance; (c) uji jarak Gower pada PAM untuk data campuran; (d) tambah replikasi supaya perbedaan kecil antar-konfigurasi bisa diuji lebih tegas.

# ---
# ## Ekspor ringkasan hasil
#
# Ringkasan hasil simulasi, benchmark, dan Wine disimpan ke `hasil/ringkasan_dashboard.json` (rata-rata, MCSE, sebaran k, dan kurva konvergensi setiap konfigurasi). File ini dipakai untuk membuat grafik di laporan dan slide presentasi. Aplikasi web ClusterEvolve (`docs/`) tidak membutuhkan file ini, karena aplikasi langsung menjalankan model pada data pengguna.
#

# ==============================================================================
# Menyimpan ringkasan hasil ke JSON (untuk grafik laporan dan presentasi).
# ==============================================================================
def agregat(df, kv_):
    df = df.copy(); df["konfigurasi"] = df["konfigurasi"].astype(str)
    out = {}
    for s, g in df.groupby("skenario", sort=False):
        conf = {}
        for c, h in g.groupby("konfigurasi"):
            d = {"n": len(h), "k_hist": {str(int(k)): int(v) for k, v in h["k"].value_counts().items()}}
            for m in ["k_benar", "ari", "nmi", "silhouette", "db", "ch", "waktu_detik", "sil_init_shared", "k_init_shared", "objektif"]:
                if m in h and h[m].notna().any():
                    d[m] = {"mean": float(h[m].mean()), "mcse": float(mcse_mean(h[m].dropna())) if h[m].notna().sum() > 1 else 0.0,
                            "values": [None if pd.isna(v) else float(v) for v in h[m]]}
            kc = [c_ for c_ in kv_ if c_["skenario"] == s and c_["konfigurasi"] == c]
            if kc:
                d["kurva_best"] = np.mean([c_["best"] for c_ in kc], 0).round(4).tolist()
                d["kurva_k"] = np.mean([c_["k_best"] for c_ in kc], 0).round(3).tolist()
            conf[c] = d
        out[s] = conf
    return out

ekspor = {"meta": {"R": R, "budget": BUDGET, "k_true": K_TRUE, "n": N_OBS, "p": P_DIM,
                   "skenario": {s: {**v} for s, v in SCENARIOS.items()},
                   "benchmark": {nm: {**cfg, "k": BENCH_K[nm]} for nm, cfg in BENCHMARK.items()},
                   "k_true_per": {**{s: K_TRUE for s in SCENARIOS}, **BENCH_K, "Wine (z-score)": 3, "Wine (tanpa z-score)": 3},
                   "wine_sumber": wine_sumber, "wine_label": wine_label_info},
          "simulasi": agregat(hasil, kurva), "wine": agregat(hasil_wine, kurva_wine),
          "benchmark": agregat(hasil_bench, kurva_bench),
          "uji": tabel_uji.where(tabel_uji.notna(), None).to_dict("records"),
          "uji_benchmark": tabel_uji_bench.where(tabel_uji_bench.notna(), None).to_dict("records"),
          "eda": tabel_eda.where(tabel_eda.notna(), None).to_dict("records"),
          "wine_klasik": {k: v for k, v in cl_wine.items()}}
with open(f"{OUT_DIR}/ringkasan_dashboard.json", "w") as f:
    json.dump(ekspor, f)
print("Tersimpan:", sorted(os.listdir(OUT_DIR)))

# ---
# ## Referensi (APA edisi ke-7)
#
# Aarts, E., & Korst, J. (1989). *Simulated annealing and Boltzmann machines: A stochastic approach to combinatorial optimization and neural computing*. Wiley.
#
# Aeberhard, S., & Forina, M. (1991). *Wine* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PC7J
#
# Aloise, D., Deshpande, A., Hansen, P., & Popat, P. (2009). NP-hardness of Euclidean sum-of-squares clustering. *Machine Learning, 75*(2), 245–248. https://doi.org/10.1007/s10994-009-5103-0
#
# Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. In *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms* (pp. 1027–1035). Society for Industrial and Applied Mathematics.
#
# Bandyopadhyay, S., & Maulik, U. (2002). Genetic clustering for automatic evolution of clusters and application to image classification. *Pattern Recognition, 35*(6), 1197–1208. https://doi.org/10.1016/S0031-3203(01)00108-X
#
# Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics, 3*(1), 1–27. https://doi.org/10.1080/03610927408827101
#
# Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-1*(2), 224–227. https://doi.org/10.1109/TPAMI.1979.4766909
#
# Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*, 1–30.
#
# Eiben, A. E., & Smith, J. E. (2015). *Introduction to evolutionary computing* (2nd ed.). Springer. https://doi.org/10.1007/978-3-662-44874-8
#
# Everitt, B. S., Landau, S., Leese, M., & Stahl, D. (2011). *Cluster analysis* (5th ed.). Wiley. https://doi.org/10.1002/9780470977811
#
# Fritz, H., García-Escudero, L. A., & Mayo-Iscar, A. (2012). tclust: An R package for a trimming approach to cluster analysis. *Journal of Statistical Software, 47*(12), 1–26. https://doi.org/10.18637/jss.v047.i12
#
# Fränti, P., & Sieranoja, S. (2018). K-means properties on six clustering benchmark datasets. *Applied Intelligence, 48*(12), 4743–4759. https://doi.org/10.1007/s10489-018-1238-7
#
# Fränti, P., & Virmajoki, O. (2006). Iterative shrinking method for clustering problems. *Pattern Recognition, 39*(5), 761–775. https://doi.org/10.1016/j.patcog.2005.09.012
#
# Gagolewski, M. (2022). A framework for benchmarking clustering algorithms. *SoftwareX, 20*, 101270. https://doi.org/10.1016/j.softx.2022.101270
#
# Goldberg, D. E. (1989). *Genetic algorithms in search, optimization, and machine learning*. Addison-Wesley.
#
# Holland, J. H. (1975). *Adaptation in natural and artificial systems*. University of Michigan Press.
#
# Hopkins, B., & Skellam, J. G. (1954). A new method for determining the type of distribution of plant individuals. *Annals of Botany, 18*(2), 213–227. https://doi.org/10.1093/oxfordjournals.aob.a083391
#
# Hruschka, E. R., Campello, R. J. G. B., Freitas, A. A., & de Carvalho, A. C. P. L. F. (2009). A survey of evolutionary algorithms for clustering. *IEEE Transactions on Systems, Man, and Cybernetics, Part C, 39*(2), 133–155. https://doi.org/10.1109/TSMCC.2008.2007252
#
# Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*(1), 193–218. https://doi.org/10.1007/BF01908075
#
# Jain, A. K. (2010). Data clustering: 50 years beyond K-means. *Pattern Recognition Letters, 31*(8), 651–666. https://doi.org/10.1016/j.patrec.2009.09.011
#
# Johnson, R. A., & Wichern, D. W. (2007). *Applied multivariate statistical analysis* (6th ed.). Pearson Prentice Hall.
#
# Kaufman, L., & Rousseeuw, P. J. (1990). *Finding groups in data: An introduction to cluster analysis*. Wiley. https://doi.org/10.1002/9780470316801
#
# Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science, 220*(4598), 671–680. https://doi.org/10.1126/science.220.4598.671
#
# Lawson, R. G., & Jurs, P. C. (1990). New index for clustering tendency and its application to chemical problems. *Journal of Chemical Information and Computer Sciences, 30*(1), 36–41. https://doi.org/10.1021/ci00065a010
#
# MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. In *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 281–297). University of California Press.
#
# Maitra, R., & Melnykov, V. (2010). Simulating data to study performance of finite mixture modeling and clustering algorithms. *Journal of Computational and Graphical Statistics, 19*(2), 354–376. https://doi.org/10.1198/jcgs.2009.08054
#
# Maulik, U., & Bandyopadhyay, S. (2000). Genetic algorithm-based clustering technique. *Pattern Recognition, 33*(9), 1455–1465. https://doi.org/10.1016/S0031-3203(99)00137-5
#
# Melnykov, V., & Maitra, R. (2010). Finite mixture models and model-based clustering. *Statistics Surveys, 4*, 80–116. https://doi.org/10.1214/09-SS053
#
# Melnykov, V., Chen, W.-C., & Maitra, R. (2012). MixSim: An R package for simulating data to study performance of clustering algorithms. *Journal of Statistical Software, 51*(12), 1–25. https://doi.org/10.18637/jss.v051.i12
#
# Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., & Teller, E. (1953). Equation of state calculations by fast computing machines. *The Journal of Chemical Physics, 21*(6), 1087–1092. https://doi.org/10.1063/1.1699114
#
# Morris, T. P., White, I. R., & Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine, 38*(11), 2074–2102. https://doi.org/10.1002/sim.8086
#
# Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
#
# Rezaei, M., & Fränti, P. (2016). Set matching measures for external cluster validity. *IEEE Transactions on Knowledge and Data Engineering, 28*(8), 2173–2186. https://doi.org/10.1109/TKDE.2016.2551240
#
# Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7
#
# Selim, S. Z., & Alsultan, K. (1991). A simulated annealing algorithm for the clustering problem. *Pattern Recognition, 24*(10), 1003–1008. https://doi.org/10.1016/0031-3203(91)90097-O
#
# Talbi, E.-G. (2009). *Metaheuristics: From design to implementation*. Wiley. https://doi.org/10.1002/9780470496916
#
# Thorndike, R. L. (1953). Who belongs in the family? *Psychometrika, 18*(4), 267–276. https://doi.org/10.1007/BF02289263
#
# Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters in a data set via the gap statistic. *Journal of the Royal Statistical Society: Series B, 63*(2), 411–423. https://doi.org/10.1111/1467-9868.00293
#
# Vinh, N. X., Epps, J., & Bailey, J. (2010). Information theoretic measures for clusterings comparison: Variants, properties, normalization and correction for chance. *Journal of Machine Learning Research, 11*, 2837–2854.
#
