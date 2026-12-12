"""
clusterevolve_core.py
Modul inti ClusterEvolve: kode yang sama dengan notebook ClusterEvolve_analisis.ipynb
(pembangkit data, benchmark SIPU, EDA, Silhouette, basis K-Means/PAM, GA, SA, pembanding klasik, evaluasi).
"""
# ---------------------------------------------------------------- imports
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

# ---------------------------------------------------------------- mixsim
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

# ---------------------------------------------------------------- benchmark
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

# ---------------------------------------------------------------- eda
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

# ---------------------------------------------------------------- silhouette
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

# ---------------------------------------------------------------- problem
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

# ---------------------------------------------------------------- decode
def decode_kmeans(X, C):
    """Basis K-Means: tempatkan titik ke pusat terdekat, lalu pusat = rata-rata anggota
    (satu langkah Lloyd). Cluster yang kosong dibuang."""
    lab = cdist(X, C, "sqeuclidean").argmin(1)
    used = np.unique(lab)
    C = np.array([X[lab == c].mean(0) for c in used])
    lab = cdist(X, C, "sqeuclidean").argmin(1)
    used = np.unique(lab)
    return C[used], np.searchsorted(used, lab)


def decode_pam(D, idx):
    """Basis PAM: tempatkan titik ke medoid terdekat, lalu medoid tiap cluster diganti
    titik anggota yang total jaraknya ke anggota lain paling kecil."""
    idx = np.unique(idx)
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

# ---------------------------------------------------------------- init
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

# ---------------------------------------------------------------- operators_ga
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

# ---------------------------------------------------------------- operators_sa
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

# ---------------------------------------------------------------- ga
def run_ga(prob, basis, init_sol, rng, init_method=None, budget=3000,
           pop_size=50, pc=0.8, pm=0.1, tour_size=3):
    """Genetic Algorithm: populasi 50 solusi x 60 generasi = 3.000 evaluasi."""
    init_method = init_method or default_init_method(basis)
    ev = Evaluator(prob, basis, budget)
    pop = [init_sol.copy()]
    while len(pop) < pop_size:
        k0 = int(rng.integers(2, prob.Kmax + 1))
        pop.append(make_initial(prob, k0, init_method, basis, rng))
    fits = np.array([ev(s) for s in pop])
    init_best = pop[int(fits.argmax())]
    info = dict(k_init_shared=pop[0].k, sil_init_shared=float(fits[0]),
                k_init_best=init_best.k, sil_init_best=float(fits.max()))

    def tournament():
        cand = rng.choice(len(pop), tour_size, replace=False)
        return pop[cand[fits[cand].argmax()]]

    while ev.n_eval + pop_size <= budget:
        e = int(fits.argmax())
        elite, elite_fit = pop[e].copy(), fits[e]
        children = []
        while len(children) < pop_size:
            p1, p2 = tournament(), tournament()
            child = crossover(p1, p2, prob, basis, rng) if rng.random() < pc else p1.copy()
            if rng.random() < pm:
                child = mutate_k(child, prob, basis, rng)
            children.append(child)
        cf = np.array([ev(c) for c in children])
        w = int(cf.argmin())
        children[w], cf[w] = elite, elite_fit      # elitisme: solusi terbaik tidak hilang
        pop, fits = children, cf
    return ev, info

# ---------------------------------------------------------------- sa
def run_sa(prob, basis, init_sol, rng, budget=3000, T0=1.0, cooling=0.95, iter_per_T=20):
    """Simulated Annealing: 20 iterasi per suhu, suhu turun x0,95 tiap tahap."""
    ev = Evaluator(prob, basis, budget)
    cur = init_sol.copy()
    f_cur = ev(cur)
    info = dict(k_init_shared=cur.k, sil_init_shared=float(f_cur),
                k_init_best=cur.k, sil_init_best=float(f_cur))
    T, accepted, worse_accepted = T0, 0, 0
    while not ev.exhausted:
        for _ in range(iter_per_T):
            if ev.exhausted:
                break
            cand, _ = perturb(cur, prob, basis, rng)
            f = ev(cand)
            delta = f - f_cur
            if delta >= 0 or rng.random() < np.exp(delta / T):   # kriteria Metropolis
                worse_accepted += delta < 0
                cur, f_cur = cand, f
                accepted += 1
        T *= cooling
    info.update(accept_rate=accepted / max(ev.n_eval - 1, 1),
                worse_accept_rate=worse_accepted / max(ev.n_eval - 1, 1), T_end=T)
    return ev, info

# ---------------------------------------------------------------- classic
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

# ---------------------------------------------------------------- replication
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

# ---------------------------------------------------------------- stats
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

# ---------------------------------------------------------------- wine_loader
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
