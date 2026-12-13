/* =============================================================================
 * ClusterEvolve: mesin algoritma (JavaScript)
 * -----------------------------------------------------------------------------
 * Menentukan jumlah cluster optimal k dengan Genetic Algorithm (GA) dan
 * Simulated Annealing (SA), basis K-Means atau basis PAM (K-Medoids), dengan
 * fungsi objektif rata-rata Silhouette.
 *
 * Berkas ini adalah terjemahan langsung dari fungsi Python di notebook
 * ClusterEvolve_analisis.ipynb sehingga aplikasi web bisa berjalan di peramban
 * tanpa server. Alurnya sama:
 *   data -> matriks jarak D -> solusi awal -> GA/SA -> k optimal + label
 *   -> pembanding klasik (Silhouette sweep, Elbow, Gap) -> metrik evaluasi.
 *
 * Berkas dipakai dengan dua cara:
 *   1. sebagai Web Worker (new Worker("assets/engine.js")): menerima pesan
 *      {type:"analyze"|"rerun", ...} dan membalas {type:"progress"} / {type:"done"};
 *   2. sebagai skrip biasa (<script src>): objek global ENGINE dipakai langsung.
 *
 * Penyusun : Agustina Dwi Hartati (3006252007)
 * Mata kuliah: Komputasi Statistika Intensif, Magister Statistika ITS
 * Dosen pengampu: Dr. Irhamah, S.Si., M.Si.
 * ========================================================================== */
const ENGINE = (() => {
  // ---------- bilangan acak ----------
  /* Pembangkit bilangan acak semu mulberry32 (cepat dan bisa diulang dengan seed yang sama). */
  function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  /* Menggabungkan beberapa bilangan bulat menjadi satu seed (hash FNV), dipakai agar setiap
     replikasi/konfigurasi punya aliran acak sendiri yang tetap bisa diulang. */
  function mix(...xs) { let h = 2166136261 >>> 0; for (const x of xs) { h ^= (x >>> 0); h = Math.imul(h, 16777619) >>> 0; h ^= h >>> 13; } return h || 1; }
  /* Objek bilangan acak: u() ~ U(0,1), int(a,b) di [a,b), normal() ~ N(0,1) (Box-Muller),
     choiceW(w) memilih indeks dengan peluang sebanding bobot w, sample(n,k) sampel tanpa pengembalian. */
  function RNG(seed) {
    const r = mulberry32(seed >>> 0); let spare = null;
    return {
      u: r,
      int: (a, b) => a + Math.floor(r() * (b - a)),            // [a, b)
      normal() { if (spare !== null) { const s = spare; spare = null; return s; } let u = 0; while (u === 0) u = r(); const v = r(), m = Math.sqrt(-2 * Math.log(u)); spare = m * Math.sin(2 * Math.PI * v); return m * Math.cos(2 * Math.PI * v); },
      choiceW(w) { let s = 0; for (const x of w) s += x; if (!(s > 0)) return Math.floor(r() * w.length); let t = r() * s; for (let i = 0; i < w.length; i++) { t -= w[i]; if (t <= 0) return i; } return w.length - 1; },
      sample(n, k) { const a = Array.from({ length: n }, (_, i) => i); for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (n - i)); const t = a[i]; a[i] = a[j]; a[j] = t; } return a.slice(0, k); },
      pick(arr) { return arr[Math.floor(r() * arr.length)]; }
    };
  }

  // ---------- distribusi ----------
  /* Fungsi galat (aproksimasi Abramowitz-Stegun) untuk menghitung CDF normal baku Φ. */
  function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return s * y; }
  const normCdf = x => 0.5 * (1 + erf(x / Math.SQRT2));
  function gammaln(x) { const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5]; let y = x, tmp = x + 5.5; tmp -= (x + 0.5) * Math.log(tmp); let ser = 1.000000000190015; for (const ci of c) ser += ci / ++y; return -tmp + Math.log(2.5066282746310005 * ser / x); }
  /* Fungsi gamma tak lengkap teregularisasi P(a,x), dipakai untuk kuantil khi-kuadrat. */
  function gammaP(a, x) {
    if (x <= 0) return 0;
    if (x < a + 1) { let ap = a, sum = 1 / a, del = sum; for (let n = 0; n < 1000; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-15) break; } return sum * Math.exp(-x + a * Math.log(x) - gammaln(a)); }
    let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
    for (let i = 1; i < 1000; i++) { const an = -i * (i - a); b += 2; d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300; c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del; if (Math.abs(del - 1) < 1e-15) break; }
    return 1 - Math.exp(-x + a * Math.log(x) - gammaln(a)) * h;
  }
  /* Kuantil distribusi khi-kuadrat (bisection). chi2ppf(0.999, p) = batas kontur 99,9%
     yang dipakai untuk menempatkan outlier di luar semua cluster (seperti simdataset() MixSim). */
  function chi2ppf(q, df) { let lo = 0, hi = 1000; for (let i = 0; i < 200; i++) { const m = (lo + hi) / 2; if (gammaP(df / 2, m / 2) < q) lo = m; else hi = m; } return (lo + hi) / 2; }

  // ---------- pembangkit data (Maitra & Melnykov, 2010) ----------
  const dist2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; } return s; };
  /* Rata-rata overlap ω̄ antarpasangan komponen (Maitra & Melnykov, 2010):
     ω_{j|i} = Φ(−Δ/2 + ln(π_j/π_i)/Δ), Δ = ||μ_i − μ_j|| / σ, lalu ω_ij = ω_{j|i} + ω_{i|j}. */
  function overlapAvg(pi, mu, sigma) {
    const K = pi.length; let s = 0, c = 0;
    for (let i = 0; i < K; i++) for (let j = i + 1; j < K; j++) {
      const delta = Math.sqrt(dist2(mu[i], mu[j])) / sigma;
      s += normCdf(-delta / 2 + Math.log(pi[j] / pi[i]) / delta) + normCdf(-delta / 2 + Math.log(pi[i] / pi[j]) / delta); c++;
    }
    return s / c;
  }
  /* Membangkitkan proporsi komponen π; piLow = proporsi komponen terkecil (1 = sama rata). */
  function genPi(K, piLow, rng) {
    if (piLow >= 1 || piLow * K >= 1) return Array(K).fill(1 / K);
    const g = Array.from({ length: K }, () => -Math.log(1 - rng.u())); const t = g.reduce((a, b) => a + b, 0);
    return g.map(v => piLow + (1 - K * piLow) * v / t);
  }
  /* Membangkitkan pusat μ ~ U[0,1]^p lalu mencari σ dengan bisection sampai ω̄ = target. */
  function mixsim(barOmega, K, p, piLow, rng) {
    for (let tr = 0; tr < 100; tr++) {
      const pi = genPi(K, piLow, rng), mu = Array.from({ length: K }, () => Array.from({ length: p }, () => rng.u()));
      const f = s => overlapAvg(pi, mu, s) - barOmega;
      let lo = Math.log(1e-6), hi = Math.log(10);
      if (!(f(Math.exp(lo)) < 0 && f(Math.exp(hi)) > 0)) continue;
      for (let i = 0; i < 100; i++) { const m = (lo + hi) / 2; if (f(Math.exp(m)) < 0) lo = m; else hi = m; }
      const sigma = Math.exp((lo + hi) / 2);
      return { pi, mu, sigma, barOmega: overlapAvg(pi, mu, sigma) };
    }
    throw new Error("omega target tidak tercapai");
  }
  const SCENARIOS = {
    S1: { nama: "Terpisah", barOmega: 0.001, piLow: 1, outFrac: 0 },
    S2: { nama: "Tumpang tindih", barOmega: 0.05, piLow: 1, outFrac: 0 },
    S3: { nama: "Tak seimbang", barOmega: 0.001, piLow: 0.1, outFrac: 0 },
    S4: { nama: "Outlier", barOmega: 0.001, piLow: 1, outFrac: 0.05 }
  };
  /* Membangkitkan satu replikasi data simulasi S1–S4 (K = 4, p = 5, n = 300).
     S4 ditambah 5% outlier seragam di luar kontur 99,9% semua komponen (label −1). */
  function generateScenario(name, seed, K = 4, p = 5, n = 300) {
    const cfg = SCENARIOS[name], rng = RNG(mix(seed, 77));
    const m = mixsim(cfg.barOmega, K, p, cfg.piLow, rng);
    const X = [], y = [];
    for (let i = 0; i < n; i++) { const k = rng.choiceW(m.pi); X.push(m.mu[k].map(v => v + m.sigma * rng.normal())); y.push(k); }
    const nOut = Math.round(cfg.outFrac * n);
    if (nOut) {
      const cut = chi2ppf(0.999, p);
      let guard = 0;
      while (y.filter(v => v < 0).length < nOut && guard++ < 200000) {
        const x = Array.from({ length: p }, () => rng.u());
        if (m.mu.every(c => dist2(x, c) / (m.sigma * m.sigma) > cut)) { X.push(x); y.push(-1); }
      }
    }
    const perm = rng.sample(X.length, X.length);
    return { X: perm.map(i => X[i]), y: perm.map(i => y[i]), mix: m, cols: Array.from({ length: p }, (_, j) => "x" + (j + 1)) };
  }

  // ---------- masalah, Silhouette, basis ----------
  /* Menyiapkan 'masalah': matriks jarak Euclid D (n × n, dihitung sekali), Kmax = ⌊√n⌋,
     dan simpangan baku tiap variabel (untuk besar langkah gerakan geser SA). */
  function makeProblem(X, Kmax) {
    const n = X.length, p = X[0].length, D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const d = Math.sqrt(dist2(X[i], X[j])); D[i * n + j] = d; D[j * n + i] = d; }
    const mean = Array(p).fill(0), scale = Array(p).fill(0);
    for (const r of X) r.forEach((v, j) => mean[j] += v / n);
    for (const r of X) r.forEach((v, j) => scale[j] += (v - mean[j]) ** 2 / n);
    return { X, n, p, D, Kmax: Kmax || Math.max(2, Math.floor(Math.sqrt(n))), scale: scale.map(v => Math.sqrt(v) + 1e-12), _knn: null, _ward: null };
  }
  /* 10 tetangga terdekat titik i (untuk gerakan geser medoid pada basis PAM). */
  function knn(P, i) {
    if (!P._knn) P._knn = new Array(P.n);
    if (!P._knn[i]) { const row = Array.from({ length: P.n }, (_, j) => j).filter(j => j !== i); row.sort((a, b) => P.D[i * P.n + a] - P.D[i * P.n + b]); P._knn[i] = row.slice(0, 10); }
    return P._knn[i];
  }
  /* FUNGSI OBJEKTIF: rata-rata Silhouette dari matriks jarak D.
     a(i) = rata-rata jarak ke anggota cluster sendiri, b(i) = rata-rata jarak terkecil ke cluster lain,
     s(i) = (b − a)/max(a, b); objek tunggal dalam clusternya diberi s(i) = 0. Biaya O(n²). */
  function silhouette(P, lab, k) {
    const n = P.n, D = P.D; if (k < 2 || k >= n) return -1;
    const S = new Float64Array(n * k), cnt = new Float64Array(k);
    for (let j = 0; j < n; j++) cnt[lab[j]]++;
    for (let i = 0; i < n; i++) { const b = i * n, o = i * k; for (let j = 0; j < n; j++) S[o + lab[j]] += D[b + j]; }
    let tot = 0;
    for (let i = 0; i < n; i++) {
      const c = lab[i]; if (cnt[c] <= 1) continue;
      const a = S[i * k + c] / (cnt[c] - 1); let b = Infinity;
      for (let h = 0; h < k; h++) if (h !== c) { const v = S[i * k + h] / cnt[h]; if (v < b) b = v; }
      tot += (b - a) / Math.max(a, b, 1e-12);
    }
    return tot / n;
  }
  /* Menempatkan setiap objek ke pusat terdekat (jarak kuadrat Euclid). */
  function assign(X, C) { const lab = new Int32Array(X.length); for (let i = 0; i < X.length; i++) { let best = Infinity, bi = 0; for (let c = 0; c < C.length; c++) { const d = dist2(X[i], C[c]); if (d < best) { best = d; bi = c; } } lab[i] = bi; } return lab; }
  /* Membuang cluster kosong dan menomori ulang label 0..m−1. */
  function compact(lab, k) { const map = new Int32Array(k).fill(-1); let m = 0; for (let i = 0; i < lab.length; i++) if (map[lab[i]] < 0) map[lab[i]] = 1; for (let c = 0; c < k; c++) if (map[c] > 0) map[c] = m++; else map[c] = -1; return { map, m }; }
  /* BASIS K-MEANS: satu langkah Lloyd (tempatkan ke pusat terdekat, pusat = rata-rata anggota).
     Cluster kosong dibuang sehingga k bisa berkurang. */
  function decodeKmeans(P, C) {
    let lab = assign(P.X, C); const p = P.p;
    const sums = C.map(() => new Float64Array(p)), cnt = new Float64Array(C.length);
    for (let i = 0; i < P.n; i++) { cnt[lab[i]]++; const s = sums[lab[i]], x = P.X[i]; for (let j = 0; j < p; j++) s[j] += x[j]; }
    let C2 = []; for (let c = 0; c < C.length; c++) if (cnt[c] > 0) C2.push(Array.from(sums[c], v => v / cnt[c]));
    lab = assign(P.X, C2);
    const { map, m } = compact(lab, C2.length);
    if (m < C2.length) { C2 = C2.filter((_, c) => map[c] >= 0); for (let i = 0; i < lab.length; i++) lab[i] = map[lab[i]]; }
    return { C: C2, labels: lab };
  }
  /* Menempatkan setiap objek ke medoid terdekat (memakai matriks D). */
  function assignMed(P, idx) { const n = P.n, lab = new Int32Array(n); for (let i = 0; i < n; i++) { let best = Infinity, bi = 0; for (let c = 0; c < idx.length; c++) { const d = P.D[i * n + idx[c]]; if (d < best) { best = d; bi = c; } } lab[i] = bi; } return lab; }
  /* Medoid = anggota dengan total jarak ke anggota lain paling kecil. */
  function medoidOf(P, mem) { let best = Infinity, bi = mem[0]; for (const a of mem) { let s = 0; for (const b of mem) s += P.D[a * P.n + b]; if (s < best) { best = s; bi = a; } } return bi; }
  /* BASIS PAM: tempatkan ke medoid terdekat, lalu ganti medoid tiap cluster dengan medoid barunya. */
  function decodePam(P, idx) {
    idx = [...new Set(idx)].sort((a, b) => a - b);
    let lab = assignMed(P, idx); const groups = idx.map(() => []);
    for (let i = 0; i < P.n; i++) groups[lab[i]].push(i);
    let idx2 = groups.filter(g => g.length).map(g => medoidOf(P, g));
    lab = assignMed(P, idx2);
    const { map, m } = compact(lab, idx2.length);
    if (m < idx2.length) { idx2 = idx2.filter((_, c) => map[c] >= 0); for (let i = 0; i < lab.length; i++) lab[i] = map[lab[i]]; }
    return { idx: idx2, labels: lab };
  }
  const copySol = s => ({ C: s.C.map(r => r.slice()), idx: s.idx ? s.idx.slice() : null, labels: s.labels, fit: s.fit });

  /* Penghitung evaluasi fungsi objektif. Setiap eval(sol): decode menurut basis, hitung Silhouette,
     simpan solusi terbaik, dan catat riwayat (kurva konvergensi, lintasan k).
     done() = kriteria penghentian: jumlah evaluasi ≥ anggaran (bawaan 3.000). */
  function Evaluator(P, basis, budget) {
    const ev = { n: 0, best: null, bestFit: -Infinity, hBest: [], hKBest: [], hKCur: [], budget };
    ev.eval = sol => {
      if (basis === "kmeans") { const r = decodeKmeans(P, sol.C); sol.C = r.C; sol.labels = r.labels; }
      else { const r = decodePam(P, sol.idx); sol.idx = r.idx; sol.labels = r.labels; sol.C = r.idx.map(i => P.X[i].slice()); }
      sol.fit = sol.C.length >= 2 ? silhouette(P, sol.labels, sol.C.length) : -1;
      ev.n++;
      if (sol.fit > ev.bestFit) { ev.bestFit = sol.fit; ev.best = copySol(sol); }
      ev.hBest.push(ev.bestFit); ev.hKBest.push(ev.best.C.length); ev.hKCur.push(sol.C.length);
      return sol.fit;
    };
    ev.done = () => ev.n >= budget;
    return ev;
  }

  // ---------- inisialisasi ----------
  /* Inisialisasi k-means++: pusat berikutnya dipilih dengan peluang ∝ D(x)² ke pusat terdekat. */
  function kmeansppIdx(X, k, rng) {
    const n = X.length, idx = [rng.int(0, n)]; const d2 = X.map(x => dist2(x, X[idx[0]]));
    for (let t = 1; t < k; t++) { const j = rng.choiceW(d2); idx.push(j); for (let i = 0; i < n; i++) { const d = dist2(X[i], X[j]); if (d < d2[i]) d2[i] = d; } }
    return idx;
  }
  /* Hierarki Ward (aglomeratif) untuk pilihan inisialisasi 'ward'. */
  function wardMerges(P) {
    if (P._ward) return P._ward;
    const n = P.n; if (n > 900) throw new Error("Inisiasi Ward dibatasi n ≤ 900");
    const d = new Float64Array(n * n); for (let i = 0; i < n * n; i++) d[i] = P.D[i] * P.D[i];
    const size = new Float64Array(n).fill(1), alive = new Uint8Array(n).fill(1), merges = [];
    for (let step = 0; step < n - 1; step++) {
      let best = Infinity, bi = -1, bj = -1;
      for (let i = 0; i < n; i++) if (alive[i]) for (let j = i + 1; j < n; j++) if (alive[j] && d[i * n + j] < best) { best = d[i * n + j]; bi = i; bj = j; }
      merges.push([bi, bj]);
      for (let k = 0; k < n; k++) if (alive[k] && k !== bi && k !== bj) {
        const v = ((size[bi] + size[k]) * d[bi * n + k] + (size[bj] + size[k]) * d[bj * n + k] - size[k] * d[bi * n + bj]) / (size[bi] + size[bj] + size[k]);
        d[bi * n + k] = d[k * n + bi] = v;
      }
      size[bi] += size[bj]; alive[bj] = 0;
    }
    return (P._ward = merges);
  }
  function wardLabels(P, k) {
    const m = wardMerges(P), par = Array.from({ length: P.n }, (_, i) => i);
    const find = a => { while (par[a] !== a) a = par[a] = par[par[a]]; return a; };
    for (let s = 0; s < P.n - k; s++) par[find(m[s][1])] = find(m[s][0]);
    const roots = new Map(), lab = new Int32Array(P.n);
    for (let i = 0; i < P.n; i++) { const r = find(i); if (!roots.has(r)) roots.set(r, roots.size); lab[i] = roots.get(r); }
    return lab;
  }
  /* SOLUSI AWAL (initial solution) dengan k pusat: 'kmeans++', 'acak' (medoid/titik acak), atau 'ward'.
     Solusi awal yang sama dipakai bersama oleh GA dan SA dalam satu jalan. */
  function makeInitial(P, k, method, basis, rng) {
    let idx;
    if (method === "ward") {
      const lab = wardLabels(P, k), groups = Array.from({ length: k }, () => []);
      for (let i = 0; i < P.n; i++) groups[lab[i]].push(i);
      if (basis === "kmeans") return { C: groups.filter(g => g.length).map(g => { const c = Array(P.p).fill(0); for (const i of g) P.X[i].forEach((v, j) => c[j] += v / g.length); return c; }), idx: null };
      idx = groups.filter(g => g.length).map(g => medoidOf(P, g));
    } else if (method === "kmeans++") idx = kmeansppIdx(P.X, k, rng);
    else idx = rng.sample(P.n, k);
    return { C: idx.map(i => P.X[i].slice()), idx: basis === "pam" ? idx.slice() : null };
  }
  const defaultInit = basis => basis === "kmeans" ? "kmeans++" : "acak";

  // ---------- operator ----------
  const genes = (s, basis) => basis === "kmeans" ? s.C.map(r => r.slice()) : s.idx.slice();
  /* Mengubah daftar gen menjadi solusi; pada basis PAM indeks medoid ganda dibuang. */
  function fromGenes(g, P, basis) { if (basis === "kmeans") return { C: g, idx: null }; const idx = [...new Set(g)]; return { C: idx.map(i => P.X[i].slice()), idx }; }
  /* Pusat baru dipilih dengan peluang ∝ jarak kuadrat ke pusat terdekat (seperti k-means++). */
  function newGene(s, P, basis, rng) { const d2 = P.X.map(x => { let m = Infinity; for (const c of s.C) { const d = dist2(x, c); if (d < m) m = d; } return m; }); const j = rng.choiceW(d2); return basis === "kmeans" ? P.X[j].slice() : j; }
  /* CROSSOVER GA (kromosom panjang variabel): k anak diundi di antara k kedua induk,
     lalu pusat anak diambil acak dari induk 1 dan induk 2. */
  function crossover(a, b, P, basis, rng) {
    const ga = genes(a, basis), gb = genes(b, basis);
    let kc = rng.int(Math.min(ga.length, gb.length), Math.max(ga.length, gb.length) + 1); kc = Math.max(2, Math.min(P.Kmax, kc));
    const na = rng.int(1, Math.min(ga.length, kc - 1) + 1), nb = Math.min(kc - na, gb.length);
    const pick = rng.sample(ga.length, na).map(i => ga[i]).concat(rng.sample(gb.length, nb).map(i => gb[i]));
    let child = fromGenes(pick, P, basis);
    while (child.C.length < 2) child = fromGenes(genes(child, basis).concat([newGene(child, P, basis, rng)]), P, basis);
    return child;
  }
  /* MUTASI GA: menambah satu pusat baru (k + 1) atau menghapus satu pusat (k − 1). */
  function mutateK(s, P, basis, rng) {
    const g = genes(s, basis); const add = (rng.u() < 0.5 && g.length < P.Kmax) || g.length <= 2;
    if (add) g.push(newGene(s, P, basis, rng)); else g.splice(rng.int(0, g.length), 1);
    return fromGenes(g, P, basis);
  }
  /* GERAKAN SA: satu dari lima gerakan yang sah dipilih acak.
     geser  : pusat + N(0, 0,1·s_j) (K-Means) atau medoid -> salah satu dari 10 tetangga terdekat (PAM)
     tambah : pusat baru ∝ jarak² (k + 1)        hapus : buang satu pusat acak (k − 1)
     gabung : dua pusat terdekat digabung (k − 1) pecah : cluster SSE terbesar diberi pusat kedua (k + 1) */
  function perturb(s, P, basis, rng) {
    const k = s.C.length;
    const valid = ["geser", "tambah", "hapus", "gabung", "pecah"].filter(m => !(((m === "tambah" || m === "pecah") && k >= P.Kmax) || ((m === "hapus" || m === "gabung") && k <= 2)));
    const move = rng.pick(valid), g = genes(s, basis);
    if (move === "geser") { const j = rng.int(0, k); if (basis === "kmeans") g[j] = g[j].map((v, d) => v + rng.normal() * 0.1 * P.scale[d]); else g[j] = rng.pick(knn(P, g[j])); }
    else if (move === "tambah") g.push(newGene(s, P, basis, rng));
    else if (move === "hapus") g.splice(rng.int(0, k), 1);
    else if (move === "gabung") {
      let best = Infinity, bi = 0, bj = 1;
      for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) { const d = dist2(s.C[i], s.C[j]); if (d < best) { best = d; bi = i; bj = j; } }
      const size = new Float64Array(k); for (const l of s.labels) size[l]++;
      if (basis === "kmeans") { const w0 = size[bi] + 1e-9, w1 = size[bj] + 1e-9; g[bi] = s.C[bi].map((v, d) => (w0 * v + w1 * s.C[bj][d]) / (w0 + w1)); g.splice(bj, 1); }
      else g.splice(size[bi] < size[bj] ? bi : bj, 1);
    } else {
      const sse = new Float64Array(k); for (let i = 0; i < P.n; i++) sse[s.labels[i]] += dist2(P.X[i], s.C[s.labels[i]]);
      let c = 0; for (let h = 1; h < k; h++) if (sse[h] > sse[c]) c = h;
      let far = -1, fd = -1; for (let i = 0; i < P.n; i++) if (s.labels[i] === c) { const d = dist2(P.X[i], s.C[c]); if (d > fd) { fd = d; far = i; } }
      g.push(basis === "kmeans" ? P.X[far].slice() : far);
    }
    return fromGenes(g, P, basis);
  }

  // ---------- GA & SA ----------
  /* GENETIC ALGORITHM. Populasi = solusi awal + (N − 1) solusi acak, seleksi turnamen (ukuran 3),
     crossover (pc), mutasi k (pm), elitisme 1. Berhenti saat sisa anggaran < satu generasi. */
  /* LIVE: fungsi opsional yang dipanggil setiap generasi (GA) / setiap tahap suhu (SA)
     agar halaman bisa menggambar proses pencarian secara langsung. */
  let LIVE = null;
  function runGA(P, basis, init, rng, method, budget, popSize = 50, pc = 0.8, pm = 0.1, tour = 3) {
    const ev = Evaluator(P, basis, budget); let pop = [copySol(init)];
    // populasi awal: solusi awal bersama + solusi lain dengan k ~ U{2, ..., Kmax}
    while (pop.length < popSize) pop.push(makeInitial(P, rng.int(2, P.Kmax + 1), method, basis, rng));
    let fits = pop.map(s => ev.eval(s));
    const bi0 = fits.indexOf(Math.max(...fits));
    const info = { kInit: pop[0].C.length, silInit: fits[0], kInitBest: pop[bi0].C.length, silInitBest: fits[bi0], initLabels: pop[0].labels, initBestLabels: pop[bi0].labels };
    // seleksi turnamen: ambil `tour` kromosom acak, pilih yang fitness-nya terbesar
    const pickT = () => { let b = -1; for (const i of rng.sample(pop.length, tour)) if (b < 0 || fits[i] > fits[b]) b = i; return pop[b]; };
    // satu putaran = satu generasi (popSize evaluasi); berhenti bila anggaran tidak cukup untuk generasi berikutnya
    while (ev.n + popSize <= budget) {
      const e = fits.indexOf(Math.max(...fits)), elite = copySol(pop[e]), eFit = fits[e];
      const kids = [];
      while (kids.length < popSize) { const p1 = pickT(), p2 = pickT(); let c = rng.u() < pc ? crossover(p1, p2, P, basis, rng) : copySol(p1); if (rng.u() < pm) c = mutateK(c, P, basis, rng); kids.push(c); }
      // evaluasi anak, lalu elitisme: anak terburuk diganti solusi terbaik generasi sebelumnya
      const kf = kids.map(s => ev.eval(s)); const w = kf.indexOf(Math.min(...kf)); kids[w] = elite; kf[w] = eFit;
      pop = kids; fits = kf;
      if (LIVE) LIVE(ev);                 // kirim posisi pencarian terkini ke halaman
    }
    return { ev, info };
  }
  /* SIMULATED ANNEALING. Satu solusi; usulan dari perturb(); diterima menurut kriteria Metropolis
     P(terima) = min{1, exp(Δf/T)}; suhu turun geometris T <- α·T setiap iterT iterasi. */
  function runSA(P, basis, init, rng, budget, T0 = 1, cooling = 0.95, iterT = 20) {
    const ev = Evaluator(P, basis, budget); let cur = copySol(init); let fc = ev.eval(cur);
    const info = { kInit: cur.C.length, silInit: fc, kInitBest: cur.C.length, silInitBest: fc, initLabels: cur.labels, initBestLabels: cur.labels };
    let T = T0, acc = 0, worse = 0;
    while (!ev.done()) {
      for (let it = 0; it < iterT && !ev.done(); it++) {
        const cand = perturb(cur, P, basis, rng); const f = ev.eval(cand); const d = f - fc;
        // kriteria Metropolis: perbaikan selalu diterima, penurunan diterima dengan peluang exp(Δf/T)
        if (d >= 0 || rng.u() < Math.exp(d / T)) { if (d < 0) worse++; cur = cand; fc = f; acc++; }
      }
      T *= cooling;                       // pendinginan geometris
      if (LIVE) LIVE(ev);
    }
    info.acceptRate = acc / Math.max(ev.n - 1, 1); info.worseRate = worse / Math.max(ev.n - 1, 1);
    return { ev, info };
  }

  // ---------- pembanding klasik & metrik ----------
  /* K-Means biasa (Lloyd sampai konvergen, beberapa inisialisasi k-means++) untuk pembanding klasik. */
  function kmeans(X, k, rng, nInit = 3, maxIter = 100) {
    let best = null;
    for (let t = 0; t < nInit; t++) {
      let C = kmeansppIdx(X, k, rng).map(i => X[i].slice()), lab = null;
      for (let it = 0; it < maxIter; it++) {
        const nl = assign(X, C); let same = lab && nl.every((v, i) => v === lab[i]); lab = nl;
        const s = C.map(() => Array(X[0].length).fill(0)), c = Array(k).fill(0);
        X.forEach((x, i) => { c[lab[i]]++; x.forEach((v, j) => s[lab[i]][j] += v); });
        C = C.map((old, h) => c[h] ? s[h].map(v => v / c[h]) : X[rng.int(0, X.length)].slice());
        if (same) break;
      }
      let inertia = 0; X.forEach((x, i) => inertia += dist2(x, C[lab[i]]));
      if (!best || inertia < best.inertia) best = { labels: lab, inertia, C };
    }
    return best;
  }
  /* PEMBANDING KLASIK untuk k = 2..Kmax: Silhouette sweep (k dengan Silhouette terbesar),
     Elbow (titik lutut kurva WSS), dan Gap statistic (Tibshirani dkk., 2001) dengan B data acuan seragam. */
  function classicK(P, seed, withGap = true, B = 5) {
    const rng = RNG(mix(seed, 5)), ks = [], sil = [], inertia = [], labs = {};
    for (let k = 2; k <= P.Kmax; k++) { const km = kmeans(P.X, k, rng); ks.push(k); inertia.push(km.inertia); sil.push(silhouette(P, km.labels, k)); labs[k] = km.labels; }
    const xs = ks.map(k => (k - ks[0]) / Math.max(ks[ks.length - 1] - ks[0], 1)), lo = Math.min(...inertia), hi = Math.max(...inertia);
    const ys = inertia.map(v => (v - lo) / (hi - lo + 1e-12));
    let ke = 0; xs.forEach((x, i) => { if (Math.abs(1 - x - ys[i]) > Math.abs(1 - xs[ke] - ys[ke])) ke = i; });
    const kSil = ks[sil.indexOf(Math.max(...sil))];
    const out = { ks, sil, inertia, kSil, kElbow: ks[ke], labels: Array.from(labs[kSil]) };
    if (withGap) {
      const p = P.p, mn = Array(p).fill(Infinity), mx = Array(p).fill(-Infinity);
      P.X.forEach(x => x.forEach((v, j) => { mn[j] = Math.min(mn[j], v); mx[j] = Math.max(mx[j], v); }));
      const kg = [], logW = [], gap = [], se = [];
      const W1 = X => { const m = Array(p).fill(0); X.forEach(x => x.forEach((v, j) => m[j] += v / X.length)); return X.reduce((s, x) => s + dist2(x, m), 0); };
      const refs = Array.from({ length: B }, () => P.X.map(() => mn.map((a, j) => a + rng.u() * (mx[j] - a))));
      for (let k = 1; k <= P.Kmax; k++) {
        kg.push(k); const w = k === 1 ? W1(P.X) : kmeans(P.X, k, rng, 2).inertia; logW.push(Math.log(w));
        const r = refs.map(R => Math.log(k === 1 ? W1(R) : kmeans(R, k, rng, 1, 50).inertia));
        const m = r.reduce((a, b) => a + b, 0) / B, sd = Math.sqrt(r.reduce((a, b) => a + (b - m) ** 2, 0) / B);
        gap.push(m - Math.log(w)); se.push(sd * Math.sqrt(1 + 1 / B));
      }
      let kGap = kg[kg.length - 1]; for (let i = 0; i < kg.length - 1; i++) if (gap[i] >= gap[i + 1] - se[i + 1]) { kGap = kg[i]; break; }
      Object.assign(out, { gapKs: kg, gap, gapSe: se, kGap });
    }
    return out;
  }
  function contingency(a, b) { const m = new Map(); a.forEach((v, i) => { const key = v + "|" + b[i]; m.set(key, (m.get(key) || 0) + 1); }); return m; }
  const comb2 = x => x * (x - 1) / 2;
  /* Adjusted Rand Index (Hubert & Arabie, 1985) dari tabel kontingensi. */
  function ari(a, b) {
    const n = a.length, ct = contingency(a, b), ca = new Map(), cb = new Map();
    a.forEach(v => ca.set(v, (ca.get(v) || 0) + 1)); b.forEach(v => cb.set(v, (cb.get(v) || 0) + 1));
    let sij = 0; ct.forEach(v => sij += comb2(v)); let sa = 0; ca.forEach(v => sa += comb2(v)); let sb = 0; cb.forEach(v => sb += comb2(v));
    const exp = sa * sb / comb2(n), mx = (sa + sb) / 2; return mx === exp ? 1 : (sij - exp) / (mx - exp);
  }
  /* Normalized Mutual Information dengan normalisasi rata-rata aritmetika entropi. */
  function nmi(a, b) {
    const n = a.length, ct = contingency(a, b), ca = new Map(), cb = new Map();
    a.forEach(v => ca.set(v, (ca.get(v) || 0) + 1)); b.forEach(v => cb.set(v, (cb.get(v) || 0) + 1));
    let I = 0; ct.forEach((v, key) => { const [x, y] = key.split("|"); I += v / n * Math.log(n * v / (ca.get(+x) * cb.get(+y))); });
    const H = m => { let h = 0; m.forEach(v => h -= v / n * Math.log(v / n)); return h; };
    const ha = H(ca), hb = H(cb); return ha + hb === 0 ? 1 : I / ((ha + hb) / 2);
  }
  /* Indeks internal Davies–Bouldin (makin kecil makin baik) dan Calinski–Harabasz (makin besar makin baik). */
  function internal(X, lab) {
    const k = Math.max(...lab) + 1, p = X[0].length, n = X.length, C = Array.from({ length: k }, () => Array(p).fill(0)), cnt = Array(k).fill(0);
    X.forEach((x, i) => { cnt[lab[i]]++; x.forEach((v, j) => C[lab[i]][j] += v); }); C.forEach((c, h) => c.forEach((v, j) => c[j] = v / cnt[h]));
    const g = Array(p).fill(0); X.forEach(x => x.forEach((v, j) => g[j] += v / n));
    const s = Array(k).fill(0); let W = 0; X.forEach((x, i) => { const d2 = dist2(x, C[lab[i]]); W += d2; s[lab[i]] += Math.sqrt(d2) / cnt[lab[i]]; });
    let Bv = 0; C.forEach((c, h) => Bv += cnt[h] * dist2(c, g));
    let db = 0; for (let i = 0; i < k; i++) { let m = 0; for (let j = 0; j < k; j++) if (j !== i) m = Math.max(m, (s[i] + s[j]) / Math.sqrt(dist2(C[i], C[j]))); db += m / k; }
    return { db, ch: k > 1 ? (Bv / (k - 1)) / (W / (n - k)) : NaN, sizes: cnt };
  }
  /* ARI dan NMI terhadap label asli; outlier (label −1) tidak diikutkan. */
  function external(lab, y) { if (!y) return {}; const keep = y.map((v, i) => v >= 0 ? i : -1).filter(i => i >= 0); const a = keep.map(i => lab[i]), b = keep.map(i => y[i]); return { ari: ari(a, b), nmi: nmi(a, b) }; }
  /* Proyeksi PCA dua dimensi (iterasi pangkat) untuk peta cluster. */
  function pca2(X) {
    const n = X.length, p = X[0].length, m = Array(p).fill(0); X.forEach(x => x.forEach((v, j) => m[j] += v / n));
    const Z = X.map(x => x.map((v, j) => v - m[j])), C = Array.from({ length: p }, () => Array(p).fill(0));
    Z.forEach(z => { for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) C[i][j] += z[i] * z[j] / n; });
    const vecs = [], vals = [];
    for (let t = 0; t < Math.min(2, p); t++) {
      let v = Array.from({ length: p }, (_, i) => 1 + i * 0.01), lam = 0;
      for (let it = 0; it < 300; it++) { let w = C.map(r => r.reduce((s, c, j) => s + c * v[j], 0)); const nr = Math.hypot(...w) || 1; w = w.map(x => x / nr); lam = nr; v = w; }
      vecs.push(v); vals.push(lam); for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) C[i][j] -= lam * v[i] * v[j];
    }
    const tot = X[0].map((_, j) => Z.reduce((s, z) => s + z[j] * z[j] / n, 0)).reduce((a, b) => a + b, 0);
    return { pts: Z.map(z => vecs.map(v => z.reduce((s, x, j) => s + x * v[j], 0)).concat(p < 2 ? [0] : [])), explained: vals.map(l => l / tot) };
  }
  const down = (h, m = 150) => Array.from({ length: m }, (_, i) => h[Math.round(i * (h.length - 1) / (m - 1))]);

  // ---------- pekerjaan ----------
  // parameter GA/SA opsional dari halaman: st.ga = {pop, pc, pm}, st.sa = {T0, cooling, iterT}
  const gaArgs = st => st.ga ? [st.ga.pop ?? 50, st.ga.pc ?? 0.8, st.ga.pm ?? 0.1] : [];
  const saArgs = st => st.sa ? [st.sa.T0 ?? 1, st.sa.cooling ?? 0.95, st.sa.iterT ?? 20] : [];
  /* PINTU MASUK ANALISIS. Untuk setiap konfigurasi (metode × basis) yang dipilih: bentuk solusi awal
     yang sama, jalankan GA/SA, hitung metrik; lalu hitung pembanding klasik dan PCA.
     Hasil: {Kmax, k0, n, p, configs[], classic, pca, seconds}. */
  function analyze(job, progress = () => { }) {
    const { X, y, settings: st } = job, P = makeProblem(X, st.Kmax), t00 = Date.now();
    const k0 = RNG(mix(st.seed, 1)).int(2, P.Kmax + 1), configs = [];
    const plan = []; for (const basis of st.bases) for (const algo of st.methods) plan.push([algo, basis]);
    const inits = {};
    plan.forEach(([algo, basis], i) => {
      progress(i / (plan.length + 1), `${algo}-${basis === "kmeans" ? "KMeans" : "PAM"}`);
      const method = st.init === "bawaan" ? defaultInit(basis) : st.init;
      if (!inits[basis]) inits[basis] = makeInitial(P, k0, method, basis, RNG(mix(st.seed, 10000, basis === "kmeans" ? 1 : 2)));
      const rng = RNG(mix(st.seed, algo === "GA" ? 1 : 2, basis === "kmeans" ? 1 : 2)), t0 = performance.now();
      const nm = `${algo}-${basis === "kmeans" ? "KMeans" : "PAM"}`;
      LIVE = ev => progress((i + ev.n / st.budget) / (plan.length + 1), nm, { n: ev.n, best: ev.bestFit, k: ev.best.C.length, kCur: ev.hKCur[ev.hKCur.length - 1] });
      const { ev, info } = algo === "GA" ? runGA(P, basis, inits[basis], rng, method, st.budget, ...gaArgs(st)) : runSA(P, basis, inits[basis], rng, st.budget, ...saArgs(st));
      LIVE = null;
      const lab = Array.from(ev.best.labels);
      configs.push({
        algo, basis, name: `${algo}-${basis === "kmeans" ? "KMeans" : "PAM"}`, k: ev.best.C.length, fit: ev.bestFit, labels: lab,
        time: (performance.now() - t0) / 1000, evals: ev.n, curve: down(ev.hBest), kBest: down(ev.hKBest), kCur: down(ev.hKCur),
        kInit: info.kInit, silInit: info.silInit, kInitBest: info.kInitBest, silInitBest: info.silInitBest,
        initLabels: Array.from(info.initLabels), initBestLabels: Array.from(info.initBestLabels), acceptRate: info.acceptRate,
        ...internal(X, lab), ...external(lab, y)
      });
    });
    progress(plan.length / (plan.length + 1), "pembanding klasik");
    const classic = classicK(P, st.seed, st.gap !== false);
    Object.assign(classic, internal(X, classic.labels), external(classic.labels, y));
    configs.forEach(c => { c.initExt = external(c.initLabels, y); c.initBestExt = external(c.initBestLabels, y); });
    return { Kmax: P.Kmax, k0, n: P.n, p: P.p, configs, classic, pca: pca2(X), seconds: (Date.now() - t00) / 1000 };
  }
  /* UJI KESTABILAN k: menjalankan ulang satu konfigurasi N kali dengan k awal dan seed baru. */
  function rerun(job, progress = () => { }) {
    const { X, settings: st, algo, basis, N } = job, P = makeProblem(X, st.Kmax), out = [];
    for (let r = 0; r < N; r++) {
      progress(r / N, `jalan ${r + 1} dari ${N}`);
      const seed = st.seed + 1000 + r, k0 = RNG(mix(seed, 1)).int(2, P.Kmax + 1), method = st.init === "bawaan" ? defaultInit(basis) : st.init;
      const init = makeInitial(P, k0, method, basis, RNG(mix(seed, 10000, basis === "kmeans" ? 1 : 2)));
      const rng = RNG(mix(seed, algo === "GA" ? 1 : 2, basis === "kmeans" ? 1 : 2));
      const { ev } = algo === "GA" ? runGA(P, basis, init, rng, method, st.budget, ...gaArgs(st)) : runSA(P, basis, init, rng, st.budget, ...saArgs(st));
      out.push({ k: ev.best.C.length, fit: ev.bestFit, k0 });
    }
    return out;
  }
  /* Penyalur pesan: 'analyze' atau 'rerun'. */
  function handle(msg, progress) { if (msg.type === "analyze") return analyze(msg, progress); if (msg.type === "rerun") return rerun(msg, progress); throw new Error("jenis tugas tidak dikenal"); }
  return { handle, generateScenario, SCENARIOS, silhouette, makeProblem, pca2, RNG, mix };
})();
if (typeof self !== "undefined" && typeof window === "undefined" && typeof module === "undefined") {
  self.onmessage = e => {
    try { const r = ENGINE.handle(e.data, (f, l, live) => self.postMessage({ type: "progress", frac: f, label: l, live })); self.postMessage({ type: "done", id: e.data.id, result: r }); }
    catch (err) { self.postMessage({ type: "error", id: e.data.id, message: String(err && err.message || err) }); }
  };
}
if (typeof module !== "undefined") module.exports = ENGINE;
