# ClusterEvolve

**Penentuan Jumlah Cluster Optimal dengan Genetic Algorithm dan Simulated Annealing Berbasis K-Means dan PAM**

Proyek akhir mata kuliah Komputasi Statistika Intensif, Program Magister Statistika ITS.
Disusun oleh **Agustina Dwi Hartati** (NRP 3006252007) · Dosen pengampu **Dr. Irhamah, S.Si., M.Si.**

- Repositori: https://github.com/[username]/clusterevolve
- Aplikasi web (GitHub Pages): https://[username].github.io/clusterevolve/
- Aplikasi Streamlit: https://[nama-app].streamlit.app

## Ringkasan

Jumlah cluster k biasanya ditentukan dengan mencoba banyak nilai k (Elbow, Gap statistic, Silhouette sweep).
Di proyek ini **k dicari bersama pusat cluster** dengan dua metaheuristik:

- **Genetic Algorithm (GA)**: populasi 50 solusi, seleksi turnamen 3, crossover pc = 0,8, mutasi k pm = 0,1, elitisme 1.
- **Simulated Annealing (SA)**: satu solusi, gerakan geser/tambah/hapus/gabung/pecah, kriteria Metropolis,
  T0 = 1, pendinginan geometris α = 0,95, 20 iterasi per suhu.

Pusat cluster dihitung dengan **basis K-Means** (pusat = rata-rata) atau **basis PAM** (pusat = medoid), sehingga ada
4 konfigurasi: GA-KMeans, GA-PAM, SA-KMeans, SA-PAM. Fungsi objektifnya **rata-rata Silhouette**, dan kriteria
penghentiannya **3.000 evaluasi fungsi objektif**. Metode diuji pada data simulasi S1–S4, instance benchmark SIPU,
dan data nyata Wine (30 replikasi), lalu modelnya dipakai di aplikasi web yang menampilkan jumlah
kelompok yang direkomendasikan, alternatifnya, dan ciri setiap kelompok untuk data pengguna.

## Struktur repositori

```
README.md                         berkas ini
requirements.txt                  paket Python yang dibutuhkan
notebook/
  ClusterEvolve_analisis.ipynb    notebook analisis lengkap (teori singkat, kode berkomentar, output, interpretasi)
  ClusterEvolve_analisis.py       versi skrip dari notebook yang sama
data/
  wine.csv                        data nyata Wine (178 × 13, kolom Kultivar = label asli)
  s1–s4, unbalance .data.gz       instance benchmark SIPU beserta label (.labels0.gz)
docs/                             aplikasi web ClusterEvolve (diterbitkan lewat GitHub Pages)
  index.html                      aplikasi: jumlah kelompok, rekomendasi k, ciri setiap kelompok, unduh hasil
  assets/engine.js                mesin algoritma JavaScript (GA, SA, basis K-Means/PAM, Silhouette, pembanding klasik)
  data/wine.json                  data contoh Wine
streamlit/                        versi Streamlit dari aplikasi (Python, memakai mesin yang sama dengan notebook)
  app.py                          halaman aplikasi dengan proses pencarian langsung
  core.py                         mesin GA/SA, basis K-Means/PAM, Silhouette, pembanding klasik
  data/wine.csv, requirements.txt, .streamlit/config.toml
```

## Cara menjalankan notebook

**Di komputer sendiri**

```bash
pip install -r requirements.txt
cd notebook
jupyter notebook ClusterEvolve_analisis.ipynb     # lalu Run All
# atau sebagai skrip, dari folder utama:  python notebook/ClusterEvolve_analisis.py
```

Data dibaca otomatis dari folder `data/`. Jalan penuh (30 replikasi) sekitar 25–40 menit dengan 4 CPU.
Untuk uji jalan cepat (±3–5 menit), ubah `MODE_CEPAT = True` di bagian 0.2. Hasil disimpan di folder `hasil/`.

**Di Kaggle**: *File → Import Notebook*, tambahkan dataset `agustinadwihartati/datset` lewat *Add Input*, lalu *Run All*.

## Cara menjalankan aplikasi

- **Online:** buka tautan aplikasi web di atas.
- **Lokal:** `cd docs` lalu `python -m http.server 8000`, buka `http://localhost:8000`.
- **Menerbitkan sendiri:** unggah repositori ke GitHub, buka *Settings → Pages*, pilih branch `main` dan folder `/docs`.
- **Versi Streamlit (lokal):** `cd streamlit`, `pip install -r requirements.txt`, lalu `streamlit run app.py`.
- **Versi Streamlit (online):** di https://share.streamlit.io pilih repositori ini dan file `streamlit/app.py`, lalu *Deploy*.

## Pustaka utama

- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65.
- Holland, J. H. (1975). *Adaptation in natural and artificial systems*. University of Michigan Press.
- Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science, 220*(4598), 671–680.
- Kaufman, L., & Rousseeuw, P. J. (1990). *Finding groups in data: An introduction to cluster analysis*. Wiley.
- Fränti, P., & Sieranoja, S. (2018). K-means properties on six clustering benchmark datasets. *Applied Intelligence, 48*(12), 4743–4759.

Daftar lengkap ada di bagian Referensi notebook dan di laporan.
