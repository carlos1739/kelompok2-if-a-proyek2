# Proyek 2 — Klasifikasi Kesegaran Buah

Kelompok **Kelompok 2**, kelas **IF-A**. Proyek ini melanjutkan klasifikasi
16 kelas buah dari Proyek 1 (delapan jenis buah, masing-masing segar/busuk).
Pengembangan yang direncanakan: fine-tuning MobileNetV2, pembanding
EfficientNetB0, serta evaluasi dan Explainable AI sesuai RTM.

## Status saat ini

- `notebooks/proyek2.ipynb` adalah satu notebook utama. Bagian 1–13 berisi
  eksplorasi, praproses, split, dan pipeline bersama; bagian 14–15 memuat
  tuning model dan perbandingan arsitektur. Bagian 16 masih perlu dilengkapi.
  Evaluasi final leave-one-fruit-out Bagian 17 sudah dijalankan; metrik dan
  grafiknya tersimpan di `results/`.
- `models/model_terbaik.keras` adalah baseline dari Proyek 1, bukan model final
  UAS.

## Struktur paket

```text
README.md
requirements-project2.txt
data/
  raw/
    Fruits Dataset.zip     # Salinan dataset khusus Proyek 2
  processed/
    split.csv              # Salinan split Proyek 1
    bobot_kelas.json       # Bobot kelas dari tahap praproses
    gambar_dibuang.csv     # Catatan gambar rusak/duplikat yang dikeluarkan
notebooks/
  proyek2.ipynb            # Satu notebook: EDA/pipeline + area kerja UAS
models/
  model_terbaik.keras      # Baseline MobileNetV2 Proyek 1 (jangan ditimpa)
docs/                      # Draf konsultasi dan rencana video
laporan/                   # Kerangka laporan akhir
results/
  figures/                 # Grafik EDA dan pipeline
  tables/                  # Tabel hasil tuning, evaluasi, dan perbandingan
video/                     # Video akhir (belum tersedia)
```

Folder proyek ini berdiri terpisah dari folder UTS `nyawit_Proyek1`.
Dataset sudah disalin ke `data\raw\Fruits Dataset.zip`, jadi proyek dapat
dijalankan atau dipindahkan tanpa bergantung pada folder UTS. Notebook akan
mengekstrak gambar ke `data\processed\` saat dibutuhkan.

## Anggota dan pembagian kerja

Nama mengikuti daftar di notebook Proyek 1. Mohon cocokkan ejaan dengan data
resmi sebelum pengumpulan; dokumen lama menulis “Percaya Mendrova” dan
“Matthew Rivandy”, berbeda dari ejaan di notebook ini.

| Anggota | Bagian Proyek 2 | Luaran |
|---|---|---|
| Carlos Leonardo J. Dongoran | Integrasi, EDA, input pipeline dan koordinasi | `proyek2.ipynb`, README, integrasi laporan/video |
| Joni Fernando | Fine-tuning MobileNetV2 dan tuning learning rate, dropout, serta jumlah layer backbone yang dibuka | Kerjakan pada bagian 14 `proyek2.ipynb`; isi tabel tuning, simpan model terbaik ke `models/`, dan tulis bagian metode/tuning |
| Matthew Rivandi | Melatih EfficientNetB0 dengan konfigurasi sebanding; membandingkan akurasi, loss, gap train-validation, jumlah parameter, dan waktu latih | Kerjakan pada bagian 15 `proyek2.ipynb`; isi tabel perbandingan dan bagian laporan arsitektur |
| Yohanes Cornelius Willfredi Simanjuntak | Evaluasi akhir test (accuracy, precision, recall, F1, confusion matrix), SHAP dan/atau LIME sesuai RTM, serta analisis kesalahan | Kerjakan pada bagian 16 `proyek2.ipynb`; tambahkan grafik dan bagian laporan evaluasi/XAI menggunakan model terbaik Joni atau Matthew |
| Percaya Mendrofa | Leave-one-fruit-out untuk klasifikasi segar/busuk | Bagian 17 `proyek2.ipynb`; tabel metrik per buah, grafik, dan analisis generalisasi |

Setiap pemilik notebook mengisi hasilnya sendiri dan mengirimkan perubahan
melalui pull request atau folder Drive bersama. Jangan menimpa model baseline.
Hanya koordinator yang menggabungkan versi final setelah notebook terkait
berhasil dijalankan.

## Persiapan data dan model

File yang sudah disiapkan/terverifikasi di paket:

- `data/processed/split.csv` — split stratified yang dipakai Proyek 1.
- `models/model_terbaik.keras` — baseline MobileNetV2 Proyek 1.
- `data/raw/Fruits Dataset.zip` — salinan dataset untuk Proyek 2.

Untuk kerja bersama, unggah folder Proyek 2 ke Drive atau repository kelompok.
Dataset berukuran sekitar 700 MB; bila tidak dikelola dengan Git LFS, jangan
commit ZIP sebagai berkas Git biasa. Notebook, split, dan model baseline sudah
disiapkan di folder Proyek 2.

## Menjalankan di komputer lokal (PowerShell)

Gunakan Python 3.10–3.13 dan ruang disk yang cukup untuk arsip serta hasil
ekstraksi. GPU tidak wajib, tetapi training CNN di CPU dapat berjalan lama.

```powershell
cd "Kelompok 2_IF-A_Proyek2"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-project2.txt
```

Jalankan perintah `cd` tersebut dari folder `latihan python` yang menampung
folder Proyek 2 dan `nyawit_Proyek1`.

Jalankan notebook dari root paket:

```powershell
python -m jupyter notebook
```

Buka `notebooks/proyek2.ipynb` dari root paket. Jalankan Bagian 1–13 untuk
menyiapkan data bersama. Bagian 14–15 berisi tuning dan perbandingan model;
Bagian 16 masih perlu dikerjakan. Evaluasi final Bagian 17 sudah selesai dan
hasilnya tersedia di `results/tables/hasil_leave_one_fruit_out.csv` serta
`results/figures/leave_one_fruit_out_metrik.png`. Untuk membaca tabel dan
grafik tanpa melatih ulang, jalankan sel Bagian 17.1 lalu 17.4. Sel 17.3
menjalankan ulang seluruh pelatihan delapan fold; pada lingkungan yang
menghasilkan hasil ini, prosesnya memerlukan sekitar 3 jam 46 menit. Jalankan
ulang hanya bila perlu mereproduksi evaluasi. Notebook Proyek 1 di folder
`nyawit_Proyek1` tetap terpisah dan tidak perlu diubah untuk menjalankan proyek
ini.

## Menjalankan di Google Colab

1. Unggah folder `Kelompok 2_IF-A_Proyek2` ke Google Drive, lalu pasang Drive
   di Colab. Karena proyek ini sudah dipisah dari repository UTS, jangan
   mengandalkan `git clone` repository `nyawit_Proyek1` untuk mengambil notebook.

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   %cd "/content/drive/MyDrive/Kelompok 2_IF-A_Proyek2"
   %pip install -r requirements-project2.txt
   ```

   Dataset sudah tersedia di `data/raw/Fruits Dataset.zip` dalam folder
   Proyek 2.
2. Pastikan `data/processed/split.csv` dan `models/model_terbaik.keras`
   tersedia di root paket. Aktifkan GPU melalui **Runtime → Change runtime type
   → T4 GPU** bila tersedia.
3. Ubah direktori kerja ke root paket sebelum membuka/menjalankan notebook.
4. Buka satu file `notebooks/proyek2.ipynb`. Jalankan bagian bersama sesuai
   kebutuhan. Hasil final Bagian 17 sudah tersedia; jangan jalankan ulang
   pelatihan delapan fold kecuali ingin mereproduksi evaluasi.

Path relatif di `split.csv` dihitung dari root paket. Bila notebook dijalankan
dari folder lain, ubah working directory ke root paket sebelum mengeksekusi
sel.

## Urutan kerja dan format hasil

Semua bagian Proyek 2 berada dalam `notebooks/proyek2.ipynb`: bagian 14 untuk
Joni, 15 untuk Matthew, 16 untuk Yohanes, dan 17 untuk Percaya. Judul setiap
bagian menandai pemilik dan area pengerjaannya; tiap anggota mengisi dan
menjalankan kodenya sendiri.

Tuning dan pemilihan model hanya menggunakan validation set. Test set dipakai
untuk evaluasi akhir setelah model dipilih; jangan gunakan hasil test untuk
mengubah hyperparameter. Format tabel bersama dan hasil aktual disepakati serta
diisi oleh anggota yang bertanggung jawab. Jangan mencatat angka perkiraan.

## Rencana laporan, presentasi, dan video

Kerangka laporan ada di `laporan/kerangka_laporan.md`; draf pesan konsultasi
topik/arsitektur ada di `docs/draf_konsultasi_dosen.md`. Pesan belum dikirim dan
topik belum dianggap disetujui. Pembagian segmen video dan checklist
penggabungan ada di `docs/rencana_video.md`. Unggah video final ke `video/`
setelah tiap anggota merekam bagiannya.

## Aplikasi web Python

Aplikasi Gradio menyatukan antarmuka web dan inferensi model EfficientNetB0 UAS
dalam satu proses Python. Panduan lokal dan Hugging Face ada di
[backend/](backend/README.md). Folder Flutter lama tetap disimpan, tetapi tidak
diperlukan untuk menjalankan atau men-deploy aplikasi Python ini.

