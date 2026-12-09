# Proyek 2 — Klasifikasi Kesegaran Buah

Kelompok **Kelompok 2**, kelas **IF-A**. Proyek ini melanjutkan klasifikasi
16 kelas buah dari Proyek 1 (delapan jenis buah, masing-masing segar/busuk).
Pengembangan yang direncanakan: fine-tuning MobileNetV2, pembanding
EfficientNetB0, interpretasi LIME/Grad-CAM, dan leave-one-fruit-out untuk
klasifikasi biner segar/busuk.

## Status saat ini

- `notebooks/proyek2.ipynb` adalah satu notebook utama. Bagian 1–13 berisi
  eksplorasi, praproses, split, dan pipeline yang sudah dijalankan; bagian
  14–17 masih area kerja dan belum berisi eksperimen final.
- `models/model_terbaik.keras` adalah baseline dari Proyek 1, bukan model final
  UAS.
- `frontend/` berisi antarmuka Flutter Web. Backend API Proyek 2 belum dibuat,
  jadi frontend belum dapat menghasilkan prediksi Proyek 2 sampai backend
  dihubungkan ke model final.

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
frontend/                  # Flutter Web; backend Proyek 2 belum dibuat
docs/                      # Draf konsultasi dan rencana video
laporan/                   # Kerangka laporan akhir
results/
  figures/                 # Grafik EDA dan pipeline
  tables/                  # Tabel hasil eksperimen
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
| Yohanes Cornelius Willfredi Simanjuntak | Evaluasi akhir test (accuracy, precision, recall, F1, confusion matrix), LIME wajib, Grad-CAM pelengkap, dan analisis kesalahan | Kerjakan pada bagian 16 `proyek2.ipynb`; tambahkan grafik dan bagian laporan evaluasi/XAI menggunakan model terbaik Joni atau Matthew |
| Percaya Mendrofa | Leave-one-fruit-out klasifikasi segar/busuk: latih pada tujuh jenis buah, uji pada buah yang ditahan; buat split dari `split.csv`, cek kebocoran, dan analisis buah tersulit | Kerjakan pada bagian 17 `proyek2.ipynb`; isi tabel hasil generalisasi dan bagian laporan keterbatasan dataset |

Setiap pemilik notebook mengisi hasilnya sendiri dan mengirimkan perubahan
melalui pull request atau folder Drive bersama. Jangan menimpa model baseline.
Hanya koordinator yang menggabungkan versi final setelah notebook terkait
berhasil dijalankan.

**Aturan eksperimen LOFO:** evaluasi dilakukan delapan kali, setiap iterasi
menahan satu jenis buah sebagai test (kedua label segar/busuk tetap ada), dan
melatih hanya pada tujuh jenis lainnya. Gambar dari jenis buah yang ditahan
tidak boleh masuk train maupun validation pada iterasi itu. Model LOFO
terpisah dari model 16-kelas dan tidak menggantikan evaluasi test final.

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

Buka `notebooks/proyek2.ipynb` dari root paket. Bagian 1–13 memuat EDA,
praproses, dan pipeline bersama. Bagian 14–17 adalah area kerja yang masih
kosong; tambahkan dan jalankan eksperimen di bagian yang sesuai pembagian
tugas. Jangan menganggap notebook sudah menghasilkan model Proyek 2 sebelum
bagian tersebut diimplementasikan. Notebook Proyek 1 di folder `nyawit_Proyek1`
tetap terpisah dan tidak perlu diubah untuk menjalankan proyek ini.

## Frontend demo (Flutter Web)

Frontend berada di `frontend/`. Antarmuka dibuat dengan Flutter Web: pengguna
memilih gambar, mengirimkannya ke API melalui `POST /api/predict`, lalu melihat
tiga prediksi teratas. Aplikasi juga menyediakan riwayat lokal dan unduhan CSV.
Frontend tidak menjalankan model sendiri; backend/API Proyek 2 memang belum
dibuat dan akan ditambahkan setelah model serta format API ditetapkan.

Untuk memeriksa tampilan lokal tanpa backend, jalankan aplikasi Flutter:

```powershell
cd frontend
flutter pub get
flutter run -d chrome --web-port 5001
```

Tanpa backend, fitur pemilihan/pratinjau gambar dapat diperiksa tetapi prediksi
belum tersedia. Setelah API Proyek 2 siap, jalankan dengan
`--dart-define=API_BASE_URL=<alamat-api>` sesuai petunjuk di
[frontend/README.md](frontend/README.md).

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
   kebutuhan, lalu kerjakan bagian 14–17 sesuai pembagian tugas.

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

## Daftar sebelum pengumpulan

- [ ] Dosen menyetujui topik, dataset, arsitektur, dan rencana eksperimen.
- [ ] Bagian 1–13 notebook berjalan pada data yang sama dan output tidak tertukar.
- [ ] Model final dipilih berdasarkan validation; evaluasi test tercatat sekali.
- [ ] README, laporan ilmiah, pembagian tugas, dan interpretasi dilengkapi.
- [ ] Setiap anggota muncul dan menjelaskan kontribusinya dalam video.
- [ ] Pastikan identitas/ejaan anggota benar; isi semua bagian yang masih kosong.
- [ ] Paket akhir bernama `Kelompok 2_IF-A_Proyek2`.
