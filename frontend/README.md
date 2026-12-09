# Frontend Proyek 2 — Flutter Web

Frontend ini menyalin aplikasi Flutter Web dari Proyek 1 agar proyek UAS punya
antarmuka demo sendiri. Pengguna dapat memilih gambar, melihat pratinjau,
mengirim gambar ke API klasifikasi, melihat tiga prediksi teratas, menyimpan
riwayat lokal, dan mengunduh hasil sebagai CSV.

## Cara kerja

1. Flutter membaca file gambar yang dipilih pengguna.
2. Frontend mengirimkannya sebagai multipart `file` ke `POST /api/predict`.
3. API mengembalikan nama model, akurasi validasi (jika tersedia), dan
   `top_predictions`; frontend menampilkan hasilnya.
4. Riwayat yang disimpan di browser hanya berisi nama file dan hasil prediksi,
   bukan gambar yang diunggah.

Frontend tidak menjalankan model secara langsung. Backend/API Proyek 2 belum
dibuat; frontend saat ini hanya menyiapkan antarmukanya. API mendatang perlu
memakai model Proyek 2 dan menyediakan kontrak `POST /api/predict` dengan field
multipart `file`. Jangan hubungkan API Proyek 1 untuk demo hasil UAS, karena
prediksinya berasal dari baseline UTS.

## Menjalankan

Dari folder proyek Proyek 2:

```powershell
cd frontend
flutter pub get
flutter run -d chrome --web-port 5001
```

Tanpa backend, perintah ini hanya menjalankan antarmuka; permintaan prediksi
akan gagal sampai API tersedia. Setelah API Proyek 2 siap, tambahkan
`--dart-define=API_BASE_URL=<alamat-api>` ke perintah di atas. Jika API tidak
berada di origin yang sama, backend perlu mengizinkan origin frontend melalui
CORS.

Verifikasi dari folder `frontend`:

```powershell
flutter analyze
flutter test
flutter build web --release
```

Jangan menyatakan hasil prediksi uji sementara sebagai hasil eksperimen
Proyek 2. Model final harus dipilih berdasarkan validation set dan dievaluasi
secara terpisah sesuai protokol proyek.
