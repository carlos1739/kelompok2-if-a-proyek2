---
title: Prediksi Kesegaran Buah
emoji: 🍎
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
app_file: gradio_app.py
python_version: '3.12'
---

# Web Python Prediksi Kesegaran Buah

Satu aplikasi Gradio menyediakan antarmuka web dan inferensi model EfficientNetB0
untuk 16 kelas buah Segar/Busuk. Model tidak dilatih ulang. Angka 98,74% yang
ditampilkan adalah akurasi validation dari eksperimen, bukan akurasi test.

## Menjalankan lokal

Dari root repository di PowerShell:

```powershell
py -3.11 -m venv .venv-backend
.\.venv-backend\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python backend\gradio_app.py
```

Buka alamat lokal yang dicetak Gradio (umumnya `http://127.0.0.1:7860`).
Aplikasi mencari model di
`models/efficientnetb0_finetune_terbaik.keras` dari root repository.

## Deploy ke Hugging Face

1. Buat Space baru dengan SDK **Gradio**. Untuk akun gratis, pilih hardware
   **ZeroGPU** di pengaturan Space jika akun memenuhi syarat Hugging Face.
2. Salin isi folder `backend/` ke root repository Space. Buat folder `models/`
   lalu salin hanya `efficientnetb0_finetune_terbaik.keras` dari folder `models/`
   proyek. Jangan unggah dataset, notebook, `.venv`, ataupun model pembanding.
3. Karena model sekitar 34 MB, gunakan Git LFS saat mengunggah:

   ```powershell
   git lfs install
   git lfs track "*.keras"
   git add .gitattributes models\efficientnetb0_finetune_terbaik.keras
   git add app.py gradio_app.py requirements.txt README.md
   git commit -m "Deploy fruit prediction Gradio app"
   git push
   ```

4. Tunggu proses build Space selesai, lalu buka
   `https://<username>-<nama-space>.hf.space`.

Hugging Face menyediakan Static Spaces gratis, tetapi tidak menjalankan Python.
Untuk Python, akun gratis hanya dapat membuat ZeroGPU Spaces dengan syarat akun
tertentu; lihat [dokumentasi ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu).
Space ini menjalankan inferensi TensorFlow di CPU dan tidak meminta GPU. ZeroGPU
secara resmi lebih berfokus pada Gradio dan ekosistem PyTorch, sehingga
kompatibilitas TensorFlow perlu dipastikan dari hasil build Space. Jika build
gagal atau akun tidak memenuhi syarat, Space CPU/Docker standar bukan pilihan
gratis untuk akun biasa.

## Cara kerja

Gambar diproses sebagai RGB, di-resize ke 224 × 224, lalu dinormalisasi ke
rentang 0–1, sesuai pipeline notebook. UI menampilkan lima kelas teratas beserta
confidence, nama model, dan akurasi validation.

## Pengujian

Dari root repository:

```powershell
python -m unittest discover -s backend\tests -v
```
