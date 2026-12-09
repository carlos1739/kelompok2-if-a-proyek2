# Kerangka laporan ilmiah Proyek 2

> Kerangka ini belum menjadi laporan final. Isi hasil dan kesimpulan hanya
> setelah eksperimen selesai dan diverifikasi.

## Judul

Klasifikasi Kesegaran Buah Menggunakan Transfer Learning dan Explainable AI

## Abstrak

Tuliskan masalah, dataset, arsitektur yang diuji, metode evaluasi, hasil
terverifikasi, dan kesimpulan (150–250 kata).

## 1. Pendahuluan

Latar belakang, rumusan masalah, tujuan, dan kontribusi.

## 2. Dataset dan metode

- Dataset 16 kelas, sumber dan lisensi/atribusi.
- Pembersihan dan split stratified yang dipakai bersama.
- Augmentasi yang digunakan hanya pada training.
- MobileNetV2 fine-tuning dan tuning learning rate, dropout, serta jumlah
  layer backbone yang dibuka; EfficientNetB0 dengan konfigurasi pembanding.
- Konfigurasi eksperimen dan perangkat yang digunakan.
- Metrik validation/test, LIME wajib, Grad-CAM pelengkap, serta protokol
  leave-one-fruit-out untuk klasifikasi biner segar/busuk.

## 3. Hasil

Isi tabel perbandingan dari `results/tables/hasil_eksperimen.csv`. Laporkan
accuracy, macro precision/recall/F1, confusion matrix, dan hasil model yang
dipilih. Jangan menyalin angka dari notebook Proyek 1 sebagai hasil Proyek 2.

## 4. Interpretasi dan diskusi

Bahas kesalahan kelas, contoh LIME/Grad-CAM, perbedaan arsitektur, hasil
leave-one-fruit-out dan buah yang paling sulit digeneralisasi, keterbatasan
dataset, serta potensi bias interpretasi.

## 5. Kesimpulan dan pekerjaan lanjutan

Simpulkan hanya berdasarkan hasil terukur. GAN/LLM dapat dibahas sebagai arah
lanjutan opsional bila relevan.

## Kontribusi anggota

Lengkapi sesuai pembagian kerja pada README setelah seluruh anggota mengonfirmasi
kontribusinya.

## Referensi

Cantumkan sumber dataset, dokumentasi TensorFlow/Keras, MobileNetV2,
EfficientNet, LIME, serta pustaka mata kuliah.
