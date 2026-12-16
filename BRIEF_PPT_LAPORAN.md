# Brief PPT dan Laporan: SmartTraffic CV

Dokumen ini adalah bahan untuk membuat presentasi (PPT) dan laporan. Isinya urutan slide, poin yang perlu ditulis, dan alasan pemilihan model beserta hasilnya.

**Tanda `[ISI]`** berarti angka itu belum ada. Isi setelah fine-tune selesai (lihat bagian 6). Semua angka lain di dokumen ini sudah diukur atau dibaca dari kode proyek.

---

## 1. Ringkasan satu paragraf

SmartTraffic CV adalah dashboard analitik lalu lintas berbasis deep learning. Sistem mendeteksi kendaraan di video kamera jalan dengan jaringan saraf konvolusi YOLO11, melacak tiap kendaraan dengan ByteTrack, lalu menghitung kendaraan yang melewati garis, mendeteksi kendaraan lawan arah, menilai tingkat kemacetan (lancar, padat, macet), dan mencatat pelanggaran terobos lampu merah. Semua hasil disimpan lokal di SQLite dan ditampilkan lewat dashboard Streamlit. Model dasar di-fine-tune dengan video jalan tol I-5 Seattle supaya lebih cocok dengan kamera tersebut.

## 2. Urutan slide yang disarankan (sekitar 12 slide)

| # | Slide | Isi utama |
| --- | --- | --- |
| 1 | Judul | SmartTraffic CV: deteksi kendaraan, kemacetan, dan pelanggaran lalu lintas. Nama, kelas, dosen. |
| 2 | Masalah | Kemacetan dan pelanggaran lalu lintas sulit dipantau manual. Kamera sudah ada, tetapi analisisnya masih dikerjakan manusia. |
| 3 | Tujuan | Hitung kendaraan, deteksi lawan arah, deteksi kemacetan, deteksi terobos lampu merah, semuanya dari video. |
| 4 | Alur sistem | Diagram: video, YOLO11 (deteksi), ByteTrack (pelacakan), logika analitik, SQLite, dashboard. Pakai diagram di README. |
| 5 | Dataset | UCSD/WSDOT Traffic Database. Lihat bagian 4. |
| 6 | Kenapa YOLO11n | Lihat bagian 3. Ini slide terpenting untuk argumen. |
| 7 | Fine-tuning | Masalah: dataset tanpa kotak label. Solusi: pseudo-labelling dengan model guru. Lihat bagian 5. |
| 8 | Hasil fine-tune | Tabel sebelum dan sesudah (bagian 6). |
| 9 | Fitur kemacetan | Cara kerja dan akurasi 80% di data uji. |
| 10 | Fitur lampu merah | Garis berhenti, status lampu, aturan pelanggaran. |
| 11 | Demo dashboard | Tangkapan layar atau video singkat. |
| 12 | Keterbatasan dan rencana lanjut | Bagian 8. Kesimpulan. |

Saran desain: satu pesan per slide, banyak gambar (tangkapan layar dashboard, hasil deteksi, diagram alur), sedikit teks. Ambil gambar hasil deteksi dari tab "Analisis video".

## 3. Laporan: kenapa memakai model ini

**Pilihan: YOLO11n (versi nano) dari Ultralytics, dengan bobot awal COCO.**

Alasan, dari yang paling kuat:

1. **Kecepatan.** Sistem lalu lintas butuh respons hampir waktu nyata. Target proyek adalah 35 ms per frame. YOLO adalah detektor satu tahap (single-stage): satu kali jalan lewat jaringan menghasilkan semua kotak. Detektor dua tahap seperti Faster R-CNN lebih akurat di beberapa kasus tetapi jauh lebih lambat.
2. **Ukuran kecil.** Berkas `yolo11n.pt` hanya sekitar 5,6 MB (cek di folder proyek), jadi bisa jalan di CPU atau laptop biasa, dan bisa dipasang di perangkat tepi (kamera pinggir jalan).
3. **Sudah mengenal kendaraan.** Model COCO sudah punya kelas mobil, motor, bus, dan truk. Ini membuat hasil langsung berguna tanpa data berlabel dari nol.
4. **Pelacakan bawaan.** Ultralytics menyediakan ByteTrack langsung di fungsi `model.track`, sehingga deteksi dan pelacakan terhubung dengan sedikit kode. Pelacakan wajib ada supaya satu kendaraan tidak dihitung berkali-kali.
5. **Mudah di-fine-tune.** Satu perintah melatih ulang model, dan formatnya sederhana.

Perbandingan singkat untuk slide (angka COCO dari dokumentasi Ultralytics; **cek ulang di docs.ultralytics.com/models/yolo11 sebelum dikutip**):

| Model | Ukuran | Akurasi (mAP50-95 COCO) | Kecepatan | Catatan |
| --- | --- | --- | --- | --- |
| YOLO11n (dipakai) | kecil | sekitar 39 | tercepat | cocok untuk waktu nyata dan CPU |
| YOLO11x (dipakai sebagai guru) | besar | sekitar 55 | jauh lebih lambat | akurat, dipakai hanya untuk memberi label |
| Faster R-CNN | besar | sebanding | lambat | dua tahap, kurang cocok untuk waktu nyata |

**Kenapa perlu di-fine-tune** (ini jawaban untuk "kenapa tidak pakai model COCO saja"):

- Model COCO dilatih dengan foto umum yang tajam. Data kita adalah video **resolusi rendah (320x240) dari kamera tetap tahun 2004**, dengan hujan, tetes air di lensa, dan sudut pandang jalan tol.
- Domain yang berbeda biasanya menurunkan akurasi. Fine-tuning (transfer learning) memakai bobot COCO sebagai titik awal, lalu menyesuaikannya dengan kamera ini.
- Kelas diperkecil dari 80 menjadi 4 (mobil, motor, bus, truk), yang membuat model fokus dan mengurangi deteksi keliru ke kelas yang tidak relevan.

**Kenapa pseudo-labelling dan bukan label manual:** dataset hanya punya label tingkat klip (ringan, sedang, berat), tanpa kotak kendaraan. Memberi kotak manual pada ribuan frame terlalu mahal untuk proyek kuliah. Maka model besar (`yolo11x`) memberi label otomatis (distilasi pengetahuan), dan model kecil belajar menirunya. Kekurangannya dibahas di bagian 8.

## 4. Laporan: dataset

- **Sumber:** UCSD / Washington State DOT Traffic Database (A. Chan dan N. Vasconcelos, CVPR 2005 dan IEEE Intelligent Vehicles Symposium 2005). Berkas `archive.zip`.
- **Isi:** 254 klip video pendek (sekitar 50 frame, 320x240), jalan tol I-5 arah selatan di Seattle, kamera tetap, direkam 5 sampai 6 Agustus 2004.
- **Label:** tingkat kemacetan per klip: ringan (lancar), sedang (kecepatan turun), berat (berhenti atau sangat lambat). Ada juga metadata cuaca (cerah, mendung, hujan) dan catatan seperti tetes air di lensa.
- **Catatan teknis:** frame pertama tiap klip rusak (tercampur sinyal video lain), jadi dilewati.
- **Yang tidak ada:** kotak pembatas kendaraan. Karena itu dataset ini tidak bisa dipakai untuk melatih detektor secara langsung.
- **Data tambahan:** 100 klip `.mp4` beresolusi 960x540 (berkas `MVI_*`) di `video/2/`, yang lebih tajam dan ikut dipakai untuk fine-tune. **Isi sumber dan lisensinya di sini: `[ISI]`** (cek asalnya sebelum dicantumkan di laporan).

## 5. Laporan: metode fine-tuning

1. Ambil frame dari klip `.avi` (tiap frame ke-4) dan klip `.mp4` (tiap frame ke-25). Hasilnya 7.011 frame latih dan 1.750 frame validasi.
2. Model guru `yolo11x` (kepercayaan minimal 0,4) memberi kotak untuk mobil, motor, bus, dan truk. Hasilnya disimpan dalam format YOLO.
3. Data **dibagi per klip** (80% latih, 20% validasi, seed tetap). Alasan: frame dari satu klip hampir kembar, jadi kalau dibagi per frame, jawaban "bocor" ke data validasi dan skor jadi terlalu bagus.
4. `yolo11n` dilatih ulang dari bobot COCO. Pengaturan penuh: 50 epoch, ukuran gambar 640, batch 32, berhenti dini bila tidak membaik 10 epoch.
5. Hasil dievaluasi pada klip validasi yang tidak pernah dilihat saat latihan.

Skrip: `scripts/finetune.py` (latih) dan `scripts/compare_models.py` (bandingkan sebelum dan sesudah).

## 6. Laporan: hasil setelah fine-tune

**Status saat dokumen ini ditulis:** fine-tune belum selesai. Sebuah percobaan di Mac gagal karena bug GPU Apple (MPS), lalu dilanjutkan di CPU. Versi lengkap (50 epoch) direncanakan di PC teman dengan GPU NVIDIA. Lihat `BRIEF_FINETUNE_TEMAN.md`.

Tabel yang harus diisi, dihasilkan oleh `compare_models.py`:

| Model | Precision | Recall | mAP50 | mAP50-95 | Inferensi (ms/gambar) |
| --- | --- | --- | --- | --- | --- |
| yolo11n.pt (COCO, sebelum) | `[ISI]` | `[ISI]` | `[ISI]` | `[ISI]` | `[ISI]` |
| yolo11n-traffic.pt (sesudah) | `[ISI]` | `[ISI]` | `[ISI]` | `[ISI]` | `[ISI]` |

Tambahkan juga: mAP per kelas (mobil, motor, bus, truk), dan grafik loss atau mAP tiap epoch dari `runs/finetune/results.csv`.

**Cara membaca hasil (wajib ditulis di laporan agar jujur):** label validasi berasal dari model guru, bukan dari manusia. Jadi mAP mengukur seberapa baik model kecil **meniru** model besar pada kamera ini, bukan akurasi sebenarnya terhadap kenyataan. Kalau ada waktu, beri label manual pada sekitar 100 frame validasi dan hitung mAP sungguhan. Itu akan membuat laporan jauh lebih kuat.

**Sudah ada hasil terukur: akurasi deteksi kemacetan**

Dataset punya label ringan/sedang/berat, jadi fitur kemacetan bisa diuji langsung terhadap label manusia (`scripts/eval_congestion.py`):

| Tahap | Akurasi | Data |
| --- | --- | --- |
| Ambang tebakan awal | 63% | 60 klip |
| Sebelum penyetelan ambang | 65% | separuh uji dari 120 klip |
| Sesudah penyetelan ambang | **80%** | separuh uji yang sama, tidak dipakai untuk menyetel |

Tebakan acak untuk 3 kelas hanya 33%. Pengujian ini memakai model COCO bawaan (`yolo11n.pt`), dan bisa diulang dengan model hasil fine-tune: `[ISI]`. Kesalahan terbanyak awalnya adalah klip "sedang" yang dinilai macet.

## 7. Fitur yang bisa didemokan

| Fitur | Cara kerja singkat |
| --- | --- |
| Hitung kendaraan | Pusat kotak kendaraan melewati garis. Tiap ID kendaraan dihitung satu kali. |
| Lawan arah | Arah gerak 8 posisi terakhir dibandingkan arah resmi (sudut > sekitar 110 derajat, gerak minimal 12 piksel). |
| Kemacetan | Jumlah kendaraan, kecepatan median, dan okupansi jalan, dihaluskan 15 frame. Tiga kelas: lancar, padat, macet. |
| Terobos lampu merah | Kendaraan melewati garis berhenti searah lalu lintas saat lampu merah. Status lampu manual atau dibaca dari warna di kotak yang ditandai. Snapshot bukti disimpan. |
| Dashboard | Ringkasan, video langsung, riwayat kemacetan, bukti pelanggaran, rekap harian dan per jam. |

Tangkapan layar yang perlu diambil: tab Ringkasan, tab Analisis video (dengan status LALU LINTAS dan LAMPU), tab Kemacetan, tab Pelanggaran.

## 8. Keterbatasan (tulis jujur, ini nilai tambah)

- **Label guru, bukan manusia.** mAP mengukur kemiripan dengan model guru. Kesalahan guru ikut diwarisi model kecil.
- **Satu kamera, data 2004, resolusi rendah.** Hasil belum tentu berlaku di kamera lain.
- **Fitur lampu merah belum diuji pada persimpangan sungguhan.** Dataset hanya jalan tol tanpa lampu, jadi fitur ini baru diuji dengan status lampu manual pada klip jalan tol. Deteksi warna otomatis butuh lampu yang jelas terlihat.
- **Kemacetan dinilai untuk seluruh pandangan kamera**, tidak per lajur, dan hanya divalidasi pada level klip.
- **Lawan arah** adalah heuristik arah gerak di gambar, bukan geometri lajur yang dikalibrasi.
- **Target proyek 85% mAP dan 35 ms per frame** belum terbukti. Butuh data berlabel manual dan perangkat keras target.
- **Belum ada:** pembacaan plat nomor (ALPR), sinkronisasi cloud, layanan multi-kamera.

## 9. Rencana lanjutan (untuk slide penutup)

1. Beri label manual pada sebagian frame untuk evaluasi yang sebenarnya.
2. Uji pada rekaman persimpangan dengan lampu lalu lintas.
3. Kalibrasi lajur supaya lawan arah dan kemacetan dinilai per lajur.
4. Ekspor model ke ONNX atau TensorRT untuk mengukur kecepatan di perangkat tepi.
5. Tambah pembacaan plat nomor untuk bukti pelanggaran.

## 10. Daftar pustaka yang bisa dikutip

- A. B. Chan dan N. Vasconcelos, "Probabilistic Kernels for the Classification of Auto-Regressive Visual Processes", CVPR 2005.
- A. B. Chan dan N. Vasconcelos, "Classification and Retrieval of Traffic Video using Auto-Regressive Stochastic Processes", IEEE Intelligent Vehicles Symposium 2005.
- Ultralytics YOLO11, dokumentasi: https://docs.ultralytics.com
- Zhang dkk., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022.
- Lin dkk., "Microsoft COCO: Common Objects in Context", ECCV 2014.
- Hinton dkk., "Distilling the Knowledge in a Neural Network", 2015 (dasar pseudo-labelling dengan model guru).

Video dari Washington State Department of Transportation, dipakai sesuai catatan di `README_TRAFFICDB`: wajib mengutip makalah [1] di atas bila dataset dipakai.
