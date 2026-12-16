# Brief: Fine-tune model YOLO11 di PC dengan GPU

Halo! Tolong jalankan fine-tune model deteksi kendaraan untuk proyek SmartTraffic CV (deep learning, Binus). Semua kode sudah siap. Kamu hanya perlu menjalankan satu skrip, menunggu sampai selesai, lalu mengirim balik beberapa file. Perkiraan waktu dengan GPU NVIDIA: **sekitar 30 sampai 90 menit**, tergantung GPU.

## Yang akan dikerjakan skrip

Dataset kami tidak punya label kotak (bounding box), hanya label "ringan / sedang / berat" per klip video. Jadi skrip bekerja dalam dua tahap:

1. **Pelabelan otomatis.** Model besar `yolo11x` (guru) memberi label mobil, motor, bus, dan truk pada frame video.
2. **Fine-tune.** Model kecil `yolo11n` dilatih ulang memakai label itu, supaya lebih cocok dengan kamera jalan tol ini.

Hasilnya: file model `yolo11n-traffic.pt` dan angka akurasi (mAP).

## Yang kamu butuhkan

- PC dengan **GPU NVIDIA** (minimal 4 GB VRAM) dan Python 3.10 sampai 3.12
- Koneksi internet (model `yolo11x.pt`, sekitar 110 MB, diunduh otomatis)
- Folder proyek dari saya, berisi:
  - `scripts/`, `traffic/`, `requirements.txt`, `yolo11n.pt`
  - `archive.zip` (dataset, 63 MB)
  - folder `video/` yang berisi subfolder `2/` dengan 100 file `.mp4` (dari `videos.zip`)

Struktur folder harus seperti ini:

```
SmartTraffic/
├── archive.zip
├── yolo11n.pt
├── requirements.txt
├── scripts/finetune.py
├── scripts/compare_models.py
├── traffic/...
└── video/2/MVI_20011.mp4 ... (100 file .mp4)
```

## Langkah-langkah

Buka terminal di folder proyek, lalu jalankan:

**1. Buat environment dan pasang paket**
```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# Linux / Mac:    source .venv/bin/activate
pip install -r requirements.txt
```

**2. Pasang PyTorch versi GPU (CUDA).** Ini langkah yang paling sering terlewat. Ambil perintah yang cocok dari https://pytorch.org/get-started/locally/ (pilih Pip, CUDA). Contohnya:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

**3. Cek GPU terbaca.** Hasilnya harus `True`:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Kalau `False`, PyTorch yang terpasang versi CPU. Ulangi langkah 2 dan jangan lanjut dulu.

**4. Jalankan fine-tune**
```bash
python scripts/finetune.py --archive archive.zip --teacher yolo11x.pt --work runs/finetune_data --stride 4 --hd-stride 25 --epochs 50 --imgsz 640 --device 0
```

Penjelasan singkat:
- `--device 0` memakai GPU pertama.
- `--stride 4 --hd-stride 25` mengambil sebagian frame saja, sekitar 8.700 frame. Ini sama dengan yang saya pakai, supaya hasilnya bisa dibandingkan.
- `--epochs 50 --imgsz 640` adalah pengaturan penuh. Kalau GPU kecil dan muncul error "out of memory", ubah `--imgsz` ke `416`, dan kalau masih error tambahkan `--batch 16` (atau `8`) ke perintah.

Proses berjalan dalam dua bagian dan **keduanya otomatis**:
- *Pelabelan* (puluhan menit di GPU): akan tertulis banyak baris `ext header missing`. Itu normal, bukan error.
- *Pelatihan*: ada progress bar per epoch.

Kalau berhenti di tengah pelabelan, jalankan lagi perintah yang sama. Pelabelan akan diulang dari awal. Kalau berhenti saat pelatihan, label sudah tersimpan dan tidak diulang.

**5. Bandingkan sebelum dan sesudah fine-tune**
```bash
python scripts/compare_models.py --work runs/finetune_data --tuned yolo11n-traffic.pt --imgsz 640 --device 0
```
Perintah ini mencetak sebuah tabel. **Copy seluruh tabelnya**.

## Yang harus dikirim balik ke saya

1. **`yolo11n-traffic.pt`**, file model hasil fine-tune (sekitar 5 MB), ada di folder proyek.
2. **Tabel hasil dari langkah 5** (copy dari terminal), dan juga baris ini dari akhir langkah 4:
   `fine-tuned  mAP50=...  mAP50-95=...`
3. **`runs/finetune/results.csv`**, riwayat tiap epoch, untuk grafik di laporan.
4. **Info PC** (satu baris): tipe GPU, VRAM, dan berapa lama total prosesnya.

Kirim lewat Drive, WhatsApp, atau cara lain yang kamu suka.

## Kalau ada masalah

| Gejala | Penyebab dan solusi |
| --- | --- |
| `torch.cuda.is_available()` bernilai `False` | PyTorch versi CPU terpasang. Ulangi langkah 2 dengan perintah dari pytorch.org. |
| `CUDA out of memory` | Turunkan `--imgsz` ke `416` atau `320`, dan tambahkan `--batch 16` (atau `8`). |
| `No such file: archive.zip` | Jalankan perintah dari dalam folder proyek, dan pastikan `archive.zip` ada di sana. |
| Hanya klip `.avi` yang terpakai, tanpa `.mp4` | Folder `video/` harus ada di folder tempat perintah dijalankan, berisi `.mp4`. |
| Windows: error `workers` atau multiprocessing | Tambahkan `--device 0` dan jalankan lagi. Kalau masih error, ubah `workers=2` menjadi `workers=0` di `scripts/finetune.py`. |
| Unduhan `yolo11x.pt` gagal atau lambat | Unduh manual dari https://github.com/ultralytics/assets/releases dan taruh di folder proyek. |

Terima kasih banyak!
