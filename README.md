# P12 SEA-RAFT — Koreksi Selektif dengan Uji Konsistensi Maju–Balik

Kode proyek akhir Deep Learning S1 TIF-A (FILKOM UB), paket **P12 SEA-RAFT**.

Tim: Muhammad Fathan Nur Ramadhana (225150207111059), Muhammad Fawwaz Bazily (245150201111005),
Arkhan Zufar Rubiono (245150207111001).

Program ini menjalankan SEA-RAFT (Wang dkk., ECCV 2024) dua arah pada MPI-Sintel. Dari kedua arah itu,
program menghitung jarak pulang-pergi `d(x) = ||f(x) + b(x + f(x))||` untuk setiap piksel. Piksel dengan
`d(x)` di atas ambang `τ` diganti dengan median gerak tetangga 3×3 yang lolos uji, asalkan tetangga itu
berjumlah minimal tiga. Hasilnya dibandingkan dengan SEA-RAFT asli dan dengan filter median 3×3 yang
diterapkan ke semua piksel.

## Struktur

```
fbcheck/consistency.py     # residual pulang-pergi, median selektif, median global (NumPy)
fbcheck/metrics.py         # EPE, wilayah gerak besar (s40+), oklusi, batas gerak
fbcheck/sintel.py          # pembaca Sintel + pembagian validasi/uji per adegan
fbcheck/searaft_wrapper.py # inferensi SEA-RAFT (meniru calc_flow di custom.py penulis)
fbcheck/viz.py             # gambar residual, mask koreksi, peta galat
run_experiment.py          # skrip utama
tests/                     # uji unit + uji ujung-ke-ujung dengan Sintel tiruan (tanpa GPU)
notebooks/P12_SEA_RAFT_Colab.ipynb
```

## Cara paling mudah: Google Colab

Buka `notebooks/P12_SEA_RAFT_Colab.ipynb` di Colab, pilih **Runtime → Change runtime type → T4 GPU**,
lalu jalankan semua sel dari atas. Notebook akan:

1. mengunduh SEA-RAFT dan dependensinya;
2. menjalankan contoh `custom.py` dari penulis;
3. mengunduh MPI-Sintel (sekitar 5 GB);
4. menjalankan uji kode;
5. menjalankan eksperimen validasi;
6. mengemas hasil ke `hasil_tahap2.zip`.

## Menjalankan secara manual

```bash
git clone https://github.com/princeton-vl/SEA-RAFT.git
pip install einops huggingface_hub h5py tensorboard   # torch, opencv, scipy, matplotlib sudah ada di Colab
wget http://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip   # mirror: http://sintel.cs.washington.edu/MPI-Sintel-complete.zip
mkdir -p Sintel && unzip -q MPI-Sintel-complete.zip -x "test/*" -d Sintel

# Tahap 2: validasi (memilih ambang τ, menghasilkan results/val/tau.json)
python run_experiment.py --sintel_root Sintel --split val \
    --searaft_dir SEA-RAFT --cfg config/eval/sintel-M.json \
    --url MemorySlices/Tartan-C-T432x960-M --device cuda --out results/val

# Uji cepat (setiap pasangan ke-5)
python run_experiment.py --sintel_root Sintel --split val --stride 5 --out results/val_cepat

# Hanya SEA-RAFT asli dan median global (modul koreksi dimatikan)
python run_experiment.py --sintel_root Sintel --split val --no_correction --out results/val_asli

# Tahap 3: uji akhir dengan ambang yang sudah dibekukan dari validasi
python run_experiment.py --sintel_root Sintel --split test \
    --tau_file results/val/tau.json --out results/test

# Uji kode tanpa GPU dan tanpa model
python -m pytest -q
```

## Pengaturan penting

- **Checkpoint:** `MemorySlices/Tartan-C-T432x960-M`. Ini tahap C+T pada `scripts/train.sh` penulis.
  Checkpoint ini dipakai karena belum dilatih dengan Sintel. Checkpoint berlabel `TSKH` tidak dipakai
  karena tahap tersebut ikut melatih model dengan Sintel. Konfigurasi yang dipakai adalah
  `config/eval/sintel-M.json`. Gerak maju dan gerak balik dihitung dengan checkpoint yang sama.
- **Data:** set training MPI-Sintel, pass *clean* dan *final*. Pembagiannya per adegan, sehingga klip dari
  video yang sama tidak tersebar ke validasi dan uji.
  - Validasi: alley, bamboo, mountain, temple (7 sekuens).
  - Uji: ambush, bandage, cave, market, shaman, sleeping (16 sekuens).
- **Ambang:** kandidat `τ ∈ {0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20}` px. Ambang dipilih berdasarkan
  EPE semua piksel terendah pada validasi (clean dan final digabung, berbobot piksel), lalu dibekukan
  di `tau.json`.
- **Metrik:**
  - EPE pada piksel acuan valid (tanpa piksel yang ditandai di masker `invalid` Sintel);
  - EPE gerak besar (|acuan| > 40 px/bingkai, setara s40+);
  - EPE wilayah teroklusi, tidak teroklusi, dan dekat batas gerak;
  - persentase piksel yang berubah;
  - waktu inferensi maju, inferensi balik, residual, dan koreksi.
- **Piksel yang tujuannya keluar bingkai** ditandai sebagai pemeriksaan tidak valid. Aliran majunya
  dipertahankan, dan piksel itu tidak dihitung sebagai tetangga konsisten.

## Keluaran (`results/<split>/`)

| Berkas | Isi |
|---|---|
| `results.md` | Tabel 1 (perbandingan metode), Tabel 2 (pengaruh ambang dan pemeriksaan premis), Tabel 3 (EPE per wilayah), uji berpasangan |
| `summary.json` | semua angka di atas dalam bentuk mesin |
| `per_pair.csv`, `per_variant.csv` | EPE dan waktu per pasangan bingkai |
| `tau.json` | ambang terpilih (khusus validasi) |
| `env.json` | versi PyTorch/CUDA, GPU, commit SEA-RAFT, konfigurasi, checkpoint, pembagian data |
| `figures/` | grafik sensitivitas ambang dan gambar contoh: bingkai, acuan, aliran asli, aliran terkoreksi, residual, mask koreksi, peta galat, dan selisih galat |

Kode SEA-RAFT berlisensi BSD-3-Clause milik penulisnya. MPI-Sintel tunduk pada ketentuan dari situs resminya.
