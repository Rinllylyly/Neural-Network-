# Neural Network

Klasifikasi dengan neural network (MLP) modular memakai PyTorch, plus versi
NumPy dengan backpropagation manual untuk belajar.

## Fitur

- Hidden layer bebas, aktivasi ReLU / GELU / Sigmoid / Softmax, Dropout, BatchNorm
- Adam dan SGD, scheduler (`step`, `plateau`, `cosine`), early stopping
- MNIST, CIFAR-10, CSV, NumPy, dan folder gambar
- Accuracy, precision, recall, F1, confusion matrix, grafik, diagram arsitektur
- Checkpoint `.pth`, resume training, CUDA / Apple MPS / CPU

## Instalasi

Butuh Python 3.10 atau lebih baru.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Untuk GPU CUDA, pasang build PyTorch yang sesuai lebih dulu:
<https://pytorch.org/get-started/locally/>.

## Eksperimen MNIST

```bash
python -m nnproject train --config configs/mnist.yaml
```

Data diunduh otomatis ke `data/`. Hasil ada di `runs/mnist/`:

| File | Isi |
|---|---|
| `model.pth` | model dengan validation loss terbaik |
| `best.pth`, `last.pth` | checkpoint lengkap (termasuk state optimizer) |
| `history.csv`, `history.png` | loss, accuracy, learning rate, waktu per epoch |
| `metrics.json` | accuracy, precision, recall, F1 pada test set |
| `confusion_matrix.png`, `predictions.png`, `architecture.png` | visualisasi |

## Perintah lain

```bash
# Ubah pengaturan dari command line
python -m nnproject train --config configs/mnist.yaml \
  --hidden-sizes 512 256 128 --activation gelu --batch-size 64 --lr 0.0005 --epochs 20

# CIFAR-10
python -m nnproject train --config configs/cifar10.yaml

# Lanjutkan training (--epochs adalah total, bukan tambahan)
python -m nnproject train --resume runs/mnist/last.pth --epochs 20

# Evaluasi dan prediksi
python -m nnproject evaluate --checkpoint runs/mnist/model.pth
python -m nnproject predict --checkpoint runs/mnist/model.pth --input angka.png

# Backpropagation manual (NumPy, dataset digits 8x8)
python -m examples.numpy_backprop
```

Untuk model MNIST, gambar input harus angka **putih di latar hitam**.

## Dataset sendiri

| `dataset` | `data_path` | Format |
|---|---|---|
| `csv` | file `.csv` | berheader; fitur numerik; kolom label sesuai `label_column` |
| `numpy` | file `.npz` atau folder | `X` dan `y`; gambar `(N,H,W)` atau `(N,C,H,W)` |
| `image_folder` | folder | `root/<kelas>/<gambar>`; atur `image_size`, `grayscale` |

Contoh CSV ada di `configs/csv.yaml`. Nilai kosong diisi median dan fitur
distandardisasi memakai statistik data training saja. Fitur teks harus
di-encode lebih dulu.

## Konfigurasi

Semua pengaturan beserta nilai default ada di `nnproject/config.py`.
`patience: 0` mematikan early stopping.

## Struktur

```
nnproject/
  config.py, cli.py, device.py
  data/           benchmarks, custom, preprocessing, pipeline
  models/         mlp (PyTorch), numpy_mlp (manual)
  training/       trainer, checkpoint, early_stopping
  evaluation/     metrics
  visualization/  plots
configs/  examples/  tests/
```

## Testing

```bash
pytest
```

`tests/test_torch.py` dilewati bila PyTorch belum terpasang. Workflow GitHub
Actions (`.github/workflows/tests.yml`) menjalankan seluruh test dan training
MNIST 3 epoch pada setiap Pull Request.

## Catatan

- MLP cocok untuk MNIST, tetapi terbatas untuk CIFAR-10 (biasanya sekitar 50-60%);
  untuk akurasi tinggi dibutuhkan CNN.
- Resume di CPU dirancang identik dengan training tanpa jeda. Di GPU/MPS bisa
  ada selisih numerik kecil.

## Lisensi

MIT, lihat [LICENSE](LICENSE).
