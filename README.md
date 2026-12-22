# SA-STARCORE (`SA Star core-1`)

[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Node.js](https://img.shields.io/badge/Node.js-24.x-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![Telegram Bot API](https://img.shields.io/badge/Telegram%20Bot%20API-10.5%20Raw-26A5E4?logo=telegram&logoColor=white)](https://core.telegram.org/bots/api)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen)]()

**SA Star core-1** adalah model bahasa neural (*from scratch*) yang dibangun dari nol **tanpa *pretrained weights*** dan **tanpa API eksternal**. Seluruh pipeline—mulai dari *tokenizer*, arsitektur *Transformer decoder-only*, proses *pre-training*, *HTTP inference engine*, hingga integrasi bot Telegram—berjalan secara lokal/self-hosted di VPS CPU.

---

## Arsitektur & Komponen

| File / Folder | Peran |
| :--- | :--- |
| `tokenizer.py` | Implementasi **BPE (Byte-Pair Encoding)** tokenizer dari nol |
| `model.py` | Arsitektur **Transformer decoder-only** dari nol (PyTorch CPU) |
| `cognitive.py` | Modul lapisan kognitif / pemrosesan respons |
| `train.py` | Pipeline *pre-training* menggunakan dataset dari `knowledge/` dan `data.json` |
| `server.py` | HTTP engine untuk melayani *chat* sekaligus *training queue* |
| `bot.js` | Bot Telegram menggunakan raw **Bot API 10.5** (Node.js 24) |
| `test_sa_starcore.py` | Skrip pengujian untuk memverifikasi fungsi SA-STARCORE |
| `knowledge/` | Korpus pengetahuan / dataset untuk proses pelatihan |
| `config.json` | File konfigurasi utama aplikasi dan bot |
| `requirements.txt` | Daftar dependensi Python |

---

## Struktur Proyek

```text
SA-STARCORE/
├── knowledge/
├── .gitignore
├── README.md
├── bot.js
├── cognitive.py
├── config.json
├── model.py
├── requirements.txt
├── server.py
├── test_sa_starcore.py
├── tokenizer.py
└── train.py
```

---

## Persyaratan Sistem

- **OS:** Linux VPS (Ubuntu/Debian disarankan)
- **Python:** Python 3 (`venv` & `pip`)
- **Node.js:** v24.x
- **Utilitas:** `git`, `curl`, `nano`, `tmux`

---

## Panduan Instalasi & Deploy (VPS / Termius)

### 1. Install dependensi sistem & Node.js 24

```bash
apt update && apt install -y git curl nano python3 python3-venv python3-pip tmux
curl -fsSL [https://deb.nodesource.com/setup_24.x](https://deb.nodesource.com/setup_24.x) | bash -
apt install -y nodejs
```

### 2. Clone repositori & konfigurasi

```bash
git clone [https://github.com/Ryugsmc/SA-STARCORE.git](https://github.com/Ryugsmc/SA-STARCORE.git)
cd SA-STARCORE
nano config.json
```

> **Catatan:** Jika kamu menggunakan template konfigurasi terpisah, sesuaikan nilai token/port di `config.json` sebelum menjalankan server dan bot.

### 3. Setup virtual environment Python & install library

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 4. Training model awal

```bash
python3 train.py
```

### 5. Jalankan Engine & Bot dengan `tmux`

Jalankan HTTP engine di sesi `tmux` pertama:

```bash
tmux new -s engine
source venv/bin/activate && python3 server.py
```

Tekan `Ctrl + B`, lalu `D` untuk keluar dari sesi tanpa mematikan engine.

Jalankan bot Telegram di sesi `tmux` kedua:

```bash
tmux new -s bot
node bot.js
```

Tekan `Ctrl + B`, lalu `D` untuk kembali ke shell utama.

---

## Perintah Berguna `tmux`

```bash
# Lihat sesi yang sedang berjalan
tmux ls

# Masuk kembali ke sesi engine
tmux attach -t engine

# Masuk kembali ke sesi bot
tmux attach -t bot
```

## Pengujian

Untuk menjalankan tes lokal (pastikan `venv` sudah aktif):

```bash
python3 test_sa_starcore.py
```

---

## Pembuat

- **Ryugsmc** — [github.com/Ryugsmc/SA-STARCORE](https://github.com/Ryugsmc/SA-STARCORE)
```
