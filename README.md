<div align="center">

# SA-STARCORE (`SA Star core-1`)

**AI yang dibangun dan dilatih dari nol — bukan API pihak lain dan bukan *wrapper* dari *pretrained weights* model luar.**

[![Status WIP](https://img.shields.io/badge/STATUS-WORK%20IN%20PROGRESS-F59E0B?style=for-the-badge&labelColor=111827)](#02--status-proyek--work-in-progress)
[![From Scratch](https://img.shields.io/badge/ORIGIN-AI%20FROM%20SCRATCH-00F5D4?style=for-the-badge&labelColor=111827)](#01--identitas-ai--fondasi-mandiri)
[![License GPLv3](https://img.shields.io/badge/LICENSE-GPL%20v3.0-EF4444?style=for-the-badge&labelColor=111827)](#03--pesan-terbuka--batas-klaim)
[![PyTorch CPU](https://img.shields.io/badge/PYTORCH-CPU-38BDF8?style=for-the-badge&labelColor=111827&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Node.js 24](https://img.shields.io/badge/NODE-24.x-22C55E?style=for-the-badge&labelColor=111827&logo=node.js&logoColor=white)](https://nodejs.org/)
[![Bot API 10.5](https://img.shields.io/badge/BOT%20API-10.5%20RAW-A855F7?style=for-the-badge&labelColor=111827&logo=telegram&logoColor=white)](https://core.telegram.org/bots/api)
[![Repo](https://img.shields.io/badge/REPO-Ryugsmc%2FSA--STARCORE-E2E8F0?style=for-the-badge&labelColor=111827&logo=github&logoColor=white)](https://github.com/Ryugsmc/SA-STARCORE)

<br/>

[![Follow](https://img.shields.io/github/followers/Ryugsmc?label=FOLLOW%20%40Ryugsmc&style=for-the-badge&color=00F5D4&labelColor=111827)](https://github.com/Ryugsmc)
[![Stars](https://img.shields.io/github/stars/Ryugsmc/SA-STARCORE?label=STAR%20REPO&style=for-the-badge&color=F59E0B&labelColor=111827)](https://github.com/Ryugsmc/SA-STARCORE/stargazers)
[![Forks](https://img.shields.io/github/forks/Ryugsmc/SA-STARCORE?label=FORK&style=for-the-badge&color=38BDF8&labelColor=111827)](https://github.com/Ryugsmc/SA-STARCORE/fork)

</div>

---

## 01 · Identitas AI & Fondasi Mandiri

> [!IMPORTANT]
> **SA-STARCORE** adalah eksperimen AI mandiri dari nol. Tidak memakai *pretrained weights* milik organisasi/model lain dan tidak mengandalkan API LLM eksternal sebagai otak utamanya.

- **Satu *stack* terpadu:** *Tokenizer* BPE (`tokenizer.py`), *Transformer decoder-only* di PyTorch CPU (`model.py`), lapisan kognitif (`cognitive.py`), *pre-training* dari `knowledge/` + `data.json` (`train.py`), HTTP engine (`server.py`), dan *gateway* bot Telegram (`bot.js` via raw Bot API 10.5).
- **Jujur pada batasan:** Karena tumbuh dari nol di CPU, kualitas respons, kecepatan inferensi, dan stabilitas pelatihan bergantung langsung pada iterasi kode serta kualitas korpus.

---

## 02 · Status Proyek — Work in Progress

> [!WARNING]
> **Masih dalam pengembangan (WIP).** Struktur file, alur *training queue*, format dataset, dan pengaturan di `config.json` masih bisa berubah sewaktu-waktu.

- **Sudah ada:** `tokenizer.py`, `model.py`, `cognitive.py`, `train.py`, `server.py`, `bot.js`, `test_sa_starcore.py`, `config.json`, `requirements.txt`, dan folder `knowledge/`.
- **Masih dikerjakan:** Peningkatan kualitas *convergence* dari nol, efisiensi antrean di CPU, kurasi dataset `knowledge/` + `data.json`, serta ketahanan jangka panjang.

---

## 03 · Pesan Terbuka & Batas Klaim

> [!NOTE]
> Proyek ini masih dalam pengembangan. **Kalau mau ngembangin sendiri, silakan — tapi jangan di-claim.**

```diff
+ BOLEH   : Fork, eksperimen, modifikasi, dan kembangkan sendiri dengan kredit ke Ryugsmc/SA-STARCORE.
- DILARANG: Rebrand, hapus atribusi, atau mengaku ini hasil rakitan/ide orisinalmu sendiri.
! LISENSI : GNU GPL v3.0 (lihat file LICENSE di root repositori; turunan wajib tetap terbuka sesuai GPL v3.0).
```

- **Kontribusi:** Kalau ada perbaikan *bug*, optimasi CPU, atau ide menarik, silakan buka *issue* atau *pull request*.

---

## 04 · Peta Alur Sistem & Pipeline

```text
[knowledge/ + data.json]
          │
          ▼
   [tokenizer.py]  ── BPE dari nol
          │
          ▼
     [train.py]    ── pre-training lokal
     ┌────┴────┐
     ▼         ▼
[model.py] [cognitive.py]
     └────┬────┘
          ▼
    [server.py]    ── HTTP engine (chat + training queue)
          ▲
          │ HTTP / JSON
     [bot.js]      ── Telegram raw Bot API 10.5 (Node.js 24)
```

---

## 05 · Anatomi Repositori & File

| Berkas / Direktori | Peran | Catatan Teknis |
| :--- | :--- | :--- |
| `tokenizer.py` | BPE *tokenizer* | Segmentasi subword sebelum embedding |
| `model.py` | *Transformer decoder-only* | Arsitektur inti di atas PyTorch CPU |
| `cognitive.py` | Lapisan kognitif | Orkestrasi konteks & perilaku respons |
| `train.py` | *Pre-training pipeline* | Mengolah korpus dari `knowledge/` dan `data.json` |
| `server.py` | *HTTP engine* | Menyatukan jalur *chat* dan *training queue* |
| `bot.js` | *Telegram gateway* | Raw Bot API 10.5 di atas Node.js 24 |
| `test_sa_starcore.py` | Pengujian | Validasi cepat komponen inti |
| `knowledge/` | Basis pengetahuan | Korpus domain & materi pelatihan |
| `config.json` | Konfigurasi runtime | Token, port, dan parameter antrean |
| `requirements.txt` | Dependensi Python | Paket inti untuk *train* & *server* |

<details>
<summary><b>Struktur Direktori</b></summary>

```text
SA-STARCORE/
├── knowledge/
├── .gitignore
├── LICENSE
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

</details>

---

## 06 · Persyaratan Sistem

- **OS:** Linux VPS (Ubuntu/Debian disarankan)
- **Python:** Python 3 (`venv` & `pip`)
- **Node.js:** v24.x
- **Utilitas:** `git`, `curl`, `nano`, `tmux`

---

## 07 · Instalasi & Deployment (VPS / Termius)

### 1. Siapkan paket sistem & Node.js 24

```bash
apt update && apt install -y git curl nano python3 python3-venv python3-pip tmux
curl -fsSL [https://deb.nodesource.com/setup_24.x](https://deb.nodesource.com/setup_24.x) | bash - && apt install -y nodejs
```

### 2. Clone repositori & atur konfigurasi

```bash
git clone [https://github.com/Ryugsmc/SA-STARCORE.git](https://github.com/Ryugsmc/SA-STARCORE.git)
cd SA-STARCORE
nano config.json
```

### 3. Bangun lingkungan Python & jalankan pre-training awal

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 train.py
```

### 4. Jalankan Engine dan Bot di `tmux`

```bash
# Sesi 1: HTTP engine (chat + training queue)
tmux new -s engine
source venv/bin/activate && python3 server.py
```

Keluar dari sesi tanpa menghentikan proses: tekan `Ctrl + B`, lalu `D`.

```bash
# Sesi 2: Telegram bot (raw Bot API 10.5)
tmux new -s bot
node bot.js
```

Keluar dari sesi tanpa menghentikan proses: tekan `Ctrl + B`, lalu `D`.

### 5. Pemantauan, Pengujian & Troubleshooting Singkat

```bash
tmux ls
tmux attach -t engine
tmux attach -t bot

source venv/bin/activate
python3 test_sa_starcore.py
```

- **Bot tidak merespons:** Pastikan sesi `engine` masih hidup dan konfigurasi *endpoint* di `config.json` sinkron.
- **Pelatihan lambat / RAM menipis:** Perkecil *batch* atau pecah korpus di `knowledge/` menjadi beberapa tahap.

---

## 08 · Dukungan & Catatan Penulis

> [!TIP]
> # JANGAN LUPA IKUTI & KASIH BINTANG (⭐)
> Kalau eksperimen **SA-STARCORE** ini berguna, bikin penasaran, atau kamu pakai buat belajar:
> - **Follow** [@Ryugsmc](https://github.com/Ryugsmc) buat update eksperimen berikutnya.
> - **Star (⭐)** repositori ini biar gampang ketemu lagi dan jadi penyemangat lanjut WIP-nya.
> - **Fork & PR** kalau mau ngembangin sendiri (tetap cantumkan kredit ke `Ryugsmc/SA-STARCORE` sesuai GPL v3.0).

- **Maintainer:** [@Ryugsmc](https://github.com/Ryugsmc)
- **Repository:** [github.com/Ryugsmc/SA-STARCORE](https://github.com/Ryugsmc/SA-STARCORE)
