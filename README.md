<div align="center">

<a href="https://github.com/Ryugsmc/SA-STARCORE">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=26&duration=2800&pause=900&color=00F5D4&center=true&vCenter=true&width=840&lines=SA-STARCORE+%2F%2F+SA+Star+core-1;AI+Dari+Nol.+Bukan+API+atau+Model+Pihak+Lain.;Work+in+Progress.+Fork+%26+Kembangkan+Dengan+Kredit" alt="SA-STARCORE Typing Animation" />
</a>

<br/>

[![Status WIP](https://img.shields.io/badge/Status-Work%20In%20Progress-090D16?style=for-the-badge&labelColor=111827&color=F59E0B)](#status-proyek)
[![From Scratch](https://img.shields.io/badge/AI-From%20Scratch-090D16?style=for-the-badge&labelColor=111827&color=00F5D4)](#identitas-ai)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-090D16?style=for-the-badge&logo=pytorch&logoColor=00F5D4)](https://pytorch.org/)
[![Node.js 24](https://img.shields.io/badge/Node.js-24.x-090D16?style=for-the-badge&logo=node.js&logoColor=38BDF8)](https://nodejs.org/)
[![Bot API 10.5](https://img.shields.io/badge/Telegram-Raw%20Bot%20API%2010.5-090D16?style=for-the-badge&logo=telegram&logoColor=F59E0B)](https://core.telegram.org/bots/api)
[![Repo](https://img.shields.io/badge/Repo-Ryugsmc%2FSA--STARCORE-090D16?style=for-the-badge&logo=github&logoColor=E2E8F0)](https://github.com/Ryugsmc/SA-STARCORE)

</div>

> **SA-STARCORE (`SA Star core-1`)** adalah AI yang dibangun dan dilatih dari nol—bukan API AI pihak lain, dan bukan *wrapper* atau turunan dari *pretrained weights* model luar.

---

## Identitas AI

Proyek ini berfokus membuktikan alur AI mandiri dari fondasi paling dasar di atas CPU VPS:

- **Dilatih dari nol (*from scratch*):** Tidak memakai *pretrained weights* milik organisasi/model lain dan tidak mengandalkan API LLM eksternal sebagai otak utamanya.
- **Satu *stack* terpadu:** *Tokenizer* BPE, arsitektur *Transformer decoder-only* di PyTorch CPU, lapisan kognitif (`cognitive.py`), *pre-training* dari `knowledge/` + `data.json`, HTTP engine (`server.py`), serta *gateway* bot Telegram (`bot.js` via raw Bot API 10.5) berada dalam satu repositori.
- **Jujur pada batasan:** Karena tumbuh dari nol di CPU, kualitas respons, kecepatan inferensi, dan stabilitas pelatihan bergantung langsung pada iterasi kode serta kualitas korpus yang dimasukkan.

---

## Status Proyek

> **Masih dalam pengembangan (WIP).** Struktur file, alur *training queue*, format dataset, dan pengaturan di `config.json` masih terus berubah seiring eksperimen.

- **Sudah ada:** `tokenizer.py` (BPE dari nol), `model.py` (*Transformer decoder-only* PyTorch CPU), `cognitive.py`, `train.py`, `server.py` (HTTP engine untuk *chat* & *training queue*), `bot.js`, `test_sa_starcore.py`, `config.json`, `requirements.txt`, dan folder `knowledge/`.
- **Masih dikerjakan:** Peningkatan kualitas *convergence* dari nol, efisiensi antrean di CPU, kurasi dataset `knowledge/` + `data.json`, serta ketahanan jangka panjang.

---

## Pesan Terbuka & Batas Kepemilikan

Proyek ini masih dalam pengembangan. **Kalau mau ngembangin sendiri, silakan—tapi jangan di-claim.**

- **Boleh dikembangkan, wajib beri kredit:** Kamu bebas me-*fork*, memodifikasi, atau membangun versi turunan sendiri, selama tetap mencantumkan atribusi ke repositori asli (`Ryugsmc/SA-STARCORE`) dan pembuat awalnya.
- **Dilarang rebrand / ngaku buatan sendiri:** Jangan mengunggah ulang kode, arsitektur, atau *fork* proyek ini seolah-olah itu hasil rakitan atau ide orisinalmu sendiri.
- **Catatan hukum singkat:** Teks di `README.md` ini adalah batas etika & atribusi; untuk kepastian lisensi yang mengikat, pastikan file `LICENSE` di repositori sesuai dengan aturan yang kamu inginkan.
- **Kontribusi:** Kalau ada perbaikan *bug*, optimasi CPU, atau ide menarik, silakan buka *issue* atau *pull request*.

---

## Peta Alur Sistem

```text
                ┌──────────────────────────┐
                │  knowledge/ + data.json  │
                └────────────┬─────────────┘
                             │
                             ▼
                      [ tokenizer.py ]  ── BPE dari nol
                             │
                             ▼
                        [ train.py ]    ── pre-training lokal
              ┌──────────────┴──────────────┐
              ▼                             ▼
        [ model.py ]                 [ cognitive.py ]
  Transformer decoder-only        Lapisan kognitif & konteks
              │                             │
              └──────────────┬──────────────┘
                             ▼
                       [ server.py ]    ── HTTP engine (chat + training queue)
                             ▲
                             │ HTTP / JSON
                        [ bot.js ]      ── Telegram raw Bot API 10.5 (Node.js 24)
```

---

## Anatomi Repositori

| Berkas / Direktori | Peran | Catatan Teknis |
| :--- | :--- | :--- |
| `tokenizer.py` | BPE *tokenizer* dari nol | Segmentasi subword sebelum masuk ke embedding |
| `model.py` | *Transformer decoder-only* | Arsitektur inti di atas PyTorch CPU |
| `cognitive.py` | Lapisan kognitif | Orkestrasi konteks & perilaku respons |
| `train.py` | *Pre-training pipeline* | Mengolah korpus dari `knowledge/` dan `data.json` |
| `server.py` | *HTTP engine* | Menyatukan jalur *chat* dan *training queue* |
| `bot.js` | *Telegram gateway* | Raw Bot API 10.5 di atas Node.js 24 |
| `test_sa_starcore.py` | Pengujian | Validasi cepat komponen inti |
| `knowledge/` | Basis pengetahuan | Korpus domain & materi pelatihan |
| `config.json` | Konfigurasi runtime | Token, port, dan parameter antrean |
| `requirements.txt` | Dependensi Python | Paket inti untuk *train* & *server* |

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

## Instalasi & Deployment (VPS / Termius)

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

## Catatan Penulis

Repositori ini masih dalam pengembangan aktif sebagai ruang eksperimen **SA Star core-1**. Silakan kembangkan sendiri dengan tetap menjaga kredit ke sumber aslinya.

- **Maintainer:** [@Ryugsmc](https://github.com/Ryugsmc)
- **Repository:** [github.com/Ryugsmc/SA-STARCORE](https://github.com/Ryugsmc/SA-STARCORE)
