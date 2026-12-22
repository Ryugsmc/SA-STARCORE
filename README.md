<div align="center">

<!-- Animated SVG Banner (ganti URL ke file SVG di repo kamu kalau mau 100% self-hosted) -->
<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=28&duration=3200&pause=900&color=38BDF8&center=true&vCenter=true&width=760&lines=SA-STARCORE+%2F%2F+SA+Star+core-1;Neural+LM+From+Scratch.+Zero+API.;BPE+%2B+Decoder-Only+Transformer+on+CPU" alt="SA-STARCORE Animated Banner" />

<br/>

> *"Bukan sekadar membungkus API orang lain—ini eksperimen melihat sejauh mana sebuah otak teks bisa tumbuh dari nol di atas CPU."*

<br/>

[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20Core-0F172A?style=for-the-badge&logo=pytorch&logoColor=FF6B4A)](https://pytorch.org/)
[![Node.js 24](https://img.shields.io/badge/Node.js-24.x-0F172A?style=for-the-badge&logo=node.js&logoColor=4ADE80)](https://nodejs.org/)
[![Bot API 10.5](https://img.shields.io/badge/Telegram-Raw%20Bot%20API%2010.5-0F172A?style=for-the-badge&logo=telegram&logoColor=38BDF8)](https://core.telegram.org/bots/api)
[![From Scratch](https://img.shields.io/badge/Weights-From%20Scratch-0F172A?style=for-the-badge&labelColor=1E293B&color=F59E0B)](#kesan--filosofi)
[![Repo](https://img.shields.io/badge/Repo-Ryugsmc%2FSA--STARCORE-0F172A?style=for-the-badge&logo=github&logoColor=E2E8F0)](https://github.com/Ryugsmc/SA-STARCORE)

<br/>

<img src="https://capsule-render.vercel.app/api?type=wave&color=0:0F172A,50:0284C7,100:0F172A&height=70&section=header" width="100%" alt="Header Wave"/>

</div>

## Kesan & Filosofi

**SA-STARCORE** adalah model bahasa neural mandiri yang dibangun dari nol: **tanpa *pretrained weights*** dan **tanpa API eksternal**. Di saat mayoritas *workflow* bergantung pada *endpoint* pihak ketiga, proyek ini memilih jalur yang lebih mentah dan jujur—menyatukan *tokenizer*, arsitektur *Transformer decoder-only*, *pre-training* lokal, *HTTP engine* dengan antrean pelatihan, serta *gateway* Telegram di satu VPS CPU.

- **Kedaulatan penuh:** Bobot, antrean *training*, dan jalur inferensi berada di bawah kendali sendiri.
- **Gesekan yang mendidik:** Menulis BPE dan *decoder-only Transformer* sendiri membuat perilaku *loss*, konteks, dan latensi CPU terasa nyata.
- **Eksperimen hidup:** Nilainya ada pada iterasi data di `knowledge/` + `data.json`, bukan ilusi instan.

---

## Peta Alur Sistem

```text
  [ knowledge/ + data.json ]
               │
               ▼
       ( tokenizer.py )  ── BPE dari nol
               │
               ▼
          ( train.py )    ── pre-training lokal
          ┌────┴────┐
          ▼         ▼
    [ model.py ] [ cognitive.py ]
    Transformer   Lapisan kognitif
          └────┬────┘
               ▼
        ( server.py )     ── HTTP engine (chat + training queue)
               ▲
               │ JSON / HTTP
          ( bot.js )      ── Telegram raw Bot API 10.5 (Node.js 24)
```

---

## Anatomi Repositori

| Berkas / Folder | Peran | Catatan Teknis |
| :--- | :--- | :--- |
| `tokenizer.py` | BPE *tokenizer* | Dibangun dari nol untuk segmentasi subword |
| `model.py` | *Transformer decoder-only* | Arsitektur inti di atas PyTorch CPU |
| `cognitive.py` | Lapisan kognitif | Orkestrasi perilaku & pemrosesan konteks |
| `train.py` | *Pre-training pipeline* | Memproses `knowledge/` dan `data.json` |
| `server.py` | *HTTP engine* | Layanan *chat* sekaligus *training queue* |
| `bot.js` | *Telegram gateway* | Raw Bot API 10.5 di Node.js 24 |
| `test_sa_starcore.py` | Pengujian | Verifikasi fungsi & regresi lokal |
| `knowledge/` | Basis korpus | Materi domain untuk pelatihan |
| `config.json` | Konfigurasi | Parameter layanan, token, dan antrean |
| `requirements.txt` | Dependensi | Paket Python untuk *train* & *server* |

<details>
<summary><b>Lihat pohon direktori lengkap</b></summary>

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

</details>

---

## Realita Operasional

- **CPU dulu, ego belakangan:** Di VPS CPU, fokus utamanya stabilitas proses, *memory footprint*, dan antrean yang tidak saling menindih.
- **Data menentukan arah:** *Noise* atau duplikasi di `knowledge/` dan `data.json` langsung terasa saat *pre-training*.
- **Isolasi proses:** Pisahkan `server.py` dan `bot.js` di sesi `tmux` berbeda agar bot tetap hidup saat *queue* bekerja.

---

## Deploy Cepat (VPS / Termius)

<details>
<summary><b>1. Install dependensi sistem & Node.js 24</b></summary>

```bash
apt update && apt install -y git curl nano python3 python3-venv python3-pip tmux
curl -fsSL [https://deb.nodesource.com/setup_24.x](https://deb.nodesource.com/setup_24.x) | bash - && apt install -y nodejs
```

</details>

<details>
<summary><b>2. Clone, konfigurasi & pre-training awal</b></summary>

```bash
git clone [https://github.com/Ryugsmc/SA-STARCORE.git](https://github.com/Ryugsmc/SA-STARCORE.git)
cd SA-STARCORE
nano config.json

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 train.py
```

</details>

<details>
<summary><b>3. Jalankan Engine & Bot di tmux</b></summary>

```bash
# Sesi 1: HTTP engine (chat + training queue)
tmux new -s engine
source venv/bin/activate && python3 server.py
# Detach: Ctrl + B lalu D

# Sesi 2: Telegram bot (raw Bot API 10.5)
tmux new -s bot
node bot.js
# Detach: Ctrl + B lalu D
```

</details>

<details>
<summary><b>4. Monitoring & pengujian</b></summary>

```bash
tmux ls
tmux attach -t engine
tmux attach -t bot

source venv/bin/activate
python3 test_sa_starcore.py
```

</details>

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=wave&color=0:0F172A,50:0284C7,100:0F172A&height=55&section=footer" width="100%" alt="Footer Wave"/>

**SA-STARCORE** · Dibangun & dirawat oleh [@Ryugsmc](https://github.com/Ryugsmc)

</div>
