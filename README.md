# SA-STARCORE (`SA Star core-1`)

> *"Bukan sekadar memanggil API orang lain—ini percobaan melihat sejauh mana sebuah otak teks bisa tumbuh dari nol di atas besi tua bernama CPU."*

![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-111827?style=for-the-badge&logo=pytorch&logoColor=EE4C2C)
![Node.js 24](https://img.shields.io/badge/Node.js-24.x-111827?style=for-the-badge&logo=node.js&logoColor=5FA04E)
![Telegram Bot API 10.5](https://img.shields.io/badge/Bot%20API-10.5%20Raw-111827?style=for-the-badge&logo=telegram&logoColor=26A5E4)
![From Scratch](https://img.shields.io/badge/Weights-From%20Scratch-111827?style=for-the-badge)
![Repo](https://img.shields.io/badge/Repo-Ryugsmc%2FSA--STARCORE-111827?style=for-the-badge&logo=github&logoColor=white)

**SA-STARCORE** adalah proyek *neural language model* mandiri yang ditulis dari fondasi paling bawah: **tanpa *pretrained weights***, **tanpa *fine-tuning* model raksasa**, dan **tanpa ketergantungan API eksternal**. Di saat banyak orang terbiasa membungkus *endpoint* berbayar, repositori ini mengambil jalur yang lebih lambat, lebih berisik, dan jauh lebih jujur: merakit *tokenizer*, arsitektur *Transformer decoder-only*, alur *pre-training*, *HTTP engine* dengan antrean pelatihan, serta *gateway* Telegram dalam satu ekosistem yang bisa dijalankan sendiri di VPS.

---

## Kesan & Filosofi Proyek

- **Kedaulatan penuh (*self-hosted*):** Setiap token yang lewat, setiap bobot yang berubah, dan setiap antrean *training* berada di bawah kendali sendiri.
- **Belajar lewat gesekan nyata:** Menulis BPE dan *decoder-only Transformer* sendiri membuat hal-hal yang sering disembunyikan *library* tingkat tinggi—stabilitas *loss*, ukuran konteks, latensi CPU, hingga kualitas korpus—terasa langsung.
- **Eksperimen hidup, bukan ilusi instan:** Model dari nol tidak akan langsung menyamai LLM komersial dalam satu malam. Nilainya ada pada iterasi data (`knowledge/` + `data.json`), *telemetry* antrean, dan bagaimana sistem merespons seiring waktu.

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
                             │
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
| `tokenizer.py` | BPE *tokenizer* dari nol | Menentukan efisiensi representasi subword sebelum masuk ke embedding |
| `model.py` | *Transformer decoder-only* | Dioptimalkan untuk eksperimen PyTorch di jalur CPU |
| `cognitive.py` | Lapisan kognitif | Orkestrasi perilaku/konteks di atas keluaran mentah model |
| `train.py` | *Pre-training pipeline* | Mengolah korpus dari `knowledge/` dan `data.json` |
| `server.py` | *HTTP engine* | Menyatukan jalur *chat* dan *training queue* dalam satu layanan |
| `bot.js` | *Telegram gateway* | Memakai raw Bot API 10.5 di atas Node.js 24 |
| `test_sa_starcore.py` | Pengujian | Validasi cepat komponen inti sebelum/sesudah perubahan |
| `knowledge/` | Basis pengetahuan | Sumber materi domain & teks untuk memperkaya pelatihan |
| `config.json` | Konfigurasi runtime | Parameter layanan, kredensial/token, dan pengaturan antrean |
| `requirements.txt` | Dependensi Python | Paket inti untuk pelatihan & server |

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

## Realita Operasional (CPU & Ekspektasi)

- **Kecepatan vs kontrol:** Di CPU VPS, *throughput* jelas bukan yang utama—prioritasnya adalah stabilitas proses, *memory footprint*, dan kejelasan alur *queue*.
- **Kualitas korpus menentukan arah:** Model dari nol sangat sensitif terhadap duplikasi, noise, dan struktur data di `knowledge/` serta `data.json`.
- **Pisahkan proses sejak awal:** Menjalankan `server.py` dan `bot.js` di sesi `tmux` terpisah mencegah *bot* ikut tumbang saat *engine* sibuk memproses antrean.

---

## Instalasi & Deployment (VPS / Termius)

### 1. Siapkan paket sistem & Node.js 24

```bash
apt update && apt install -y git curl nano python3 python3-venv python3-pip tmux
curl -fsSL [https://deb.nodesource.com/setup_24.x](https://deb.nodesource.com/setup_24.x) | bash - && apt install -y nodejs
```

### 2. Ambil repositori & atur konfigurasi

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

Keluar dari sesi tanpa menghentikan proses: `Ctrl + B`, lalu `D`.

```bash
# Sesi 2: Telegram bot (raw Bot API 10.5)
tmux new -s bot
node bot.js
```

### 5. Pemantauan & Pengujian

```bash
tmux ls
tmux attach -t engine
tmux attach -t bot

# Jalankan pengujian lokal (di dalam venv)
source venv/bin/activate
python3 test_sa_starcore.py
```

---

## Catatan Penulis

Repositori ini dibangun sebagai ruang uji terbuka untuk **SA Star core-1**—tempat arsitektur, data, dan infrastruktur diuji apa adanya tanpa topeng *wrapper* pihak ketiga.

- **Maintainer:** [@Ryugsmc](https://github.com/Ryugsmc)
- **Repository:** [github.com/Ryugsmc/SA-STARCORE](https://github.com/Ryugsmc/SA-STARCORE)
