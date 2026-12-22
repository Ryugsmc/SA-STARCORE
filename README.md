<div align="center">

<a href="https://github.com/Ryugsmc/SA-STARCORE">
  <img src="assets/starcord-banner.svg" width="100%" alt="SA-STARCORE Animated Banner"/>
</a>

<br/>

[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-090D16?style=for-the-badge&logo=pytorch&logoColor=00F5D4)](https://pytorch.org/)
[![Node.js 24](https://img.shields.io/badge/Node.js-24.x-090D16?style=for-the-badge&logo=node.js&logoColor=38BDF8)](https://nodejs.org/)
[![Telegram Bot API](https://img.shields.io/badge/Raw%20Bot%20API-10.5-090D16?style=for-the-badge&logo=telegram&logoColor=F59E0B)](https://core.telegram.org/bots/api)
[![Mode](https://img.shields.io/badge/Weights-From%20Scratch-090D16?style=for-the-badge&labelColor=111827&color=00F5D4)](#manifesto)

</div>

> **Manifesto:** Tidak ada *pretrained weights*. Tidak ada *wrapper* API berbayar. **SA Star core-1** adalah eksperimen *sovereign AI* yang menyalakan *tokenizer* BPE, *Transformer decoder-only*, *pre-training queue*, *HTTP engine*, dan *gateway* Telegram langsung di atas CPU VPS.

---

## Core Stack

| Layer | File | Spesifikasi |
| :--- | :--- | :--- |
| **Tokenization** | `tokenizer.py` | BPE dari nol |
| **Architecture** | `model.py` | *Transformer decoder-only* (PyTorch CPU) |
| **Cognition** | `cognitive.py` | Kontrol konteks & perilaku respons |
| **Training** | `train.py` | *Pre-training* dari `knowledge/` + `data.json` |
| **Engine** | `server.py` | HTTP server (*chat* + *training queue*) |
| **Gateway** | `bot.js` | Telegram raw Bot API 10.5 (Node.js 24) |
| **QA** | `test_sa_starcore.py` | Pengujian fungsional lokal |
| **Config** | `config.json` | Parameter runtime & kredensial |

<details>
<summary><b>Directory Tree</b></summary>

```text
SA-STARCORE/
├── assets/
│   └── starcord-banner.svg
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

## Execution Flow

```text
[knowledge/ + data.json] ──▶ tokenizer.py ──▶ train.py
                                                  │
                 ┌────────────────────────────────┴────────────────┐
                 ▼                                                 ▼
             model.py                                        cognitive.py
                 └────────────────────────────────┬────────────────┘
                                                  ▼
                                              server.py  ◀──▶  bot.js (Telegram)
```

---

## Deploy (VPS / Termius)

<details>
<summary><b>1. Base Packages & Node.js 24</b></summary>

```bash
apt update && apt install -y git curl nano python3 python3-venv python3-pip tmux
curl -fsSL [https://deb.nodesource.com/setup_24.x](https://deb.nodesource.com/setup_24.x) | bash - && apt install -y nodejs
```

</details>

<details>
<summary><b>2. Clone, Config & Pre-train</b></summary>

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
<summary><b>3. Run Engine & Bot (tmux)</b></summary>

```bash
# Engine (chat + training queue)
tmux new -s engine
source venv/bin/activate && python3 server.py

# Bot (sesi terpisah)
tmux new -s bot
node bot.js
```

</details>

<details>
<summary><b>4. Test & Attach</b></summary>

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

`Ryugsmc/SA-STARCORE` · Self-hosted neural experiment

</div>
