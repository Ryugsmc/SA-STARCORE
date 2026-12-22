# SA Star core-1

Model bahasa neural dari nol. Tanpa pretrained weight, tanpa API eksternal.

## Stack

- `tokenizer.py` — BPE dari nol
- `model.py` — Transformer decoder-only dari nol (PyTorch CPU)
- `train.py` — pre-train dari knowledge/ + data.json
- `server.py` — HTTP engine (chat + training queue)
- `bot.js` — Telegram bot raw Bot API 10.5 (Node 24)

## Setup VPS

```bash
apt update && apt install -y git curl nano python3 python3-venv python3-pip tmux
curl -fsSL https://deb.nodesource.com/setup_24.x | bash -
apt install -y nodejs

git clone https://github.com/USERNAME/REPO.git sa-star-core-1
cd sa-star-core-1
cp config.example.json config.json
nano config.json

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python3 train.py

tmux new -s engine
source venv/bin/activate && python3 server.py

tmux new -s bot
node bot.js
```

---

## Urutan deploy di Termius (ringkas)

```bash
apt update && apt install -y git curl nano python3 python3-venv python3-pip tmux
curl -fsSL https://deb.nodesource.com/setup_24.x | bash -
apt install -y nodejs

git clone https://github.com/USERNAME/REPO.git sa-star-core-1
cd sa-star-core-1
cp config.example.json config.json
nano config.json

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python3 train.py

tmux new -s engine
source venv/bin/activate && python3 server.py
