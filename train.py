import json
import os
import sys

import torch

from model import Transformer
from tokenizer import BPETokenizer

with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

tok = BPETokenizer(CFG["vocab_file"], CFG["model"]["vocab_size"])

corpus_parts = []
if os.path.isdir(CFG["knowledge_dir"]):
    for fn in sorted(os.listdir(CFG["knowledge_dir"])):
        if fn.lower().endswith((".txt", ".md", ".text")):
            path = os.path.join(CFG["knowledge_dir"], fn)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            if content.strip():
                corpus_parts.append(content)
                print(f"[corpus] {fn}: {len(content)} chars")

if os.path.exists(CFG["data_file"]):
    with open(CFG["data_file"], "r", encoding="utf-8") as f:
        data = json.load(f)
    for p in data.get("pairs", []):
        if p.get("user") and p.get("ai"):
            corpus_parts.append(f"{p['user']} {p['ai']}")

corpus = "\n".join(corpus_parts)
if len(corpus) < 100:
    print("Korpus terlalu kecil. Tambah file di knowledge/.")
    sys.exit(1)

print(f"[corpus] total {len(corpus)} chars")
room = max(0, CFG["model"]["vocab_size"] - len(tok.tokens))
if room > 100:
    merges = tok.train(corpus, min(room - 100, 2000))
    print(f"[bpe] +{merges} merges, vocab={len(tok.tokens)}")

model = Transformer(CFG["model"])
print(f"[model] params={model.param_count():,}")

if os.path.exists(CFG["weights_file"]):
    ckpt = torch.load(CFG["weights_file"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.step = ckpt.get("step", 0)
    print(f"[model] resumed step={model.step}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["train"]["lr"],
    weight_decay=CFG["train"]["weight_decay"],
)

ids = tok.encode(corpus, add_special=False)
if len(ids) < 200:
    print("Token terlalu sedikit.")
    sys.exit(1)

N = CFG["model"]["context_len"]
bs = CFG["train"]["batch_size"]
accum = CFG["train"]["grad_accum"]
max_epochs = CFG["train"]["max_epochs"]
total_steps = max_epochs * max(1, len(ids) // (N * bs))
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max(1, total_steps),
    eta_min=CFG["train"]["min_lr"],
)

print(f"[train] {len(ids)} tokens, ctx={N}, bs={bs}x{accum}, epochs={max_epochs}, total_steps~{total_steps}")

for epoch in range(max_epochs):
    model.train()
    losses = []
    optimizer.zero_grad()
    n_batches = 0
    batch_x, batch_y = [], []
    for start in range(0, len(ids) - N - 1, N):
        chunk = ids[start:start + N + 1]
        if len(chunk) < N + 1:
            break
        batch_x.append(chunk[:-1])
        batch_y.append(chunk[1:])
        if len(batch_x) == bs:
            x = torch.tensor(batch_x, dtype=torch.long)
            y = torch.tensor(batch_y, dtype=torch.long)
            logits, loss = model(x, y)
            (loss / accum).backward()
            losses.append(loss.item())
            n_batches += 1
            if n_batches % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model.step += 1
                if model.step % CFG["train"]["log_every"] == 0:
                    avg = sum(losses[-CFG["train"]["log_every"]:]) / CFG["train"]["log_every"]
                    print(f"[train] epoch={epoch+1} step={model.step} loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e}")
                if model.step % CFG["train"]["save_every"] == 0:
                    torch.save({"model": model.state_dict(), "step": model.step}, CFG["weights_file"])
            batch_x, batch_y = [], []
    if batch_x:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        model.step += 1
    torch.save({"model": model.state_dict(), "step": model.step}, CFG["weights_file"])
    print(f"[train] epoch {epoch+1} selesai, step={model.step}")

print(f"[train] done, weights -> {CFG['weights_file']}")
