import json
import math
import os
import random
import sys

import torch

from model import Transformer
from tokenizer import BPETokenizer
from cognitive import normalize_tokens

with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

tok = BPETokenizer(CFG["vocab_file"], CFG["model"]["vocab_size"])

corpus_parts = []
if os.path.isdir(CFG["knowledge_dir"]):
    for fn in sorted(os.listdir(CFG["knowledge_dir"])):
        if fn.lower().endswith((".txt", ".md", ".text")):
            path = os.path.join(CFG["knowledge_dir"], fn)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                c = f.read()
            if c.strip():
                corpus_parts.append(c)
                print(f"[corpus] {fn}: {len(c)} chars")

if os.path.exists(CFG["data_file"]):
    with open(CFG["data_file"], "r", encoding="utf-8") as f:
        data = json.load(f)
    for p in data.get("curated_pairs", []):
        if p.get("user") and p.get("ai"):
            corpus_parts.append(f"User: {p['user']}\nAI: {p['ai']}\n")
    for fact in data.get("facts", []):
        if fact.get("raw"):
            corpus_parts.append(str(fact["raw"]))

corpus = "\n".join(corpus_parts)
if len(corpus) < 100:
    print("Korpus terlalu kecil.")
    sys.exit(1)

room = max(0, CFG["model"]["vocab_size"] - len(tok.tokens))
if room > 200:
    merges = tok.train(corpus, min(room - 200, 2000))
    print(f"[bpe] +{merges} merges, vocab={len(tok.tokens)}")

model = Transformer(CFG["model"])
print(f"[model] params={model.param_count():,}")

resumed = False
if os.path.exists(CFG["weights_file"]):
    try:
        model.load(CFG["weights_file"])
        resumed = True
        print(f"[model] resumed step={model.step}")
    except Exception as e:
        backup = CFG.get("weights_backup", "weights.bak.pt")
        print(f"[model] checkpoint tidak cocok ({e}), backup lama -> {backup}")
        if os.path.exists(CFG["weights_file"]):
            os.replace(CFG["weights_file"], backup)
        model = Transformer(CFG["model"])

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["train"]["lr"],
    weight_decay=CFG["train"]["weight_decay"],
)

ids = tok.encode(corpus, add_special=False)
if len(ids) < 200:
    print("Token terlalu sedikit.")
    sys.exit(1)

split = int(len(ids) * (1.0 - CFG["train"].get("val_split", 0.1)))
train_ids = ids[:split]
val_ids = ids[split:] if split < len(ids) - 50 else ids[-50:]

N = CFG["model"]["context_len"]
bs = CFG["train"]["batch_size"]
accum = CFG["train"]["grad_accum"]
max_epochs = CFG["train"]["max_epochs"]
warmup = CFG["train"].get("warmup_steps", 100)
steps_per_epoch = max(1, len(train_ids) // (N * bs * accum))
total_steps = max_epochs * steps_per_epoch


def lr_lambda(step):
    if step < warmup:
        return max(0.1, step / max(1, warmup))
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_batch(arr, start, batch_size):
    xs, ys = [], []
    for b in range(batch_size):
        off = start + b * N
        if off + N + 1 > len(arr):
            off = max(0, len(arr) - N - 1)
        chunk = arr[off:off + N + 1]
        if len(chunk) < N + 1:
            chunk = chunk + [0] * (N + 1 - len(chunk))
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


print(f"[train] train_tokens={len(train_ids)} val_tokens={len(val_ids)} ctx={N} bs={bs}x{accum}")

for epoch in range(max_epochs):
    model.train()
    optimizer.zero_grad()
    micro = 0
    losses = []
    for start in range(0, len(train_ids) - N - 1, N * bs):
        x, y = get_batch(train_ids, start, bs)
        logits, loss, _ = model(x, y)
        (loss / accum).backward()
        losses.append(loss.item())
        micro += 1
        if micro >= accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            micro = 0
            model.step += 1
            if model.step % CFG["train"]["log_every"] == 0:
                avg = sum(losses[-CFG["train"]["log_every"]:]) / max(1, len(losses[-CFG["train"]["log_every"]:]))
                print(f"[train] epoch={epoch+1} step={model.step} loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e}")
            if model.step % CFG["train"]["save_every"] == 0:
                model.save(CFG["weights_file"])
    if micro > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        model.step += 1

    model.eval()
    val_losses = []
    with torch.no_grad():
        for start in range(0, len(val_ids) - N - 1, N * bs):
            x, y = get_batch(val_ids, start, bs)
            _, vloss, _ = model(x, y)
            val_losses.append(vloss.item())
    val_ppl = math.exp(min(20.0, sum(val_losses) / max(1, len(val_losses)))) if val_losses else 999.0
    print(f"[val] epoch={epoch+1} val_loss={sum(val_losses)/max(1,len(val_losses)):.4f} ppl={val_ppl:.2f}")
    model.save(CFG["weights_file"], extra={"val_ppl": val_ppl})

print(f"[train] done, weights -> {CFG['weights_file']}")
