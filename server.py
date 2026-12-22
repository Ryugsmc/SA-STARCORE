import json
import os
import threading
import time
from typing import List

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from model import Transformer
from tokenizer import BPETokenizer

with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

tok = BPETokenizer(CFG["vocab_file"], CFG["model"]["vocab_size"])
model = Transformer(CFG["model"])

if os.path.exists(CFG["weights_file"]):
    ckpt = torch.load(CFG["weights_file"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.step = ckpt.get("step", 0)
    print(f"[engine] loaded weights step={model.step}")
else:
    print("[engine] fresh model, no weights")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["train"]["lr"],
    weight_decay=CFG["train"]["weight_decay"],
)

train_lock = threading.Lock()
train_queue: List[dict] = []
pending_pairs = 0

app = FastAPI()


class ChatReq(BaseModel):
    user_id: str
    message: str
    context: str = ""


class ChatResp(BaseModel):
    reply: str


class TrainReq(BaseModel):
    user: str
    ai: str


class StatusResp(BaseModel):
    params: int
    step: int
    vocab: int
    pending: int
    training: bool


def save_weights():
    torch.save({"model": model.state_dict(), "step": model.step}, CFG["weights_file"])
    print(f"[engine] saved weights step={model.step}")


def make_batch(texts):
    seqs = [tok.encode(t, add_special=True) for t in texts]
    max_len = min(max((len(s) for s in seqs), default=2), CFG["model"]["context_len"])
    xs, ys = [], []
    for s in seqs:
        if len(s) < 2:
            continue
        s = s[: max_len + 1]
        x = s[:-1]
        y = s[1:]
        while len(x) < max_len:
            x.append(0)
            y.append(0)
        xs.append(x)
        ys.append(y)
    if not xs:
        return None, None
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def train_step(pairs):
    global pending_pairs
    if not pairs:
        return 0.0
    total_loss = 0.0
    n = 0
    accum = CFG["train"]["grad_accum"]
    bs = CFG["train"]["batch_size"]
    model.train()
    optimizer.zero_grad()
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        texts = [f"{p['user']} {p['ai']}" for p in chunk]
        x, y = make_batch(texts)
        if x is None:
            continue
        logits, loss = model(x, y)
        (loss / accum).backward()
        total_loss += loss.item()
        n += 1
        if n % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            model.step += 1
            if model.step % CFG["train"]["log_every"] == 0:
                print(f"[train] step={model.step} loss={total_loss / max(n, 1):.4f}")
            if model.step % CFG["train"]["save_every"] == 0:
                save_weights()
        pending_pairs = max(0, pending_pairs - len(chunk))
    if n % accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        model.step += 1
    return total_loss / max(n, 1)


def background_trainer():
    while True:
        time.sleep(2)
        with train_lock:
            batch = train_queue[:16]
            if not batch:
                continue
            del train_queue[: len(batch)]
        try:
            loss = train_step(batch)
            print(f"[bg] trained {len(batch)} pairs loss={loss:.4f}")
        except Exception as e:
            print(f"[bg] error: {e}")


@app.post("/chat", response_model=ChatResp)
def chat(req: ChatReq):
    if req.context:
        prompt = f"konteks {req.context} user {req.message} ai "
    else:
        prompt = f"user {req.message} ai "
    ids = tok.encode(prompt, add_special=True)
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(
        idx,
        max_new_tokens=CFG["max_gen_tokens"],
        temperature=CFG["temperature"],
        top_k=CFG["top_k"],
        rep_penalty=CFG["rep_penalty"],
    )
    new_ids = out[0, len(ids):].tolist()
    text = tok.decode(new_ids).strip()
    return ChatResp(reply=text)


@app.post("/train")
def train(req: TrainReq):
    global pending_pairs
    item = {"user": req.user, "ai": req.ai}
    with train_lock:
        train_queue.append(item)
        pending_pairs += 1
    return {"queued": True, "pending": pending_pairs}


@app.post("/ingest")
def ingest():
    if not os.path.exists(CFG["data_file"]):
        return {"queued": 0}
    with open(CFG["data_file"], "r", encoding="utf-8") as f:
        data = json.load(f)
    pairs = data.get("pairs", [])
    with train_lock:
        train_queue.extend(pairs)
        pending_pairs += len(pairs)
    return {"queued": len(pairs)}


@app.post("/save")
def save():
    save_weights()
    return {"saved": True}


@app.get("/status", response_model=StatusResp)
def status():
    return StatusResp(
        params=model.param_count(),
        step=model.step,
        vocab=len(tok.tokens),
        pending=pending_pairs,
        training=len(train_queue) > 0,
    )


@app.on_event("startup")
def startup():
    threading.Thread(target=background_trainer, daemon=True).start()
    print(f"[engine] ready params={model.param_count():,} vocab={len(tok.tokens)}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
