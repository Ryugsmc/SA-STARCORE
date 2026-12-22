import json
import math
import os
import re
import threading
import time
from collections import Counter
from typing import List

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from model import Transformer
from tokenizer import BPETokenizer

with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

CFG.setdefault("recall_top", 3)
CFG.setdefault("recall_min_score", 0.01)
CFG.setdefault("steps_per_chat", 2)
CFG.setdefault("history_turns", 4)
CFG.setdefault("auto_extract_every", 10)

tok = BPETokenizer(CFG["vocab_file"], CFG["model"]["vocab_size"])
model = Transformer(CFG["model"])

if os.path.exists(CFG["weights_file"]):
    ckpt = torch.load(CFG["weights_file"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.step = ckpt.get("step", 0)
    print(f"[engine] loaded weights step={model.step}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["train"]["lr"],
    weight_decay=CFG["train"]["weight_decay"],
)

train_lock = threading.Lock()
train_queue: List[dict] = []
pending_pairs = 0

DATA_LOCK = threading.Lock()
if os.path.exists(CFG["data_file"]):
    with open(CFG["data_file"], "r", encoding="utf-8") as f:
        DATA = json.load(f)
else:
    DATA = {"pairs": [], "facts": [], "chats": {}}
if "facts" not in DATA:
    DATA["facts"] = []
if "chats" not in DATA:
    DATA["chats"] = {}

app = FastAPI()


class ChatReq(BaseModel):
    user_id: str
    message: str


class ChatResp(BaseModel):
    reply: str
    source: str = "model"


class TrainReq(BaseModel):
    user: str
    ai: str


class FactReq(BaseModel):
    user_id: str
    fact: str


class StatusResp(BaseModel):
    params: int
    step: int
    vocab: int
    pending: int
    training: bool
    facts: int
    chunks: int


CHUNKS = []
CHUNK_IDF = {}
CHUNK_BIGRAMS = []


def tokenize_for_match(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.split()


def bigrams(tokens):
    return [tokens[i] + " " + tokens[i + 1] for i in range(len(tokens) - 1)]


def rebuild_knowledge_index():
    global CHUNKS, CHUNK_IDF, CHUNK_BIGRAMS
    chunks = []
    kdir = CFG["knowledge_dir"]
    if os.path.isdir(kdir):
        for fn in sorted(os.listdir(kdir)):
            if not fn.lower().endswith((".txt", ".md", ".text")):
                continue
            path = os.path.join(kdir, fn)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            cur = []
            cur_words = 0
            for p in paras:
                words = p.split()
                if len(words) > 120:
                    if cur:
                        chunks.append(" ".join(cur))
                        cur = []
                        cur_words = 0
                    for i in range(0, len(words), 120):
                        chunks.append(" ".join(words[i:i + 120]))
                    continue
                if cur_words + len(words) > 120 and cur:
                    chunks.append(" ".join(cur))
                    cur = []
                    cur_words = 0
                cur.append(p)
                cur_words += len(words)
            if cur:
                chunks.append(" ".join(cur))
    CHUNKS = chunks
    df = Counter()
    for c in chunks:
        toks = tokenize_for_match(c)
        for t in set(toks):
            df[t] += 1
        for b in set(bigrams(toks)):
            df[b] += 1
    N = max(1, len(chunks))
    CHUNK_IDF = {t: math.log((N + 1) / (n + 1)) + 1 for t, n in df.items()}
    CHUNK_BIGRAMS = [set(bigrams(tokenize_for_match(c))) for c in chunks]
    print(f"[rag] indexed {len(CHUNKS)} chunks (unigram+bigram)")


def recall_knowledge(query):
    if not CHUNKS:
        return []
    q_tokens = tokenize_for_match(query)
    if not q_tokens:
        return []
    q_set = set(q_tokens)
    q_bigrams = set(bigrams(q_tokens))
    scored = []
    for i, c in enumerate(CHUNKS):
        c_tokens = tokenize_for_match(c)
        c_set = set(c_tokens)
        score = 0.0
        for t in q_set:
            if t in c_set:
                tf = c_tokens.count(t)
                score += CHUNK_IDF.get(t, 1.0) * (1.0 + math.log(tf))
        for b in q_bigrams:
            if b in CHUNK_BIGRAMS[i]:
                score += CHUNK_IDF.get(b, 1.5) * 2.0
        if score > 0:
            scored.append((score, i, c))
    if not scored:
        return []
    scored.sort(reverse=True)
    return [c for _, _, c in scored[:CFG["recall_top"]]]


def recall_facts(user_id, query):
    with DATA_LOCK:
        facts = [f["fact"] for f in DATA["facts"] if f.get("user_id") == user_id]
    if not facts:
        return []
    q_tokens = set(tokenize_for_match(query))
    scored = []
    for f in facts:
        f_tokens = set(tokenize_for_match(f))
        overlap = len(q_tokens & f_tokens)
        scored.append((overlap, f))
    scored.sort(key=lambda x: -x[0])
    return [f for _, f in scored[:3] if _ > 0] or facts[-3:]


def get_history(user_id):
    with DATA_LOCK:
        hist = DATA["chats"].get(user_id, [])
    return hist[-CFG["history_turns"] * 2:]


def save_chat(user_id, role, content):
    with DATA_LOCK:
        if user_id not in DATA["chats"]:
            DATA["chats"][user_id] = []
        DATA["chats"][user_id].append({"role": role, "content": content, "ts": int(time.time() * 1000)})
        if len(DATA["chats"][user_id]) > CFG["history_turns"] * 4:
            DATA["chats"][user_id] = DATA["chats"][user_id][-CFG["history_turns"] * 4:]
        with open(CFG["data_file"], "w", encoding="utf-8") as f:
            json.dump(DATA, f)


def auto_extract_facts(user_id):
    with DATA_LOCK:
        pairs = [p for p in DATA["pairs"] if p.get("user_id") == user_id][-CFG["auto_extract_every"]:]
        existing = set(f["fact"].lower() for f in DATA["facts"] if f.get("user_id") == user_id)
    if len(pairs) < 5:
        return
    for p in pairs:
        u = p.get("user", "").strip()
        if not u or len(u) < 4:
            continue
        lu = u.lower()
        if any(k in lu for k in ["nama saya", "nama ku", "aku suka", "saya suka", "aku tinggal", "saya tinggal"]):
            fact = u
            if fact.lower() in existing:
                continue
            with DATA_LOCK:
                DATA["facts"].append({"user_id": user_id, "fact": fact, "ts": int(time.time() * 1000)})
                with open(CFG["data_file"], "w", encoding="utf-8") as f:
                    json.dump(DATA, f)
            existing.add(fact.lower())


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
        logits, loss, _ = model(x, y)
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


@app.post("/chat", response_model=ChatResp)
def chat(req: ChatReq):
    recalled_knowledge = recall_knowledge(req.message)
    recalled_facts = recall_facts(req.user_id, req.message)
    history = get_history(req.user_id)
    prefix_parts = []
    if recalled_facts:
        prefix_parts.append("fakta " + " . ".join(recalled_facts))
    if recalled_knowledge:
        prefix_parts.append("konteks " + " . ".join(recalled_knowledge))
    for h in history:
        if h["role"] == "user":
            prefix_parts.append("user " + h["content"])
        else:
            prefix_parts.append("ai " + h["content"])
    prefix_parts.append(f"user {req.message} ai")
    prompt = " ".join(prefix_parts)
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
    is_gibberish = (
        (not text)
        or len(text) < 30
        or re.search(r"(.)\1{6,}", text)
        or len(set(text.split())) < 4
    )
    reply = text
    source = "model"
    if is_gibberish and recalled_knowledge:
        reply = recalled_knowledge[0][:800]
        source = "knowledge"
    elif is_gibberish and recalled_facts:
        reply = "Yang aku ingat: " + "; ".join(recalled_facts)
        source = "facts"
    save_chat(req.user_id, "user", req.message)
    save_chat(req.user_id, "assistant", reply)
    auto_extract_facts(req.user_id)
    return ChatResp(reply=reply or "(belum ada jawaban)", source=source)


@app.post("/train")
def train(req: TrainReq):
    global pending_pairs
    item = {"user": req.user, "ai": req.ai}
    with DATA_LOCK:
        DATA["pairs"].append({"user": req.user, "ai": req.ai, "ts": int(time.time() * 1000)})
        with open(CFG["data_file"], "w", encoding="utf-8") as f:
            json.dump(DATA, f)
    steps = int(CFG.get("steps_per_chat", 2))
    try:
        for _ in range(steps):
            train_step([item])
        save_weights()
    except Exception as e:
        print(f"[train] direct error: {e}")
    return {"queued": True, "pending": pending_pairs, "steps": model.step}


@app.post("/fact")
def add_fact(req: FactReq):
    with DATA_LOCK:
        DATA["facts"].append({"user_id": req.user_id, "fact": req.fact, "ts": int(time.time() * 1000)})
        with open(CFG["data_file"], "w", encoding="utf-8") as f:
            json.dump(DATA, f)
    return {"stored": True, "total": len(DATA["facts"])}


@app.post("/ingest")
def ingest():
    rebuild_knowledge_index()
    with train_lock:
        if os.path.exists(CFG["data_file"]):
            with open(CFG["data_file"], "r", encoding="utf-8") as f:
                data = json.load(f)
            pairs = data.get("pairs", [])
        else:
            pairs = []
        train_queue.extend(pairs)
        pending_pairs += len(pairs)
    return {"queued": len(pairs), "chunks": len(CHUNKS)}


@app.post("/save")
def save():
    save_weights()
    return {"saved": True}


@app.post("/reload")
def reload_config():
    global CFG
    with open("config.json", "r", encoding="utf-8") as f:
        new_cfg = json.load(f)
    for k in ("temperature", "top_k", "max_gen_tokens", "rep_penalty", "recall_top", "recall_min_score", "steps_per_chat", "history_turns", "auto_extract_every"):
        if k in new_cfg:
            CFG[k] = new_cfg[k]
    rebuild_knowledge_index()
    return {"reloaded": True, "chunks": len(CHUNKS), "steps_per_chat": CFG["steps_per_chat"]}


@app.get("/status", response_model=StatusResp)
def status():
    with DATA_LOCK:
        facts_n = len(DATA.get("facts", []))
    return StatusResp(
        params=model.param_count(),
        step=model.step,
        vocab=len(tok.tokens),
        pending=pending_pairs,
        training=False,
        facts=facts_n,
        chunks=len(CHUNKS),
    )


@app.on_event("startup")
def startup():
    rebuild_knowledge_index()
    print(f"[engine] ready params={model.param_count():,} vocab={len(tok.tokens)} chunks={len(CHUNKS)} steps_per_chat={CFG['steps_per_chat']}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
