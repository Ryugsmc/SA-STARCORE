import json
import math
import os
import re
import threading
import time
import traceback
from typing import List

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from model import Transformer
from tokenizer import BPETokenizer
from cognitive import (
    HybridKnowledgeBase,
    LayeredMemory,
    ReasoningEngine,
    ContextEngine,
    SelfEvaluator,
    write_json_atomic,
    normalize_tokens,
)

with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

CFG.setdefault("recall_top", 3)
CFG.setdefault("recall_min_score", 0.15)
CFG.setdefault("steps_per_chat", 1)
CFG.setdefault("history_turns", 4)
CFG.setdefault("curated_train_threshold", 2)
CFG.setdefault("max_queue_size", 64)

tok = BPETokenizer(CFG["vocab_file"], CFG["model"]["vocab_size"])
model = Transformer(CFG["model"])

if os.path.exists(CFG["weights_file"]):
    try:
        model.load(CFG["weights_file"])
        print(f"[engine] loaded weights step={model.step}")
    except Exception as e:
        print(f"[engine] load weights gagal ({e}), fallback fresh model")
        model = Transformer(CFG["model"])

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CFG["train"]["lr"],
    weight_decay=CFG["train"]["weight_decay"],
)

DATA_LOCK = threading.Lock()
if os.path.exists(CFG["data_file"]):
    with open(CFG["data_file"], "r", encoding="utf-8") as f:
        DATA = json.load(f)
else:
    DATA = {"curated_pairs": [], "raw_chats": [], "facts": [], "chats": {}}

DATA.setdefault("curated_pairs", [])
DATA.setdefault("raw_chats", [])
DATA.setdefault("facts", [])
DATA.setdefault("chats", {})


def save_data():
    with DATA_LOCK:
        write_json_atomic(CFG["data_file"], DATA)


memory = LayeredMemory(DATA, save_data)
kb = HybridKnowledgeBase(CFG["knowledge_dir"])
kb.build()

TRAIN_LOCK = threading.Lock()
train_queue: List[dict] = []
pending_pairs = 0
last_val_ppl = None

app = FastAPI()

IDENTITY_LINE = (
    "Kamu adalah SA Star core-1, model bahasa neural yang dilatih dari nol tanpa API eksternal. "
    "Jawab jujur, ringkas, dan gunakan fakta atau konteks jika tersedia."
)

IDENTITY_FILES = ("00-identitas", "01-identitas", "03-dialog-identitas")


class ChatReq(BaseModel):
    user_id: str
    message: str


class ChatResp(BaseModel):
    reply: str
    source: str = "model"
    confidence: float = 0.0
    sources: List[str] = []


class TeachReq(BaseModel):
    user_id: str
    fact: str
    ai: str = ""


class TrainReq(BaseModel):
    user: str
    ai: str
    verified: bool = False
    user_id: str = "global"


class FeedbackReq(BaseModel):
    user_id: str
    user_msg: str
    ai_msg: str
    rating: int


class StatusResp(BaseModel):
    params: int
    step: int
    vocab: int
    pending: int
    training: bool
    facts: int
    chunks: int
    curated_pairs: int
    val_ppl: float


def save_weights():
    model.save(CFG["weights_file"], extra={"val_ppl": last_val_ppl})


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


def train_on_pairs(pairs, do_step=True):
    global last_val_ppl
    if not pairs:
        return 0.0
    accum = int(CFG["train"]["grad_accum"])
    bs = int(CFG["train"]["batch_size"])
    model.train()
    optimizer.zero_grad()
    micro = 0
    total_loss = 0.0
    count = 0
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        texts = [f"User: {p['user']}\nAI: {p['ai']}" for p in chunk]
        x, y = make_batch(texts)
        if x is None:
            continue
        _, loss, _ = model(x, y)
        (loss / accum).backward()
        total_loss += loss.item()
        count += 1
        micro += 1
        if micro >= accum and do_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            model.step += 1
            micro = 0
            if model.step % CFG["train"]["log_every"] == 0:
                print(f"[train] step={model.step} loss={total_loss / max(1, count):.4f}")
    if do_step and micro > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        model.step += 1
    return total_loss / max(1, count)


def enqueue_curated(user_id, user_msg, ai_msg):
    global pending_pairs
    user_msg = (user_msg or "").strip()
    ai_msg = (ai_msg or "").strip()
    if not user_msg or not ai_msg:
        return
    with TRAIN_LOCK:
        if len(train_queue) >= CFG["max_queue_size"]:
            return
        item = {"user_id": str(user_id), "user": user_msg, "ai": ai_msg, "ts": int(time.time() * 1000)}
        train_queue.append(item)
        pending_pairs = len(train_queue)
    with DATA_LOCK:
        DATA["curated_pairs"].append(item)
        if len(DATA["curated_pairs"]) > 2000:
            DATA["curated_pairs"] = DATA["curated_pairs"][-2000:]
    save_data()


def worker_loop():
    global pending_pairs
    while True:
        time.sleep(2)
        if pending_pairs < CFG["curated_train_threshold"]:
            continue
        with TRAIN_LOCK:
            batch = train_queue[:8]
            if not batch:
                continue
            del train_queue[:len(batch)]
            pending_pairs = len(train_queue)
        try:
            replay_ratio = float(CFG["train"].get("replay_ratio", 0.3))
            replay = []
            with DATA_LOCK:
                pool = DATA["curated_pairs"][:-len(batch)] if len(DATA["curated_pairs"]) > len(batch) else []
                if pool and replay_ratio > 0:
                    k = min(len(pool), max(1, int(len(batch) * replay_ratio)))
                    replay = pool[-k:]
            loss = train_on_pairs(replay + batch, do_step=True)
            save_weights()
            print(f"[worker] trained {len(batch)} curated (+{len(replay)} replay) loss={loss:.4f} step={model.step}")
        except Exception as e:
            print(f"[worker] error: {e}")


def safe_answer_from_kb(query, kb_results):
    if not kb_results:
        return None
    try:
        ans = kb.extract_answer(query, kb_results)
    except Exception:
        ans = None
    if not ans:
        return None
    text = (ans.get("text") or "").strip()
    src = ans.get("source") or (kb_results[0].get("source") if kb_results else "")
    if not text:
        return None
    return {"text": text, "source": str(src)}


def answer_identity():
    ident = kb.search(
        "SA Star core-1 identitas model neural dari nol",
        top_k=2,
        min_score=0.0,
        source_filter=IDENTITY_FILES,
    )
    if not ident:
        return None
    best = None
    for res in ident:
        for sent in res["text"].split("\n"):
            s = sent.strip()
            low = s.lower()
            if low.startswith("ai ") and len(s) > 10:
                return {"text": s[3:].strip(), "source": res["source"]}
            if ("sa star core-1" in low or "sa starcore-1" in low) and "adalah" in low and not low.startswith("user"):
                if best is None or len(s) > len(best["text"]):
                    best = {"text": s, "source": res["source"]}
    if best:
        return best
    ans = safe_answer_from_kb("SA Star core-1", ident)
    if ans:
        text = ans["text"]
        low = text.lower()
        if low.startswith("user "):
            return {"text": "Saya SA Star core-1, model bahasa neural yang dilatih dari nol tanpa API eksternal.", "source": ans["source"]}
        return ans
    return None


@app.post("/chat", response_model=ChatResp)
def chat(req: ChatReq):
    try:
        uid = str(req.user_id)
        user_msg = (req.message or "").strip()
        if not user_msg:
            return ChatResp(reply="Silakan kirim pesan.", source="system", confidence=1.0)

        intent = ContextEngine.detect_intent(user_msg)
        working = memory.get_working_memory(uid, CFG["history_turns"])

        if intent == "TEACH":
            updates, ack = memory.extract_and_store(uid, user_msg)
            if ack:
                memory.save_chat_turn(uid, "user", user_msg)
                memory.save_chat_turn(uid, "assistant", ack)
                if updates:
                    enqueue_curated(uid, user_msg, ack)
                return ChatResp(reply=ack, source="memory", confidence=0.95)

        if intent == "GREETING":
            reply = "Halo! Saya SA Star core-1. Ada yang bisa saya bantu?"
            memory.save_chat_turn(uid, "user", user_msg)
            memory.save_chat_turn(uid, "assistant", reply)
            return ChatResp(reply=reply, source="identity", confidence=0.99)

        resolved_query = ContextEngine.resolve_coreference(user_msg, working)

        if intent == "REASONING":
            res = ReasoningEngine.try_solve(user_msg)
            if res.get("handled"):
                reply = res["answer"]
                if res.get("steps"):
                    reply += f"\n\nLangkah:\n{res['steps']}"
                memory.save_chat_turn(uid, "user", user_msg)
                memory.save_chat_turn(uid, "assistant", reply)
                return ChatResp(reply=reply, source="reasoning", confidence=float(res.get("confidence", 0.95)))

        facts = memory.recall_facts(uid, resolved_query, top_k=3)
        kb_results = kb.search(resolved_query, top_k=CFG["recall_top"], min_score=CFG["recall_min_score"])

        if intent == "IDENTITY":
            ans = answer_identity()
            if ans:
                memory.save_chat_turn(uid, "user", user_msg)
                memory.save_chat_turn(uid, "assistant", ans["text"])
                return ChatResp(reply=ans["text"], source="knowledge", confidence=0.95, sources=[ans["source"]])

        grounded = safe_answer_from_kb(resolved_query, kb_results)

        if grounded:
            reply = grounded["text"]
            source = "knowledge"
            sources = [grounded["source"]]
            confidence = 0.9
            memory.save_chat_turn(uid, "user", user_msg)
            memory.save_chat_turn(uid, "assistant", reply)
            with DATA_LOCK:
                DATA["raw_chats"].append({
                    "user_id": uid,
                    "user": user_msg,
                    "ai": reply,
                    "source": source,
                    "ts": int(time.time() * 1000),
                })
                if len(DATA["raw_chats"]) > 1000:
                    DATA["raw_chats"] = DATA["raw_chats"][-1000:]
            save_data()
            return ChatResp(reply=reply, source=source, confidence=confidence, sources=sources)

        if not kb_results and intent == "QUESTION" and facts:
            reply = "Yang saya ingat: " + "; ".join(facts)
            memory.save_chat_turn(uid, "user", user_msg)
            memory.save_chat_turn(uid, "assistant", reply)
            return ChatResp(reply=reply, source="memory", confidence=0.85)

        prompt_ids = ContextEngine.build_prompt(
            tok,
            CFG,
            IDENTITY_LINE,
            facts,
            [r["text"] for r in kb_results],
            working,
            user_msg,
        )
        idx = torch.tensor([prompt_ids], dtype=torch.long)
        out = model.generate(
            idx,
            max_new_tokens=CFG["max_gen_tokens"],
            temperature=CFG["temperature"],
            top_k=CFG["top_k"],
            top_p=CFG.get("top_p", 0.9),
            rep_penalty=CFG["rep_penalty"],
        )
        gen_ids = out[0, len(prompt_ids):].tolist()
        raw_reply = tok.decode(gen_ids).strip()

        ev = SelfEvaluator.evaluate(user_msg, raw_reply, kb_results, facts)
        if ev.get("fallback"):
            reply = ev["fallback"]
            source = ev.get("source", "fallback")
            sources = [ev["source"]] if ev.get("source") in ("knowledge", "memory") else []
            confidence = ev.get("score", 0.3)
        else:
            reply = raw_reply
            source = "model"
            sources = []
            confidence = ev.get("score", 0.6)

        memory.save_chat_turn(uid, "user", user_msg)
        memory.save_chat_turn(uid, "assistant", reply)
        with DATA_LOCK:
            DATA["raw_chats"].append({
                "user_id": uid,
                "user": user_msg,
                "ai": reply,
                "source": source,
                "ts": int(time.time() * 1000),
            })
            if len(DATA["raw_chats"]) > 1000:
                DATA["raw_chats"] = DATA["raw_chats"][-1000:]
        save_data()

        return ChatResp(reply=reply, source=source, confidence=float(confidence), sources=sources)
    except Exception as e:
        print("[chat] ERROR:", e)
        traceback.print_exc()
        return ChatResp(
            reply="Maaf, terjadi kesalahan internal saat memproses pesan.",
            source="error",
            confidence=0.0,
        )


@app.post("/teach")
def teach(req: TeachReq):
    uid = str(req.user_id)
    updates, ack = memory.extract_and_store(uid, req.fact)
    reply = (req.ai or "").strip() or ack or f"Baik, saya ingat: {req.fact}"
    enqueue_curated(uid, req.fact, reply)
    return {"stored": True, "reply": reply}


@app.post("/train")
def train(req: TrainReq):
    if not req.verified:
        return {"queued": False, "reason": "Training hanya menerima data terkurasi (verified=true)."}
    enqueue_curated(req.user_id, req.user, req.ai)
    return {"queued": True, "pending": pending_pairs, "step": model.step}


@app.post("/feedback")
def feedback(req: FeedbackReq):
    if req.rating > 0:
        enqueue_curated(str(req.user_id), req.user_msg, req.ai_msg)
        return {"curated": True, "pending": pending_pairs}
    return {"curated": False, "message": "Feedback negatif dicatat, tidak dimasukkan ke training."}


@app.post("/ingest")
def ingest():
    chunks = kb.build()
    return {"indexed": chunks}


@app.post("/save")
def save():
    save_weights()
    save_data()
    return {"saved": True}


@app.post("/reload")
def reload_config():
    global CFG
    with open("config.json", "r", encoding="utf-8") as f:
        new_cfg = json.load(f)
    for k in ("temperature", "top_k", "top_p", "max_gen_tokens", "rep_penalty", "recall_top", "recall_min_score", "steps_per_chat"):
        if k in new_cfg:
            CFG[k] = new_cfg[k]
    chunks = kb.build()
    return {"reloaded": True, "chunks": chunks}


@app.get("/status", response_model=StatusResp)
def status():
    with DATA_LOCK:
        facts_n = len(DATA.get("facts", []))
        curated_n = len(DATA.get("curated_pairs", []))
    return StatusResp(
        params=model.param_count(),
        step=model.step,
        vocab=len(tok.tokens),
        pending=pending_pairs,
        training=pending_pairs >= CFG["curated_train_threshold"],
        facts=facts_n,
        chunks=len(kb.chunks),
        curated_pairs=curated_n,
        val_ppl=last_val_ppl or 0.0,
    )


@app.post("/eval")
def run_eval_endpoint():
    tests = []
    tests.append(("tokenizer_roundtrip", tok.decode(tok.encode("Halo dunia! 1+1=2\nSiap.")) == "Halo dunia! 1+1=2\nSiap."))
    r_kb = kb.search("pertanian", top_k=2)
    tests.append(("kb_retrieval", len(r_kb) > 0))
    res_math = ReasoningEngine.try_solve("12 * 4 + 8")
    tests.append(("reasoning_math", bool(res_math.get("handled")) and "56" in res_math.get("answer", "")))
    ev_bad = SelfEvaluator.evaluate("apa itu pertanian", "asdfasdfasdf", r_kb, [])
    tests.append(("evaluator_rejects_gibberish", not ev_bad["passed"]))
    passed = sum(1 for _, ok in tests if ok)
    return {"passed": passed, "total": len(tests), "details": [{"name": n, "ok": ok} for n, ok in tests]}


@app.on_event("startup")
def startup():
    threading.Thread(target=worker_loop, daemon=True).start()
    print(f"[engine] ready params={model.param_count():,} vocab={len(tok.tokens)} chunks={len(kb.chunks)} step={model.step}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
