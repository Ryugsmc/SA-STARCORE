import json
import os
import sys
import torch

from tokenizer import BPETokenizer
from model import Transformer
from cognitive import (
    HybridKnowledgeBase,
    LayeredMemory,
    ReasoningEngine,
    ContextEngine,
    SelfEvaluator,
    write_json_atomic,
)


def test_tokenizer_roundtrip():
    tok = BPETokenizer("vocab.json", 3072)
    samples = [
        "Halo dunia!",
        "Nama saya Mamat.\nSaya tinggal di Jakarta.",
        "1+1 = 2; 10 / 2 = 5",
        "Karakter unik: é, ñ, 日本語.",
    ]
    for s in samples:
        enc = tok.encode(s, add_special=False)
        dec = tok.decode(enc)
        assert dec == s, f"Roundtrip gagal: {s!r} != {dec!r}"
    print("PASS test_tokenizer_roundtrip")


def test_gradient_accumulation():
    cfg = {
        "vocab_size": 64,
        "context_len": 16,
        "embed_dim": 32,
        "num_heads": 2,
        "num_layers": 1,
        "ffn_dim": 64,
        "dropout": 0.0,
        "label_smoothing": 0.0,
    }
    torch.manual_seed(42)
    m = Transformer(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(4, 60, (2, 16))
    y = torch.randint(4, 60, (2, 16))
    opt.zero_grad()
    accum = 4
    start_step = m.step
    micro = 0
    for _ in range(accum):
        _, loss, _ = m(x, y)
        (loss / accum).backward()
        micro += 1
        if micro == accum:
            opt.step()
            opt.zero_grad()
            m.step += 1
            micro = 0
    assert m.step == start_step + 1, f"Step harus naik 1, dapat {m.step - start_step}"
    print("PASS test_gradient_accumulation")


def test_knowledge_retrieval():
    kb = HybridKnowledgeBase("knowledge")
    n = kb.build()
    if n == 0:
        print("SKIP test_knowledge_retrieval (knowledge kosong)")
        return
    res = kb.search("jelaskan tentang pertanian", top_k=3, min_score=0.1)
    assert len(res) > 0, "Retrieval harus menemukan chunk"
    ans = kb.extract_answer("pertanian", res)
    assert ans and ans["source"], "Harus ada atribusi sumber"
    print(f"PASS test_knowledge_retrieval ({n} chunks)")


def test_memory():
    data = {"facts": [], "notes": [], "chats": {}, "curated_pairs": [], "raw_chats": []}
    mem = LayeredMemory(data, lambda: write_json_atomic("test_mem.json", data))
    u = []
    a1, _ = mem.extract_and_store("u1", "nama saya Mamat")
    a2, _ = mem.extract_and_store("u1", "saya tinggal di Bandung")
    a3, _ = mem.extract_and_store("u1", "nama saya Mamat Buldoser")
    assert any(f["attribute"] == "nama" and f["value"] == "Mamat Buldoser" for f in data["facts"])
    rec = mem.recall_facts("u1", "dimana saya tinggal")
    assert any("Bandung" in r for r in rec)
    if os.path.exists("test_mem.json"):
        os.remove("test_mem.json")
    print("PASS test_memory")


def test_reasoning():
    r1 = ReasoningEngine.try_solve("berapa 25 * 4 + 10")
    assert r1["handled"] and "110" in r1["answer"]
    r2 = ReasoningEngine.try_solve("Semua manusia adalah fana. Mamat adalah manusia. Apakah Mamat fana?")
    assert r2["handled"] and "Ya" in r2["answer"]
    print("PASS test_reasoning")


def test_context_and_evaluator():
    hist = [{"role": "user", "content": "Saya belajar fotosintesis kemarin"}]
    q = ContextEngine.resolve_coreference("jelaskan lebih detail tentang itu", hist)
    assert "fotosintesis" in q.lower()
    ev = SelfEvaluator.evaluate("apa itu pertanian", "asdfasdfasdf", [], [])
    assert not ev["passed"]
    print("PASS test_context_and_evaluator")


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_gradient_accumulation()
    test_knowledge_retrieval()
    test_memory()
    test_reasoning()
    test_context_and_evaluator()
    print("\nSEMUA TEST SELESAI.")
