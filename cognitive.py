import ast
import json
import math
import os
import re
import time
from collections import Counter

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dalam", "dengan", "atau",
    "ini", "itu", "adalah", "ialah", "sebuah", "seorang", "para", "akan", "telah",
    "sudah", "belum", "tidak", "bukan", "juga", "sangat", "lebih", "bisa", "dapat",
    "harus", "mau", "ingin", "saya", "aku", "kamu", "anda", "dia", "mereka", "kami",
    "kita", "apa", "siapa", "kapan", "dimana", "mana", "kenapa", "mengapa", "bagaimana",
    "berapa", "apakah", "adakah", "the", "a", "an", "is", "are", "of", "to", "in",
    "on", "for", "and", "or", "what", "who", "how", "why", "when", "where",
}

SUFFIXES = ("nya", "kan", "an", "lah", "kah", "pun", "i")
PREFIXES = (
    "meng", "meny", "mem", "men", "me", "peng", "peny", "pem", "pen", "pe",
    "ber", "be", "di", "ter", "ke", "se",
)


def light_stem(word):
    w = word.lower()
    if len(w) <= 4:
        return w
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 4:
            w = w[len(p):]
            break
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 4:
            w = w[:-len(s)]
            break
    return w


def normalize_tokens(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    toks = text.split()
    out = []
    for t in toks:
        if t in STOPWORDS:
            continue
        st = light_stem(t)
        if st and st not in STOPWORDS:
            out.append(st)
    return out


def raw_tokens(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return text.split()


def char_ngrams(text, n=3):
    t = " " + re.sub(r"\s+", " ", text.lower().strip()) + " "
    return [t[i:i + n] for i in range(max(0, len(t) - n + 1))]


def bigrams(tokens):
    return [tokens[i] + "_" + tokens[i + 1] for i in range(len(tokens) - 1)]


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def write_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False))
    os.replace(tmp, path)


def compress_history(history, max_chars=280):
    if not history:
        return ""
    key_tokens = []
    for h in reversed(history):
        for w in raw_tokens(h.get("content", "")):
            if w not in STOPWORDS and len(w) >= 4 and w not in key_tokens:
                key_tokens.append(w)
        if len(key_tokens) >= 18:
            break
    if not key_tokens:
        return ""
    return " ".join(key_tokens[:18])[:max_chars]


class HybridKnowledgeBase:
    def __init__(self, knowledge_dir):
        self.knowledge_dir = knowledge_dir
        self.chunks = []
        self.docs_tokens = []
        self.df = Counter()
        self.idf = {}
        self.avgdl = 1.0

    def _chunk_text(self, text, max_words=90, overlap=12):
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks = []
        for p in paras:
            words = p.split()
            if len(words) <= max_words:
                chunks.append(p)
            else:
                step = max(1, max_words - overlap)
                for i in range(0, len(words), step):
                    piece = " ".join(words[i:i + max_words])
                    if piece.strip():
                        chunks.append(piece)
                    if i + max_words >= len(words):
                        break
        return chunks

    def build(self):
        self.chunks = []
        if not os.path.isdir(self.knowledge_dir):
            self.docs_tokens = []
            self.df = Counter()
            self.idf = {}
            return 0
        for fn in sorted(os.listdir(self.knowledge_dir)):
            if not fn.lower().endswith((".txt", ".md", ".text")):
                continue
            path = os.path.join(self.knowledge_dir, fn)
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            for ch in self._chunk_text(text):
                self.chunks.append({"text": ch, "source": fn})

        self.docs_tokens = []
        self.df = Counter()
        total_len = 0
        for item in self.chunks:
            toks = normalize_tokens(item["text"])
            grams = char_ngrams(item["text"], 3)
            bigs = bigrams(toks)
            combined = toks + bigs + grams
            self.docs_tokens.append(combined)
            total_len += len(combined)
            for t in set(combined):
                self.df[t] += 1
        N = max(1, len(self.chunks))
        self.idf = {t: math.log((N - n + 0.5) / (n + 0.5) + 1.0) for t, n in self.df.items()}
        self.avgdl = total_len / N if N else 1.0
        return len(self.chunks)

    def _bm25(self, query, doc_idx):
        toks = normalize_tokens(query)
        if not toks:
            return 0.0
        q_grams = char_ngrams(query, 3)
        q_bigs = bigrams(toks)
        k1, b = 1.5, 0.75
        doc = self.docs_tokens[doc_idx]
        dl = len(doc)
        tf = Counter(doc)
        score = 0.0
        for term, weight in (
            [(t, 1.5) for t in set(toks)]
            + [(bg, 2.0) for bg in set(q_bigs)]
            + [(g, 0.35) for g in set(q_grams)]
        ):
            f = tf.get(term, 0)
            if f == 0:
                continue
            idf = self.idf.get(term, 0.5)
            denom = f + k1 * (1 - b + b * dl / max(self.avgdl, 1.0))
            score += weight * idf * (f * (k1 + 1)) / max(denom, 1e-6)
        return score

    def _rerank(self, query, candidates):
        q_toks = set(normalize_tokens(query))
        ranked = []
        for s, i in candidates:
            item = self.chunks[i]
            text = item["text"]
            toks = set(normalize_tokens(text))
            overlap = len(q_toks & toks) / max(1, len(q_toks))
            answer_boost = 0.2 if re.search(r"\b(adalah|ialah|merupakan)\b", text.lower()) else 0.0
            score = s * (1.0 + overlap) + answer_boost
            ranked.append((score, s, i, item))
        ranked.sort(reverse=True)
        return ranked

    def search(self, query, top_k=3, min_score=0.15, source_filter=None):
        if not self.chunks:
            return []
        raw_scored = []
        for i in range(len(self.chunks)):
            if source_filter:
                src = self.chunks[i].get("source", "").lower()
                if not any(src.startswith(p.lower()) or p.lower() in src for p in source_filter):
                    continue
            s = self._bm25(query, i)
            if s > 0:
                raw_scored.append((s, i))
        if not raw_scored:
            return []
        reranked = self._rerank(query, raw_scored)
        max_raw = max(r[1] for r in reranked)
        results = []
        for final_s, raw_s, i, item in reranked:
            norm = raw_s / max_raw
            if norm < min_score and results:
                break
            results.append({
                "text": item["text"],
                "source": item["source"],
                "score": round(final_s / reranked[0][0], 4),
                "raw_score": round(raw_s, 4),
            })
            if len(results) >= top_k:
                break
        return results

    def extract_answer(self, query, results):
        if not results:
            return None
        q_toks = set(normalize_tokens(query))
        best_sent = None
        best_score = -1.0
        for res in results:
            lines = res["text"].split("\n")
            for idx, line in enumerate(lines):
                line_clean = line.strip()
                if not line_clean:
                    continue
                if line_clean.lower().startswith("user "):
                    if idx + 1 < len(lines) and lines[idx + 1].strip().lower().startswith("ai "):
                        line_clean = lines[idx + 1].strip()[3:].strip()
                s_toks = set(normalize_tokens(line_clean))
                overlap = len(q_toks & s_toks)
                position_bonus = 0.3 * (1.0 - idx / max(1, len(lines)))
                answer_bonus = 0.2 if re.search(r"\b(adalah|ialah|merupakan)\b", line_clean.lower()) else 0.0
                score = overlap + res["score"] * 0.5 + position_bonus + answer_bonus
                if score > best_score:
                    best_score = score
                    best_sent = (line_clean, res["source"])
        if best_sent:
            return {"text": best_sent[0], "source": best_sent[1]}
        return {"text": results[0]["text"][:500], "source": results[0]["source"]}


class LayeredMemory:
    def __init__(self, data_ref, save_fn):
        self.data = data_ref
        self.save_fn = save_fn
        self.data.setdefault("facts", [])
        self.data.setdefault("notes", [])
        self.data.setdefault("chats", {})
        self.data.setdefault("curated_pairs", [])
        self.data.setdefault("raw_chats", [])

    def _user_facts(self, user_id):
        return [f for f in self.data["facts"] if f.get("user_id") == user_id]

    def save_chat_turn(self, user_id, role, content):
        hist = self.data["chats"].setdefault(user_id, [])
        hist.append({"role": role, "content": content, "ts": int(time.time() * 1000)})
        if len(hist) > 24:
            self.data["chats"][user_id] = hist[-24:]
        self.save_fn()

    def get_working_memory(self, user_id, turns=4):
        hist = self.data["chats"].get(user_id, [])
        return hist[-turns * 2:]

    def extract_and_store(self, user_id, text):
        t = text.strip()
        if not t:
            return [], None
        if re.match(r"^(lupakan|hapus ingatan|reset memori)", t, flags=re.IGNORECASE):
            self.data["facts"] = [f for f in self.data["facts"] if f.get("user_id") != user_id]
            self.data["notes"] = [n for n in self.data["notes"] if n.get("user_id") != user_id]
            self.save_fn()
            return [], "Baik, semua fakta dan memori tentang Anda sudah dihapus."

        matched = False
        updates = []
        patterns = [
            (r"^(?:ingat\s+ya[\s,:]*|catat[\s,:]*|tolong ingat[\s,:]*)(.+)$", "catatan"),
            (r"nama\s+(?:saya|aku|ku)\s+(?:adalah\s+|ialah\s+)?([a-zA-Z0-9 _-]{2,40})", "nama"),
            (r"(?:umur|usia)\s+(?:saya|aku|ku)\s+(?:adalah\s+)?(\d{1,3})", "umur"),
            (r"(?:saya|aku)\s+tinggal\s+di\s+([a-zA-Z0-9 _-]{2,50})", "lokasi"),
            (r"(?:saya|aku)\s+(?:bekerja|kerja)\s+sebagai\s+([a-zA-Z0-9 _-]{2,50})", "pekerjaan"),
            (r"(?:saya|aku)\s+(suka|menyukai)\s+([a-zA-Z0-9 _-]{2,60})", "suka"),
            (r"(?:saya|aku)\s+(tidak suka|benci)\s+([a-zA-Z0-9 _-]{2,60})", "tidak_suka"),
        ]
        for pat, attr in patterns:
            m = re.search(pat, t, flags=re.IGNORECASE)
            if m:
                if attr in ("suka", "tidak_suka"):
                    val = m.group(2).strip()
                else:
                    val = m.group(1).strip()
                if val:
                    self._upsert_fact(user_id, attr, val, raw=t)
                    updates.append((attr, val))
                    matched = True
                    break
        if matched:
            return updates, f"Baik, saya ingat: {', '.join(f'{a} = {v}' for a, v in updates)}."
        return [], None

    def _upsert_fact(self, user_id, attr, value, raw=None, importance=0.8):
        facts = self.data["facts"]
        for f in facts:
            if f.get("user_id") == user_id and f.get("attribute") == attr:
                if f.get("value", "").lower() == value.lower():
                    f["updated_at"] = int(time.time() * 1000)
                    f["importance"] = max(float(f.get("importance", 0.5)), importance)
                    self.save_fn()
                    return
                f["value"] = value
                f["raw"] = raw or f"{attr}: {value}"
                f["updated_at"] = int(time.time() * 1000)
                f["importance"] = importance
                self.save_fn()
                return
        facts.append({
            "user_id": user_id,
            "attribute": attr,
            "value": value,
            "raw": raw or f"{attr}: {value}",
            "importance": importance,
            "updated_at": int(time.time() * 1000),
        })
        self.save_fn()

    def recall_facts(self, user_id, query, top_k=3):
        facts = self._user_facts(user_id)
        if not facts:
            return []
        low = query.lower()
        if re.search(r"(ingat|memori|fakta|tentang aku|tentang saya)", low) and len(low.split()) <= 8:
            return [f"{f['attribute']}: {f['value']}" for f in facts[-top_k:]]
        q_toks = set(normalize_tokens(query))
        q_grams = set(char_ngrams(query, 3))
        scored = []
        now = time.time() * 1000
        for f in facts:
            text = f"{f.get('attribute', '')} {f.get('value', '')} {f.get('raw', '')}"
            ftoks = set(normalize_tokens(text))
            fgrams = set(char_ngrams(text, 3))
            overlap = len(q_toks & ftoks)
            gram_overlap = len(q_grams & fgrams) / max(1, len(q_grams))
            age_days = max(0.0, (now - f.get("updated_at", now)) / 86400000.0)
            recency = 1.0 / (1.0 + age_days * 0.1)
            score = overlap * 1.5 + gram_overlap * 0.5 + float(f.get("importance", 0.5)) * 0.2 + recency * 0.1
            if overlap > 0 or gram_overlap > 0.35:
                scored.append((score, f"{f['attribute']}: {f['value']}"))
        scored.sort(reverse=True)
        return [txt for _, txt in scored[:top_k]]


class ReasoningEngine:
    @staticmethod
    def _normalize_math_text(text):
        t = text.lower()
        t = t.replace("×", "*").replace("✕", "*").replace("÷", "/")
        t = t.replace("−", "-").replace("–", "-").replace("—", "-")
        t = t.replace("^", "**")
        t = t.replace("pangkat", "**")
        t = re.sub(r"\b(tambah|ditambah|plus)\b", "+", t)
        t = re.sub(r"\b(kurang|dikurang|minus)\b", "-", t)
        t = re.sub(r"\b(kali|dikali|times)\b", "*", t)
        t = re.sub(r"\b(bagi|dibagi|divided by)\b", "/", t)
        t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)
        return t

    @staticmethod
    def _safe_eval_math(expr):
        node = ast.parse(expr, mode="eval")

        def ev(n):
            if isinstance(n, ast.Expression):
                return ev(n.body)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                v = ev(n.operand)
                return +v if isinstance(n.op, ast.UAdd) else -v
            if isinstance(n, ast.BinOp):
                left, right = ev(n.left), ev(n.right)
                if isinstance(n.op, ast.Add):
                    return left + right
                if isinstance(n.op, ast.Sub):
                    return left - right
                if isinstance(n.op, ast.Mult):
                    return left * right
                if isinstance(n.op, ast.Div):
                    return left / right
                if isinstance(n.op, ast.FloorDiv):
                    return left // right
                if isinstance(n.op, ast.Mod):
                    return left % right
                if isinstance(n.op, ast.Pow):
                    if abs(right) > 100:
                        raise ValueError("eksponen terlalu besar")
                    return left ** right
            raise ValueError("operasi tidak didukung")

        return ev(node)

    @classmethod
    def try_solve(cls, query):
        q = query.strip()
        low = cls._normalize_math_text(q)
        expr_match = re.search(r"[-+*/%().\d\s]+", low)
        if expr_match:
            candidate = re.sub(r"\s+", "", expr_match.group(0).strip())
            if re.search(r"\d", candidate) and re.search(r"[-+*/%]", candidate):
                try:
                    val = cls._safe_eval_math(candidate)
                    if isinstance(val, float) and val.is_integer():
                        val = int(val)
                    return {
                        "handled": True,
                        "answer": f"Hasil perhitungan: {q} = {val}",
                        "steps": f"1) Normalisasi ekspresi: {candidate}\n2) Evaluasi aritmetika: {val}",
                        "confidence": 0.99,
                        "source": "reasoning",
                    }
                except Exception:
                    pass

        sents = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+|\n+", q) if s.strip()]
        universal = None
        instance = None
        question = None
        for s in sents:
            s_clean = s.rstrip("?.!")
            mu = re.match(r"^semua\s+([a-z0-9_]+)\s+adalah\s+([a-z0-9_]+)$", s_clean)
            if mu:
                universal = mu.groups()
                continue
            mq = re.match(r"^(?:apakah|apakah benar)\s+([a-z0-9_]+)\s+(?:adalah\s+)?([a-z0-9_]+)$", s_clean)
            if mq:
                question = mq.groups()
                continue
            mi = re.match(r"^([a-z0-9_]+)\s+adalah\s+(?:sebuah\s+|seorang\s+)?([a-z0-9_]+)$", s_clean)
            if mi:
                instance = mi.groups()

        if universal and instance and question:
            a, b = universal
            c, d = instance
            e, f = question
            if d == a and e == c and f == b:
                return {
                    "handled": True,
                    "answer": f"Ya, benar. Karena semua {a} adalah {b}, dan {c} adalah {a}, maka {e} adalah {f}.",
                    "steps": f"Premis 1: semua {a} -> {b}; Premis 2: {c} -> {a}; Kesimpulan: {e} -> {b}",
                    "confidence": 0.95,
                    "source": "reasoning",
                }
        return {"handled": False}


class ContextEngine:
    @staticmethod
    def detect_intent(text):
        t = text.strip().lower()
        if not t:
            return "CHAT"
        if re.match(r"^(halo|hai|hi|hello|pagi|siang|sore|malam|assalamualaikum)\b", t):
            return "GREETING"
        if re.search(r"\b(siapa kamu|nama kamu|kamu siapa|apa itu sa.?star|sa star core|sa starcore)\b", t):
            return "IDENTITY"
        if re.match(r"^(ingat|catat|tolong ingat|lupakan|hapus ingatan)", t) or re.search(
            r"\b(nama saya|nama aku|umur saya|aku tinggal|saya tinggal)\b", t
        ):
            return "TEACH"
        if re.search(r"\b(status|statistik|berapa step|model info)\b", t):
            return "STATUS"
        if re.search(r"\b(evaluasi|benchmark|test)\b", t):
            return "EVAL"
        if re.search(r"\d+\s*[+\-*/^%×÷]\s*\d+|\b(berapa|hitung|hasil dari)\b", t):
            return "REASONING"
        if re.search(r"\b(jelaskan|apa itu|apa yang|bagaimana|kenapa|mengapa|kapan|dimana)\b", t):
            return "QUESTION"
        return "CHAT"

    @staticmethod
    def resolve_coreference(query, history):
        low = query.lower()
        if not re.search(r"\b(itu|tersebut|tadi|sebelumnya|hal itu|dia)\b", low):
            return query
        topic = None
        for h in reversed(history):
            content = h.get("content", "")
            toks = [w for w in raw_tokens(content) if w not in STOPWORDS and len(w) >= 3]
            if toks:
                topic = " ".join(toks[:3])
                break
        if topic:
            return f"{query} {topic}"
        return query

    @staticmethod
    def build_prompt(tokenizer, cfg, identity_line, facts, knowledge_chunks, history, user_msg):
        model_cfg = cfg.get("model", cfg)
        max_len = max(8, int(model_cfg["context_len"]) - 1)
        vocab_cap = max(1, int(model_cfg["vocab_size"]) - 1)
        summary = compress_history(history)
        tail = f"User: {user_msg}\nAI:"
        parts = [identity_line]
        if facts:
            parts.append("Fakta: " + " | ".join(facts))
        if knowledge_chunks:
            parts.append("Konteks: " + " ".join(knowledge_chunks))
        if summary:
            parts.append("Ringkasan riwayat: " + summary)
        parts.append(tail)
        full = "\n".join(parts)
        try:
            ids = tokenizer.encode(full, add_special=False, allow_grow=False)
        except TypeError:
            ids = tokenizer.encode(full)
        while len(ids) > max_len and len(parts) > 2:
            parts.pop(-2)
            full = "\n".join(parts)
            try:
                ids = tokenizer.encode(full, add_special=False, allow_grow=False)
            except TypeError:
                ids = tokenizer.encode(full)
        if len(ids) > max_len:
            ids = ids[-max_len:]
        ids = [i if 0 <= i <= vocab_cap else 1 for i in ids]
        return ids


class SelfEvaluator:
    @staticmethod
    def evaluate(query, candidate, knowledge_results, facts):
        cand = (candidate or "").strip()
        reasons = []
        if not cand:
            return {
                "passed": False,
                "score": 0.0,
                "reasons": ["kosong"],
                "fallback": "Maaf, saya belum memiliki informasi yang cukup untuk menjawab itu.",
            }

        if len(cand) < 12:
            reasons.append("terlalu pendek")
        if re.search(r"(.)\1{6,}", cand):
            reasons.append("repetisi karakter")
        words = cand.split()
        if len(words) >= 8 and len(set(w.lower() for w in words)) / len(words) < 0.35:
            reasons.append("repetisi kata tinggi")
        weird_chars = sum(1 for ch in cand if ord(ch) > 127)
        if len(cand) > 0 and weird_chars / len(cand) > 0.3:
            reasons.append("karakter tidak wajar")

        q_toks = set(normalize_tokens(query))
        c_toks = set(normalize_tokens(cand))
        q_overlap = len(q_toks & c_toks) / max(1, len(q_toks))

        if reasons:
            grounded = SelfEvaluator.pick_grounded(query, knowledge_results, facts)
            if grounded:
                return {
                    "passed": False,
                    "score": 0.2,
                    "reasons": reasons,
                    "fallback": grounded["text"],
                    "source": grounded["source"],
                }
            return {
                "passed": False,
                "score": 0.1,
                "reasons": reasons,
                "fallback": "Maaf, model saya belum cukup terlatih untuk topik itu. Tambahkan pengetahuan di folder knowledge/ atau ajari dengan 'ingat ya ...'.",
            }

        supported = False
        if knowledge_results:
            best_ov = 0.0
            for kr in knowledge_results:
                ktoks = set(normalize_tokens(kr["text"]))
                ov = len(c_toks & ktoks) / max(1, len(c_toks))
                best_ov = max(best_ov, ov)
            if best_ov > 0.15:
                supported = True
        if facts and any(f.split(":")[-1].strip().lower() in cand.lower() for f in facts):
            supported = True

        if not supported:
            grounded = SelfEvaluator.pick_grounded(query, knowledge_results, facts)
            if grounded:
                return {
                    "passed": False,
                    "score": 0.25,
                    "reasons": ["tidak didukung bukti"],
                    "fallback": grounded["text"],
                    "source": grounded["source"],
                }
            return {
                "passed": False,
                "score": 0.15,
                "reasons": ["tidak didukung bukti"],
                "fallback": "Maaf, saya tidak memiliki bukti yang cukup untuk menjawab itu.",
            }

        score = 0.6
        if q_overlap > 0.05:
            score += 0.25
        score = min(1.0, score)
        return {"passed": True, "score": round(score, 3), "reasons": [], "supported": True}

    @staticmethod
    def pick_grounded(query, knowledge_results, facts):
        if knowledge_results:
            q_toks = set(normalize_tokens(query))
            best = None
            best_s = -1
            for kr in knowledge_results:
                for sent in split_sentences(kr["text"]):
                    s_toks = set(normalize_tokens(sent))
                    sc = len(q_toks & s_toks) + kr["score"] * 0.5
                    if sc > best_s:
                        best_s = sc
                        best = {"text": sent, "source": kr["source"]}
            if best:
                return best
        if facts:
            return {"text": "Yang saya ingat: " + "; ".join(facts), "source": "memory"}
        return None
