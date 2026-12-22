import json
import os
import re
from collections import Counter

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIAL = 4

PRETOKEN_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^\s a-zA-Z0-9]+|\s+(?!\S)|\s+"""
)


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


class BPETokenizer:
    def __init__(self, vocab_file="vocab.json", vocab_size=3072):
        self.vocab_file = vocab_file
        self.vocab_size = vocab_size
        self.tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
        self.merges = {}
        self.token_to_idx = {t: i for i, t in enumerate(self.tokens)}
        if os.path.exists(vocab_file):
            try:
                self.load()
            except Exception:
                self.tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
                self.merges = {}
                self.token_to_idx = {t: i for i, t in enumerate(self.tokens)}

    def load(self):
        with open(self.vocab_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.tokens = data["tokens"]
        self.merges = {tuple(m.split(" ")): i for i, m in enumerate(data["merges"])}
        self.token_to_idx = {t: i for i, t in enumerate(self.tokens)}

    def save(self):
        tmp = self.vocab_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tokens": self.tokens,
                    "merges": [" ".join(m) for m in self.merges.keys()],
                },
                f,
                ensure_ascii=False,
            )
        os.replace(tmp, self.vocab_file)

    def _encode_piece(self, piece):
        encoded = "".join(BYTE_ENCODER[b] for b in piece.encode("utf-8"))
        chars = list(encoded)
        while len(chars) > 1:
            best = None
            best_rank = 10**9
            for i in range(len(chars) - 1):
                r = self.merges.get((chars[i], chars[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best = (chars[i], chars[i + 1])
            if best is None:
                break
            a, b = best
            new_chars = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and chars[i] == a and chars[i + 1] == b:
                    new_chars.append(a + b)
                    i += 2
                else:
                    new_chars.append(chars[i])
                    i += 1
            chars = new_chars
        return chars

    def token_to_id(self, tok):
        idx = self.token_to_idx.get(tok)
        if idx is not None:
            return idx
        if len(self.tokens) >= self.vocab_size:
            return UNK
        idx = len(self.tokens)
        self.tokens.append(tok)
        self.token_to_idx[tok] = idx
        return idx

    def encode(self, text, add_special=False):
        if not text:
            return [BOS, EOS] if add_special else []
        ids = []
        for piece in PRETOKEN_RE.findall(text):
            for sub in self._encode_piece(piece):
                ids.append(self.token_to_id(sub))
        if add_special:
            return [BOS] + ids + [EOS]
        return ids

    def decode(self, ids):
        out_chars = []
        for i in ids:
            if i < SPECIAL or i >= len(self.tokens):
                continue
            out_chars.append(self.tokens[i])
        data = bytearray()
        for ch in "".join(out_chars):
            b = BYTE_DECODER.get(ch)
            if b is not None:
                data.append(b)
        return data.decode("utf-8", errors="replace")

    def train(self, corpus, num_merges=2000):
        pieces = PRETOKEN_RE.findall(corpus)
        word_freq = Counter(pieces)
        word_chars = {}
        for p in word_freq:
            enc = "".join(BYTE_ENCODER[b] for b in p.encode("utf-8"))
            word_chars[p] = list(enc)

        for _ in range(num_merges):
            pair_freq = Counter()
            for p, freq in word_freq.items():
                s = word_chars[p]
                for i in range(len(s) - 1):
                    pair_freq[(s[i], s[i + 1])] += freq
            if not pair_freq:
                break
            best_pair, best_freq = pair_freq.most_common(1)[0]
            if best_freq < 2:
                break
            if best_pair in self.merges:
                continue
            rank = len(self.merges)
            self.merges[best_pair] = rank
            a, b = best_pair
            merged = a + b
            if len(self.tokens) < self.vocab_size and merged not in self.token_to_idx:
                self.token_to_idx[merged] = len(self.tokens)
                self.tokens.append(merged)
            for p in list(word_chars.keys()):
                s = word_chars[p]
                new_s = []
                i = 0
                while i < len(s):
                    if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                        new_s.append(merged)
                        i += 2
                    else:
                        new_s.append(s[i])
                        i += 1
                word_chars[p] = new_s
            if len(self.tokens) >= self.vocab_size:
                break
        self.save()
        return len(self.merges)
