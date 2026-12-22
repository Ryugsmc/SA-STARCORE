import json
import os
from collections import Counter

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIAL = 4


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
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
    def __init__(self, vocab_file="vocab.json", vocab_size=4096):
        self.vocab_file = vocab_file
        self.vocab_size = vocab_size
        self.tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
        self.merges = {}
        if os.path.exists(vocab_file):
            self.load()

    def load(self):
        with open(self.vocab_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.tokens = data["tokens"]
        self.merges = {tuple(m.split(" ")): i for i, m in enumerate(data["merges"])}

    def save(self):
        with open(self.vocab_file, "w", encoding="utf-8") as f:
            json.dump({
                "tokens": self.tokens,
                "merges": [" ".join(m) for m in self.merges.keys()],
            }, f, ensure_ascii=False)

    def _encode_word(self, word):
        chars = list(word)
        while len(chars) > 1:
            pairs = [(chars[i], chars[i + 1]) for i in range(len(chars) - 1)]
            best = None
            best_rank = 10**9
            for p in pairs:
                r = self.merges.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best = p
            if best is None:
                break
            a, b = best
            new = []
            i = 0
            while i < len(chars):
                if i < len(chars) - 1 and chars[i] == a and chars[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(chars[i])
                    i += 1
            chars = new
        return chars

    def token_to_id(self, tok):
        try:
            return self.tokens.index(tok)
        except ValueError:
            if len(self.tokens) >= self.vocab_size:
                return UNK
            self.tokens.append(tok)
            return len(self.tokens) - 1

    def encode(self, text, add_special=True):
        if not text:
            return [BOS, EOS] if add_special else []
        text = "".join(BYTE_ENCODER[b] for b in text.encode("utf-8"))
        pieces = []
        for word in text.split():
            pieces.extend(self._encode_word(word))
        ids = [self.token_to_id(p) for p in pieces]
        return [BOS] + ids + [EOS] if add_special else ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i < SPECIAL or i >= len(self.tokens):
                continue
            out.append(self.tokens[i])
        text = "".join(out)
        data = bytearray()
        for ch in text:
            b = BYTE_DECODER.get(ch)
            if b is not None:
                data.append(b)
        return data.decode("utf-8", errors="replace")

    def train(self, corpus, num_merges=2000):
        words = Counter(corpus.split())
        word_chars = {}
        for w in words:
            encoded = "".join(BYTE_ENCODER[b] for b in w.encode("utf-8"))
            word_chars[encoded] = list(encoded)

        for m in range(num_merges):
            pair_freq = Counter()
            for w, freq in words.items():
                s = word_chars[w]
                for i in range(len(s) - 1):
                    pair_freq[(s[i], s[i + 1])] += freq
            if not pair_freq:
                break
            best_pair, best_freq = pair_freq.most_common(1)[0]
            if best_freq < 2:
                break
            self.merges[best_pair] = len(self.merges)
            a, b = best_pair
            merged = a + b
            if len(self.tokens) < self.vocab_size and merged not in self.tokens:
                self.tokens.append(merged)
            for w in list(word_chars.keys()):
                s = word_chars[w]
                new = []
                i = 0
                while i < len(s):
                    if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                        new.append(merged)
                        i += 2
                    else:
                        new.append(s[i])
                        i += 1
                word_chars[w] = new
            if len(self.tokens) >= self.vocab_size:
                break
        self.save()
        return len(self.merges)
