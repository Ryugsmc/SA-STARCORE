import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, D, H, dropout):
        super().__init__()
        self.H = H
        self.dk = D // H
        self.qkv = nn.Linear(D, D * 3)
        self.proj = nn.Linear(D, D)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, kv_cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.H, self.dk).transpose(1, 2)
        k = k.view(B, T, self.H, self.dk).transpose(1, 2)
        v = v.view(B, T, self.H, self.dk).transpose(1, 2)
        past_len = 0
        if kv_cache is not None:
            past_k, past_v = kv_cache
            past_len = past_k.size(2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)
        total_len = past_len + T
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        if T > 1:
            mask = torch.triu(torch.ones(T, total_len, device=x.device), diagonal=past_len + 1)
            att = att.masked_fill(mask == 1, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.drop(self.proj(y)), new_cache


class Block(nn.Module):
    def __init__(self, D, H, F_, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.attn = CausalSelfAttention(D, H, dropout)
        self.ln2 = nn.LayerNorm(D)
        self.ffn = nn.Sequential(
            nn.Linear(D, F_),
            nn.GELU(),
            nn.Linear(F_, D),
            nn.Dropout(dropout),
        )

    def forward(self, x, kv_cache=None):
        a, new_cache = self.attn(self.ln1(x), kv_cache)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x, new_cache


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        V = cfg["vocab_size"]
        N = cfg["context_len"]
        D = cfg["embed_dim"]
        H = cfg["num_heads"]
        L = cfg["num_layers"]
        F_ = cfg["ffn_dim"]
        drop = cfg.get("dropout", 0.1)
        self.label_smoothing = cfg.get("label_smoothing", 0.0)

        self.N = N
        self.tok_emb = nn.Embedding(V, D)
        self.pos_emb = nn.Embedding(N, D)
        self.blocks = nn.ModuleList([Block(D, H, F_, drop) for _ in range(L)])
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, V, bias=False)
        self.head.weight = self.tok_emb.weight

        self.apply(self._init)
        self.step = 0

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, kv_caches=None):
        B, T = idx.shape
        if kv_caches is None:
            T_use = min(T, self.N)
            idx = idx[:, -T_use:]
            pos = torch.arange(T_use, device=idx.device).unsqueeze(0).expand(B, T_use)
        else:
            past_len = kv_caches[0][0].size(2)
            pos = torch.arange(past_len, past_len + T, device=idx.device).unsqueeze(0).expand(B, T)
            pos = pos.clamp(max=self.N - 1)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c = kv_caches[i] if kv_caches is not None else None
            x, nc = blk(x, c)
            new_caches.append(nc)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets[:, -logits.size(1):].reshape(-1),
                ignore_index=0,
                label_smoothing=self.label_smoothing,
            )
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=160, temperature=0.85, top_k=40, rep_penalty=1.3):
        self.eval()
        logits, _, kv = self.forward(idx)
        out = idx
        for _ in range(max_new_tokens):
            step_logits = logits[:, -1, :] / temperature
            for b in range(out.shape[0]):
                seen = set(out[b].tolist()[-128:])
                for s in seen:
                    if step_logits[b, s] > 0:
                        step_logits[b, s] /= rep_penalty
                    else:
                        step_logits[b, s] *= rep_penalty
            if top_k > 0:
                v, _ = torch.topk(step_logits, top_k)
                step_logits[step_logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(step_logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_tok], dim=1)
            if next_tok.item() == 3:
                break
            if out.size(1) >= self.N:
                logits, _, kv = self.forward(out[:, -self.N:])
            else:
                logits, _, kv = self.forward(next_tok, kv_caches=kv)
        self.train()
        return out

    def param_count(self):
        return sum(p.numel() for p in self.parameters())
