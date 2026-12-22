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

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.H, self.dk).transpose(1, 2)
        k = k.view(B, T, self.H, self.dk).transpose(1, 2)
        v = v.view(B, T, self.H, self.dk).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.drop(self.proj(y))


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

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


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

        self.N = N
        self.tok_emb = nn.Embedding(V, D)
        self.pos_emb = nn.Embedding(N, D)
        self.blocks = nn.ModuleList([Block(D, H, F_, drop) for _ in range(L)])
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, V, bias=False)

        self.apply(self._init)
        self.step = 0

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        T = min(T, self.N)
        idx = idx[:, -T:]
        pos = torch.arange(T, device=idx.device).unsqueeze(0).expand(B, T)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets[:, -T:].reshape(-1),
                ignore_index=0,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=160, temperature=0.9, top_k=40, rep_penalty=1.3):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.N:]
            logits, _ = self.forward(idx_cond)
            logits = logits[:, -1, :] / temperature
            for b in range(idx.shape[0]):
                seen = set(idx[b].tolist())
                for s in seen:
                    if logits[b, s] > 0:
                        logits[b, s] /= rep_penalty
                    else:
                        logits[b, s] *= rep_penalty
            if top_k > 0:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
            if next_tok.item() == 3:
                break
        self.train()
        return idx

    def param_count(self):
        return sum(p.numel() for p in self.parameters())
