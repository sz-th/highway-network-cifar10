from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT2Config:
    vocab_size: int = 65
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 512
    d_ff: int = 2048
    d_k: int = 64
    d_v: int = 64
    dropout: float = 0.1
    bias: bool = True
    attention_type: str = "custom"
    pos_encoding: str = "learned"
    activation: str = "gelu"
    norm_order: str = "pre"
    scale_embeddings: bool = False


PAPER_TABLE3_VARIATIONS = {
    "base": {
        "group": "base",
        "label": "base (N=6, d_model=512, d_ff=2048, h=8, d_k=64, d_v=64, P_drop=0.1, eps_ls=0.1)",
        "n_layer": 6,
        "n_embd": 512,
        "d_ff": 2048,
        "n_head": 8,
        "d_k": 64,
        "d_v": 64,
        "dropout": 0.1,
        "label_smoothing": 0.1,
        "pos_encoding": "sinusoidal",
    },
    "A_h1": {
        "group": "(A)",
        "label": "(A) h=1, d_k=512, d_v=512",
        "n_head": 1,
        "d_k": 512,
        "d_v": 512,
    },
    "A_h4": {
        "group": "(A)",
        "label": "(A) h=4, d_k=128, d_v=128",
        "n_head": 4,
        "d_k": 128,
        "d_v": 128,
    },
    "A_h16": {
        "group": "(A)",
        "label": "(A) h=16, d_k=32, d_v=32",
        "n_head": 16,
        "d_k": 32,
        "d_v": 32,
    },
    "A_h32": {
        "group": "(A)",
        "label": "(A) h=32, d_k=16, d_v=16",
        "n_head": 32,
        "d_k": 16,
        "d_v": 16,
    },
    "B_dk16": {
        "group": "(B)",
        "label": "(B) d_k=16, d_v=64",
        "d_k": 16,
        "d_v": 64,
    },
    "B_dk32": {
        "group": "(B)",
        "label": "(B) d_k=32, d_v=64",
        "d_k": 32,
        "d_v": 64,
    },
    "C_N2": {
        "group": "(C)",
        "label": "(C) N=2",
        "n_layer": 2,
    },
    "C_N4": {
        "group": "(C)",
        "label": "(C) N=4",
        "n_layer": 4,
    },
    "C_N8": {
        "group": "(C)",
        "label": "(C) N=8",
        "n_layer": 8,
    },
    "C_d256": {
        "group": "(C)",
        "label": "(C) d_model=256, d_k=32, d_v=32",
        "n_embd": 256,
        "d_k": 32,
        "d_v": 32,
    },
    "C_d1024": {
        "group": "(C)",
        "label": "(C) d_model=1024, d_k=128, d_v=128",
        "n_embd": 1024,
        "d_k": 128,
        "d_v": 128,
    },
    "C_dff1024": {
        "group": "(C)",
        "label": "(C) d_ff=1024",
        "d_ff": 1024,
    },
    "C_dff4096": {
        "group": "(C)",
        "label": "(C) d_ff=4096",
        "d_ff": 4096,
    },
    "D_drop0": {
        "group": "(D)",
        "label": "(D) P_drop=0.0",
        "dropout": 0.0,
    },
    "D_drop02": {
        "group": "(D)",
        "label": "(D) P_drop=0.2",
        "dropout": 0.2,
    },
    "D_ls0": {
        "group": "(D)",
        "label": "(D) eps_ls=0.0",
        "label_smoothing": 0.0,
    },
    "D_ls02": {
        "group": "(D)",
        "label": "(D) eps_ls=0.2",
        "label_smoothing": 0.2,
    },
    "E_learned_pe": {
        "group": "(E)",
        "label": "(E) positional embedding instead of sinusoids",
        "pos_encoding": "learned",
    },
    "big": {
        "group": "big",
        "label": "big (N=6, d_model=1024, d_ff=4096, h=16, d_k=64, d_v=64, P_drop=0.3)",
        "n_layer": 6,
        "n_embd": 1024,
        "d_ff": 4096,
        "n_head": 16,
        "d_k": 64,
        "d_v": 64,
        "dropout": 0.3,
        "label_smoothing": 0.1,
        "pos_encoding": "sinusoidal",
    },
}


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        pe = torch.zeros(block_size, n_embd)
        position = torch.arange(0, block_size, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, n_embd, 2, dtype=torch.float32)
            * (-math.log(10000.0) / n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: n_embd // 2])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, T: int):
        return self.pe[:, :T, :]


class CustomCausalSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.d_k = config.d_k if config.d_k is not None else config.n_embd // config.n_head
        self.d_v = config.d_v if config.d_v is not None else config.n_embd // config.n_head
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.q_proj = nn.Linear(config.n_embd, self.n_head * self.d_k, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, self.n_head * self.d_k, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, self.n_head * self.d_v, bias=config.bias)
        self.c_proj = nn.Linear(self.n_head * self.d_v, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x, return_weights: bool = False):
        B, T, _ = x.size()
        q = self.q_proj(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.d_v).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * self.scale
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att_probs = F.softmax(att, dim=-1)
        att_drop = self.attn_dropout(att_probs)

        y = att_drop @ v
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.d_v)
        y = self.resid_dropout(self.c_proj(y))
        if return_weights:
            return y, att_probs
        return y


class BuiltinCausalSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head for BuiltinCausalSelfAttention")
        head_dim = config.n_embd // config.n_head
        if (config.d_k is not None and config.d_k != head_dim) or (
            config.d_v is not None and config.d_v != head_dim
        ):
            raise ValueError(
                "PyTorch nn.MultiheadAttention requires d_k == d_v == n_embd // n_head; "
                "use attention_type='custom' for arbitrary d_k / d_v variations."
            )
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.dropout = config.dropout

        self.mha = nn.MultiheadAttention(
            embed_dim=config.n_embd,
            num_heads=config.n_head,
            dropout=config.dropout,
            bias=config.bias,
            batch_first=True,
        )
        self.resid_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.triu(
            torch.full((config.block_size, config.block_size), float("-inf")),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x, return_weights: bool = False):
        _, T, _ = x.size()
        attn_mask = self.causal_mask[:T, :T]
        if return_weights:
            y, attn_weights = self.mha(
                x,
                x,
                x,
                attn_mask=attn_mask,
                need_weights=True,
                average_attn_weights=False,
                is_causal=True,
            )
            return self.resid_dropout(y), attn_weights
        y, _ = self.mha(
            x,
            x,
            x,
            attn_mask=attn_mask,
            need_weights=False,
            is_causal=True,
        )
        return self.resid_dropout(y)


class FeedForward(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        d_ff = config.d_ff if config.d_ff is not None else 4 * config.n_embd
        self.c_fc = nn.Linear(config.n_embd, d_ff, bias=config.bias)
        if config.activation == "relu":
            self.act = nn.ReLU()
        elif config.activation == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {config.activation}")
        self.c_proj = nn.Linear(d_ff, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.norm_order = config.norm_order
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        if config.attention_type == "custom":
            self.attn = CustomCausalSelfAttention(config)
        elif config.attention_type == "builtin":
            self.attn = BuiltinCausalSelfAttention(config)
        else:
            raise ValueError(f"Unknown attention_type: {config.attention_type}")
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x, return_weights: bool = False):
        if self.norm_order == "post":
            if return_weights:
                attn_out, weights = self.attn(x, return_weights=True)
                x = self.ln_1(x + attn_out)
                x = self.ln_2(x + self.mlp(x))
                return x, weights
            x = self.ln_1(x + self.attn(x))
            x = self.ln_2(x + self.mlp(x))
            return x
        else:
            if return_weights:
                attn_out, weights = self.attn(self.ln_1(x), return_weights=True)
                x = x + attn_out
                x = x + self.mlp(self.ln_2(x))
                return x, weights
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x


class GPT2(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.emb_scale = math.sqrt(config.n_embd) if config.scale_embeddings else 1.0

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        if config.pos_encoding == "sinusoidal":
            self.wpe = SinusoidalPositionalEncoding(config.block_size, config.n_embd)
        elif config.pos_encoding == "learned":
            self.wpe = nn.Embedding(config.block_size, config.n_embd)
        else:
            raise ValueError(f"Unknown pos_encoding: {config.pos_encoding}")

        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight") or pn.endswith("mha.out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:
                nn.init.normal_(module.in_proj_weight, mean=0.0, std=0.02)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)
            if module.out_proj.bias is not None:
                nn.init.zeros_(module.out_proj.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _embed(self, idx):
        _, T = idx.size()
        if T > self.config.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.config.block_size}"
            )
        tok_emb = self.wte(idx) * self.emb_scale
        if self.config.pos_encoding == "sinusoidal":
            pos_emb = self.wpe(T).to(tok_emb.dtype)
        else:
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            pos_emb = self.wpe(pos)
        return self.drop(tok_emb + pos_emb)

    def forward(self, idx, targets=None, label_smoothing: float = 0.0):
        x = self._embed(idx)
        for block in self.blocks:
            x = block(x)
        if self.config.norm_order == "pre":
            x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                label_smoothing=label_smoothing,
            )

        return logits, loss

    @torch.no_grad()
    def get_attention_maps(self, idx):
        was_training = self.training
        self.eval()
        x = self._embed(idx)
        attn_maps = []
        for block in self.blocks:
            x, weights = block(x, return_weights=True)
            attn_maps.append(weights.detach().cpu())
        if was_training:
            self.train()
        return attn_maps

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if temperature <= 0.0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)

        if was_training:
            self.train()
        return idx


def build_paper_config(
    variation_name: str = "base",
    vocab_size: int = 65,
    block_size: int = 128,
    attention_type: str = "custom",
    activation: str = "gelu",
    norm_order: str = "pre",
    scale_embeddings: bool = False,
):
    if variation_name not in PAPER_TABLE3_VARIATIONS:
        raise ValueError(
            f"Unknown variation '{variation_name}'. Available: {list(PAPER_TABLE3_VARIATIONS.keys())}"
        )
    spec = dict(PAPER_TABLE3_VARIATIONS["base"])
    spec.update(PAPER_TABLE3_VARIATIONS[variation_name])

    cfg = GPT2Config(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=spec["n_layer"],
        n_head=spec["n_head"],
        n_embd=spec["n_embd"],
        d_ff=spec["d_ff"],
        d_k=spec["d_k"],
        d_v=spec["d_v"],
        dropout=spec["dropout"],
        bias=True,
        attention_type=attention_type,
        pos_encoding=spec["pos_encoding"],
        activation=activation,
        norm_order=norm_order,
        scale_embeddings=scale_embeddings,
    )
    return cfg, spec["label_smoothing"], spec


def count_parameters(model, include_positional: bool = True):
    total = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not include_positional and name.startswith("wpe."):
            continue
        total += p.numel()
    return total
