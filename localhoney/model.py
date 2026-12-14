"""PassGPT, the soft prompt psi, probabilities and sampling."""
import math

import torch
import torch.nn.functional as F

from .data import valid

LN2 = math.log(2)


def load_model(name, device):
    from transformers import AutoTokenizer, GPT2LMHeadModel
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained(name).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def encode(tok, passwords, max_chars):
    enc = tok(passwords, max_length=max_chars + 2, padding="max_length",
              truncation=True, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def check_char_level(tok, max_chars):
    sample = ["password", "abc123", "Qx!9"]
    _, mask = encode(tok, sample, max_chars)
    if not all(int(mask[i].sum()) == len(s) + 2 for i, s in enumerate(sample)):
        print("WARNING: tokenizer does not look character-level (<s> + 1 token per char + </s>).")


class SoftPrompt(torch.nn.Module):
    """psi. 'bos': replaces the <s> embedding (psi_0 == universal model exactly).
    'prefix': m vectors prepended before <s>."""

    def __init__(self, model, tok, mode, m):
        super().__init__()
        wte = model.get_input_embeddings().weight
        self.mode, self.m = mode, m
        if mode == "bos":
            init = wte[tok.bos_token_id].detach().clone().unsqueeze(0)
        else:
            idx = torch.randint(0, wte.shape[0], (m,))
            init = wte[idx].detach().clone()
        self.psi = torch.nn.Parameter(init)

    def offset(self):
        return self.m if self.mode == "prefix" else 0


def forward_logits(model, ids, mask, prompt=None):
    emb = model.get_input_embeddings()(ids)
    if prompt is not None:
        if prompt.mode == "bos":
            emb = torch.cat([prompt.psi.expand(emb.shape[0], 1, -1), emb[:, 1:]], dim=1)
        else:
            pre = prompt.psi.unsqueeze(0).expand(emb.shape[0], -1, -1)
            emb = torch.cat([pre, emb], dim=1)
            mask = torch.cat([torch.ones(mask.shape[0], prompt.m, dtype=mask.dtype,
                                         device=mask.device), mask], dim=1)
    return model(inputs_embeds=emb, attention_mask=mask).logits


def nll_nats(model, ids, mask, prompt=None):
    """-log Q(x) in nats per password (all chars + </s>)."""
    logits = forward_logits(model, ids, mask, prompt)
    off = prompt.offset() if prompt is not None else 0
    logits = logits[:, off:, :]
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    tok_lp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return -(tok_lp * mask[:, 1:].float()).sum(dim=1)


@torch.no_grad()
def nll_bits_all(model, ids, mask, prompt, batch, device):
    """-log2 Q(x) for every password, as a numpy array."""
    out = []
    for i in range(0, ids.shape[0], batch):
        out.append(nll_nats(model, ids[i:i + batch].to(device), mask[i:i + batch].to(device),
                            prompt).cpu())
    return (torch.cat(out) / LN2).numpy()


def _cache_kw(model):
    """Name of the KV-cache argument: 'cache' in recent transformers, 'past_key_values' before."""
    import inspect
    name = getattr(model, "_lh_cache_kw", None)
    if name is None:
        params = inspect.signature(model.forward).parameters
        name = "cache" if "cache" in params else "past_key_values"
        model._lh_cache_kw = name
    return name


def _get_cache(out):
    return getattr(out, "cache", None) if getattr(out, "cache", None) is not None else out.past_key_values


def _first_step(model, ids, prompt):
    """Embeddings of the start of the sequence (<s>, or psi in its place / before it)."""
    emb = model.get_input_embeddings()(ids)
    if prompt is not None:
        if prompt.mode == "bos":
            emb = prompt.psi.expand(emb.shape[0], 1, -1)
        else:
            emb = torch.cat([prompt.psi.unsqueeze(0).expand(emb.shape[0], -1, -1), emb], dim=1)
    return emb


@torch.no_grad()
def incremental_logits(model, ids, prompt=None):
    """Next-token logits at every position, computed one token at a time with the
    KV cache (as in sampling). Used by the tests to check that the cached path gives
    the same distribution as a full forward pass."""
    out = model(inputs_embeds=_first_step(model, ids[:, :1], prompt), use_cache=True)
    logits, past = [out.logits[:, -1]], _get_cache(out)
    kw = _cache_kw(model)
    for t in range(1, ids.shape[1]):
        out = model(input_ids=ids[:, t:t + 1], use_cache=True, **{kw: past})
        logits.append(out.logits[:, -1])
        past = _get_cache(out)
    return torch.stack(logits, dim=1)


@torch.no_grad()
def sample_passwords(model, tok, prompt, n, max_chars, batch, device, use_cache=True, stats=None):
    """Ancestral sampling from Q_psi (temperature 1). Samples that contain special
    tokens, are too long or do not decode to a valid password are rejected, i.e. we
    sample from Q restricted to valid passwords (a constant factor for ranking).

    use_cache=True reuses the attention keys/values of previous steps (KV cache):
    same distribution as recomputing the whole prefix (use_cache=False), much faster.
    If `stats` is a dict, it receives the number of drawn and accepted sequences."""
    out, drawn = [], 0
    bos, eos = tok.bos_token_id, tok.eos_token_id
    special = set(tok.all_special_ids)
    id2char = getattr(tok, "_lh_id2char", None)
    if id2char is None:                       # decode token by token: no separators added
        id2char = {i: tok.decode([i], clean_up_tokenization_spaces=False) for i in range(len(tok))}
        tok._lh_id2char = id2char
    while len(out) < n:
        if drawn >= 20000 and len(out) < 0.05 * drawn:
            raise RuntimeError(f"only {len(out)}/{drawn} sampled sequences are valid passwords: "
                               "check the model / tokenizer")
        b = min(batch, 2 * (n - len(out)) + 64)
        drawn += b
        ids = torch.full((b, 1), bos, dtype=torch.long, device=device)
        done = torch.zeros(b, dtype=torch.bool, device=device)
        past = None
        for step in range(max_chars + 1):
            if use_cache:
                if step == 0:
                    o = model(inputs_embeds=_first_step(model, ids, prompt), use_cache=True)
                else:
                    o = model(input_ids=ids[:, -1:], use_cache=True, **{_cache_kw(model): past})
                logits, past = o.logits[:, -1], _get_cache(o)
            else:
                logits = forward_logits(model, ids, torch.ones_like(ids), prompt)[:, -1]
            probs = F.softmax(logits.float(), dim=-1)
            nxt = torch.multinomial(probs, 1).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, tok.pad_token_id), nxt)
            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
            done |= nxt == eos
            if bool(done.all()):
                break
        for row, fin in zip(ids.tolist(), done.tolist()):
            if not fin:
                continue
            body = row[1:row.index(eos)]
            if not body or any(t in special for t in body):
                continue
            pw = "".join(id2char[t] for t in body)
            if valid(pw, max_chars) and len(pw) == len(body):   # one char per token
                out.append(pw)
    if stats is not None:
        stats["drawn"] = stats.get("drawn", 0) + drawn
        stats["accepted"] = stats.get("accepted", 0) + len(out)
    return out[:n]
