"""Learning psi: offline (oracle, attacker, mix) and online (simulated registrations)."""
import math
import time

import torch

from .model import LN2, SoftPrompt, encode, nll_nats, nll_bits_all


def train_prompt(model, tok, ids, mask, args, device, label):
    prompt = SoftPrompt(model, tok, args.mode, args.prompt_len).to(device)
    opt = torch.optim.AdamW(prompt.parameters(), lr=args.lr, weight_decay=0.0)
    n = ids.shape[0]
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        run, k, t0 = 0.0, 0, time.time()
        for i in range(0, n, args.batch):
            sel = perm[i:i + args.batch]
            loss = nll_nats(model, ids[sel].to(device), mask[sel].to(device), prompt).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
            k += 1
        print(f"    {label:<22} epoch {ep + 1}/{args.epochs}: {run / k / LN2:.2f} bits/pwd "
              f"({time.time() - t0:.0f}s)")
    return prompt.eval()


def online_run(model, tok, ids, mask, test_ids, test_mask, args, device):
    """Simulated registrations. Returns checkpoints (users, CE raw psi, CE EMA psi)."""
    prompt = SoftPrompt(model, tok, args.mode, args.prompt_len).to(device)
    ema = SoftPrompt(model, tok, args.mode, args.prompt_len).to(device)
    ema.psi.data.copy_(prompt.psi.data)
    opt = torch.optim.AdamW(prompt.parameters(), lr=args.online_lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: 1.0 / math.sqrt(1.0 + step / args.lr_t0))
    B = args.online_batch
    n_batches = min(ids.shape[0], args.online_users) // B          # no incomplete batch

    def ce(p):
        return float(nll_bits_all(model, test_ids, test_mask, p, args.eval_batch, device).mean())

    start = ce(prompt)
    curve = [(0, start, start)]
    next_eval = args.eval_every
    for b in range(n_batches):
        sl = slice(b * B, (b + 1) * B)
        loss = nll_nats(model, ids[sl].to(device), mask[sl].to(device), prompt).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            ema.psi.mul_(args.ema).add_(prompt.psi.detach(), alpha=1 - args.ema)
        seen = (b + 1) * B
        if seen >= next_eval or b == n_batches - 1:
            r, e = ce(prompt), ce(ema)
            curve.append((seen, r, e))
            print(f"    online: {seen:6d} users -> raw {r:.2f} | EMA {e:.2f} bits/pwd")
            while next_eval <= seen:
                next_eval += args.eval_every
    return curve


def online_checkpoints(model, tok, passwords, checkpoints, args, device):
    ids, mask = encode(tok, passwords, args.max_chars)
    prompt = SoftPrompt(model, tok, "bos", 1).to(device)
    ema = SoftPrompt(model, tok, "bos", 1).to(device)
    ema.psi.data.copy_(prompt.psi.data)
    opt = torch.optim.AdamW(prompt.parameters(), lr=args.online_lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / math.sqrt(1.0 + s / args.lr_t0))
    B, saved = args.online_batch, {}
    n_batches = ids.shape[0] // B
    targets = sorted(set(min(c, n_batches * B) for c in checkpoints))
    for b in range(n_batches):
        sl = slice(b * B, (b + 1) * B)
        loss = nll_nats(model, ids[sl].to(device), mask[sl].to(device), prompt).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            ema.psi.mul_(args.ema).add_(prompt.psi.detach(), alpha=1 - args.ema)
        seen = (b + 1) * B
        for t in targets:
            if seen >= t and t not in saved:
                snap = SoftPrompt(model, tok, "bos", 1).to(device)
                snap.psi.data.copy_(ema.psi.data)
                saved[t] = snap.eval()
    return saved
