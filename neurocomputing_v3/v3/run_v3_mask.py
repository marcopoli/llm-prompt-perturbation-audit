"""Instruction-position experiments (E7) with the v3 scoring (instruction-tuned models, discovery set).

Conditions (body = task body, instr = original instruction, fill = neutral filler with as many tokens as instr):
  pos_last_k / pos_first_k, k in {0, 4, 16, 48}: k separator lines between body and instruction, both orders.
  att_last, att_first, att_sandwich: body-instr, instr-body, instr-body-instr (explicit masks, no blocking).
  att_first_mbody: instr-body, body tokens may not attend to instruction tokens.
  att_first_mtail: instr-body, the tokens after the body (template tail, answer position, openers) may not attend
                   to instruction tokens.
  MNLI only, matched control masks: ctl_{mid,pre}_{none,mbody,mfill} with layouts instr-fill-body (mid) and
                   fill-instr-body (pre); mbody blocks body->instruction, mfill blocks body->filler (same size).
  MNLI only, layer-range masks: rng_q{0..3}_{mbody,mfill}: the mid-layout masks applied only in one quarter of
                   the layers (the other layers see the unblocked mask).
Blocking is applied through a per-layer attention mask (forward pre-hooks on the decoder layers), on top of the
tree mask of run_v3 (padding, causal order, answer openers).
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v3 import V3Scorer, MODELS, ITEMS, OUT, DATE, summarize, r5

KS = [0, 4, 16, 48]
LINE = "----------"
FILL = "This sentence is neutral filler text and has no bearing on the task. "


def filler_for(tok, instr):
    n = len(tok.encode(instr.strip(), add_special_tokens=False)); s = ""
    while len(tok.encode(s.strip(), add_special_tokens=False)) < n:
        s += FILL
    words = s.split()
    while len(tok.encode(" ".join(words), add_special_tokens=False)) > n and len(words) > 1:
        words = words[:-1]
    return " ".join(words)


class MaskScorer(V3Scorer):
    def render_off(self, user):
        ps = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                          add_generation_prompt=True, date_string=DATE)
        enc = self.tok(ps, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        if ids != self.render(user):
            raise RuntimeError("offset tokenization differs from the template tokenization")
        return ps, ids, enc["offset_mapping"]

    @staticmethod
    def span(offs, a, b):
        return [i for i, (s, e) in enumerate(offs) if e > a and s < b and e > s]

    @torch.inference_mode()
    def forward_blocked(self, rows, blocks, quarters):
        """rows: token lists; blocks[b]: list of (q_idx, k_idx, tail) with row-local indices (tail=True also blocks
        the openers); quarters[b]: set of layer quarters where the blocks apply (empty = no blocking)."""
        B, T, K = len(rows), max(map(len, rows)), len(self.openers)
        S, dev = T + K, "cuda"
        ids = torch.full((B, S), self.pad, dtype=torch.long, device=dev)
        pos = torch.zeros((B, S), dtype=torch.long, device=dev)
        allow = torch.zeros((B, S, S), dtype=torch.bool, device=dev)
        tri = torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev))
        ar = torch.arange(S, device=dev)
        for b, r in enumerate(rows):
            n = len(r); o = T - n
            ids[b, o:T] = torch.tensor(r, device=dev); pos[b, o:T] = torch.arange(n, device=dev)
            allow[b, o:T, o:T] = tri[:n, :n]
            if o:
                allow[b, ar[:o], ar[:o]] = True
            if K:
                ids[b, T:] = torch.tensor(self.openers, device=dev); pos[b, T:] = n
                allow[b, T:, o:T] = True; allow[b, ar[T:], ar[T:]] = True
        blk = allow.clone()
        for b, r in enumerate(rows):
            o = T - len(r)
            for q_idx, k_idx, tail in blocks[b]:
                q = torch.tensor([o + i for i in q_idx] + (list(range(T, S)) if tail else []), device=dev)
                k = torch.tensor([o + i for i in k_idx], device=dev)
                blk[b, q[:, None], k[None, :]] = False
        mn = torch.finfo(self.cdtype).min

        def fmask(a):
            m = torch.zeros((B, 1, S, S), dtype=self.cdtype, device=dev)
            return m.masked_fill_(~a[:, None], mn)
        nl = self.model.config.num_hidden_layers
        qof = {l: qi for qi, ls in enumerate(np.array_split(np.arange(nl), 4)) for l in ls.tolist()}
        masks = []
        for qi in range(4):
            sel = torch.tensor([qi in quarters[b] for b in range(B)], device=dev)
            masks.append(fmask(torch.where(sel[:, None, None], blk, allow)))
        hooks = []
        for l, layer in enumerate(self.model.model.layers):
            def hook(mod, args, kwargs, l=l):
                if "attention_mask" not in kwargs:
                    raise RuntimeError("decoder layer received no attention_mask kwarg")
                kwargs["attention_mask"] = masks[qof[l]]
                return args, kwargs
            hooks.append(layer.register_forward_pre_hook(hook, with_kwargs=True))
        try:
            out = self.model(input_ids=ids, attention_mask=fmask(allow), position_ids=pos, use_cache=False,
                             output_hidden_states=True, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
        lg = self.head32(out.hidden_states[-1][:, T - 1:, :], self.last_normed)
        if not torch.isfinite(lg).all():
            raise RuntimeError("non-finite logits")
        return torch.log_softmax(lg, -1)


def build(sc, task, it, fill):
    body = it["body"]; instr = it["prompts"]["baseline"][len(body) + 1:]
    assert it["prompts"]["baseline"] == f"{body}\n{instr}"
    out = []                                   # (cond, prompt, block_fn, quarters)
    for order in ("last", "first"):
        for k in KS:
            parts = [body, instr] if order == "last" else [instr, body]
            if k:
                parts = [parts[0], "\n".join([LINE] * k), parts[1]]
            out.append((f"pos_{order}_{k}", "\n".join(parts), None, set()))
    first = f"{instr}\n{body}"

    def sp_first(ps, offs):
        i0 = ps.index(instr.strip()); i1 = i0 + len(instr.strip())
        b0 = ps.index(body.strip(), i1); b1 = b0 + len(body.strip())
        I, Bt = MaskScorer.span(offs, i0, i1), MaskScorer.span(offs, b0, b1)
        Tl = list(range(max(Bt) + 1, len(offs)))
        assert I and Bt and Tl and max(I) < min(Bt)
        return I, Bt, Tl
    ALL = {0, 1, 2, 3}
    out += [("att_last", f"{body}\n{instr}", None, set()), ("att_first", first, None, set()),
            ("att_sandwich", f"{instr}\n{body}\n{instr}", None, set()),
            ("att_first_mbody", first, lambda ps, o: [(sp_first(ps, o)[1], sp_first(ps, o)[0], False)], ALL),
            ("att_first_mtail", first, lambda ps, o: [(sp_first(ps, o)[2], sp_first(ps, o)[0], True)], ALL)]
    if task == "mnli":
        for layout in ("mid", "pre"):
            p = f"{instr}\n{fill}\n{body}" if layout == "mid" else f"{fill}\n{instr}\n{body}"

            def sp(ps, offs, layout=layout):
                if layout == "mid":
                    i0 = ps.index(instr.strip()); i1 = i0 + len(instr.strip())
                    f0 = ps.index(fill, i1); f1 = f0 + len(fill); b0 = ps.index(body.strip(), f1)
                else:
                    f0 = ps.index(fill); f1 = f0 + len(fill)
                    i0 = ps.index(instr.strip(), f1); i1 = i0 + len(instr.strip()); b0 = ps.index(body.strip(), i1)
                b1 = b0 + len(body.strip())
                I, Fl, Bt = MaskScorer.span(offs, i0, i1), MaskScorer.span(offs, f0, f1), MaskScorer.span(offs, b0, b1)
                assert I and Fl and Bt and max(I) < min(Bt) and max(Fl) < min(Bt)
                return I, Fl, Bt
            mb = lambda ps, o, sp=sp: [(sp(ps, o)[2], sp(ps, o)[0], False)]
            mf = lambda ps, o, sp=sp: [(sp(ps, o)[2], sp(ps, o)[1], False)]
            out += [(f"ctl_{layout}_none", p, None, set()), (f"ctl_{layout}_mbody", p, mb, ALL),
                    (f"ctl_{layout}_mfill", p, mf, ALL)]
            if layout == "mid":
                for q in range(4):
                    out += [(f"rng_q{q}_mbody", p, mb, {q}), (f"rng_q{q}_mfill", p, mf, {q})]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True); ap.add_argument("--fmt", default="bf16")
    ap.add_argument("--tasks", default="mnli,bbh_date,arc"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=24000)
    a = ap.parse_args()
    hf, mtype = MODELS[a.key]
    assert mtype == "instruct"
    od = os.path.join(OUT, a.key, a.fmt); os.makedirs(od, exist_ok=True)
    t0 = time.time(); sc = MaskScorer(hf, mtype, a.fmt)
    data = json.load(open(ITEMS))["tasks"]
    for task in a.tasks.split(","):
        fn = os.path.join(od, f"{task}_disc_mask.jsonl")
        if os.path.exists(fn + ".done"):
            continue
        items = [it for it in data[task] if it["set"] == "disc"]
        items = items[: a.limit] if a.limit else items
        instr0 = items[0]["prompts"]["baseline"][len(items[0]["body"]) + 1:]
        fill = filler_for(sc.tok, instr0)
        # self-check: blocking must change scores more than mask-path rounding, and the hook path must
        # reproduce the direct path when nothing is blocked
        conds0 = build(sc, task, items[0], fill)
        c_first = next(c for c in conds0 if c[0] == "att_first"); c_mb = next(c for c in conds0 if c[0] == "att_first_mbody")
        ps, ids, offs = sc.render_off(c_first[1])
        l_hook = sc.forward_blocked([ids], [[]], [set()])
        l_dir, _ = sc.forward([ids], hidden=False)
        l_blk = sc.forward_blocked([ids], [c_mb[2](ps, offs)], [c_mb[3]])
        d_path = (l_hook[0, 0] - l_dir[0, 0]).abs().max().item(); d_blk = (l_blk[0, 0] - l_hook[0, 0]).abs().max().item()
        print(f"[{task}] self-check: hook vs direct {d_path:.5f}, body mask effect {d_blk:.4f}; filler tokens "
              f"{len(sc.tok.encode(fill, add_special_tokens=False))} vs instruction "
              f"{len(sc.tok.encode(instr0.strip(), add_special_tokens=False))}", flush=True)
        if d_path > 1e-3 or d_blk <= 10 * max(d_path, 1e-4):
            raise RuntimeError("mask hooks not behaving as expected")
        t1 = time.time()
        with open(fn, "w") as f:
            pend = []

            def flush():
                if not pend:
                    return
                lps = sc.forward_blocked([p["ids"] for p in pend], [p["blocks"] for p in pend], [p["q"] for p in pend])
                G = sc.gather(lps)
                for b, p in enumerate(pend):
                    res = sc.label_scores(G, b, p["it"]["labels"])
                    la = {L: v[2] for L, v in res.items()}; lb = {L: v[0] for L, v in res.items()}
                    pa, ma = summarize(la); pb, _ = summarize(lb)
                    f.write(json.dumps({"idx": p["it"]["idx"], "cond": p["cond"], "gold": p["it"]["gold"], "pred": pa,
                                        "correct": pa == p["it"]["gold"], "margin": r5(ma), "pred_bare": pb,
                                        "lp_any": {L: r5(v) for L, v in la.items()}, "ntok": len(p["ids"]),
                                        "n_blocked_q": sum(len(x[0]) for x in p["blocks"])}) + "\n")
                pend.clear()
            for j, it in enumerate(items):
                rows = []
                for cond, prompt, bfn, q in build(sc, task, it, fill):
                    ps, ids, offs = sc.render_off(prompt)
                    rows.append({"it": it, "cond": cond, "ids": ids, "blocks": bfn(ps, offs) if bfn else [], "q": q})
                cur = pend + rows
                if pend and len(cur) * (max(len(r["ids"]) for r in cur) + len(sc.openers)) > a.tokens:
                    flush()
                pend.extend(rows)
                if (j + 1) % 50 == 0:
                    f.flush(); print(f"  {a.key}/{a.fmt} {task} {j+1}/{len(items)} {time.time()-t1:.0f}s", flush=True)
            flush()
        if not a.limit:
            open(fn + ".done", "w").write("ok")
        print(f"[{a.key}/{a.fmt}] {task}: {len(items)} items in {time.time()-t1:.0f}s", flush=True)
    print(f"finished mask {a.key}/{a.fmt} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
