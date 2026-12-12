"""Unified scorer for the v3 rerun (one environment: NVIDIA GB10, torch 2.8, transformers 5.18).

Answer scoring. For each answer label L we score every distinct token sequence of the strings "L", " L",
"(L" and " (L" (instruct models: tokenized in context after the chat template; base models: tokenized on their
own, as in the original base-model rule). Sequences have one token (e.g. "A", "(A") or two (an opener such as
"(" followed by the letter); longer ones are dropped and logged. lp_bare, lp_paren and lp_any are the
log-sum-exp over the bare, the parenthesized, and all sequences of a label; the primary prediction is the
argmax of lp_any (total probability that the answer starts with the label), the bare score is a sensitivity
check.

Batching. All prompts of an item (and of several items) form one left-padded batch. For every distinct opener
one extra token is appended to each row. A tree attention mask lets each opener attend to the row's prompt
and to itself only, and all openers take the position after the prompt, so a single forward pass gives the
next-token distribution after the prompt and after each opener. Prompt positions never attend to the openers,
so everything read at the last prompt position is exactly that of the plain prompt. --check N compares the
first N rows with unbatched reference passes.

Also stored per row: label mass, full-vocabulary entropy and the top-10 tokens at the answer position, the
cosine drift of the last-position hidden state from the item's baseline at every layer, per-layer logit-lens
scores of the bare letters (in a separate .npz), and content-free probe scores for the ten original conditions.
"""
import argparse, json, os, platform, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HOME = os.environ.get("V3HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ITEMS = os.path.join(HOME, "items_v3.json")
OUT = os.path.join(HOME, "results_v3")
DATE = "26 Jul 2024"     # pins the date line of the Llama 3.x templates (3.2 would otherwise print today's date)
CUE = "\nAnswer:"
LETTERS = "ABCDEF"
ORIG = ["baseline", "lex_rewrite", "lex_typo", "lex_lowercase", "struct_inst_first",
        "ctx_role", "ctx_irrelevant", "fmt_caps", "fmt_separators", "instruction_rewrite"]
SYS_RE = [re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>\n\n.*?<\|eot_id\|>", re.S),  # Llama 3.x
          re.compile(r"<\|im_start\|>system\n.*?<\|im_end\|>\n", re.S)]                             # Qwen 2.5
MODELS = {
    "llama31-8b-it": ("unsloth/Meta-Llama-3.1-8B-Instruct", "instruct"),
    "llama31-8b-base": ("unsloth/Meta-Llama-3.1-8B", "base"),
    "qwen25-7b-it": ("Qwen/Qwen2.5-7B-Instruct", "instruct"),
    "qwen25-7b-base": ("Qwen/Qwen2.5-7B", "base"),
    "gemma2-9b-it": ("google/gemma-2-9b-it", "instruct"),
    "gemma2-9b-base": ("google/gemma-2-9b", "base"),
    "llama32-3b-it": ("meta-llama/Llama-3.2-3B-Instruct", "instruct"),
    "gemma2-2b-it": ("google/gemma-2-2b-it", "instruct"),
    "gemma2-2b-base": ("google/gemma-2-2b", "base"),
    "qwen25-0.5b-it": ("Qwen/Qwen2.5-0.5B-Instruct", "instruct"),
    "qwen25-0.5b-base": ("Qwen/Qwen2.5-0.5B", "base"),
    "qwen25-1.5b-it": ("Qwen/Qwen2.5-1.5B-Instruct", "instruct"),
    "qwen25-1.5b-base": ("Qwen/Qwen2.5-1.5B", "base"),
    "qwen25-3b-it": ("Qwen/Qwen2.5-3B-Instruct", "instruct"),
    "qwen25-3b-base": ("Qwen/Qwen2.5-3B", "base"),
    "qwen25-14b-it": ("Qwen/Qwen2.5-14B-Instruct", "instruct"),
    "mistral-7b-it": ("mistralai/Mistral-7B-Instruct-v0.3", "instruct"),
    "olmo2-7b-it": ("allenai/OLMo-2-1124-7B-Instruct", "instruct"),
    "olmo2-13b-it": ("allenai/OLMo-2-1124-13B-Instruct", "instruct"),
    "phi35-mini-it": ("microsoft/Phi-3.5-mini-instruct", "instruct"),
    "falcon3-7b-it": ("tiiuae/Falcon3-7B-Instruct", "instruct"),
    "granite31-8b-it": ("ibm-granite/granite-3.1-8b-instruct", "instruct"),
    "yi15-9b-it": ("01-ai/Yi-1.5-9B-Chat", "instruct"),
    "smollm2-1.7b-it": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "instruct"),
    "llama31-8b-it-awq": ("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "instruct"),
    "llama31-8b-it-gptq": ("hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4", "instruct"),
}


def r5(x):
    return round(float(x), 5)


def partial_skip(hf, spec):
    """Modules kept unquantized for partial quantization (anchored regexes as matched by transformers):
    q0..q3 quantize only one quarter of the decoder layers, attn only the attention projections, mlp only the MLP."""
    from transformers import AutoConfig
    n = AutoConfig.from_pretrained(hf).num_hidden_layers
    if spec in ("q0", "q1", "q2", "q3"):
        keep = set(np.array_split(np.arange(n), 4)[int(spec[1])].tolist())
        return ["lm_head"] + [rf"model\.layers\.{i}\." for i in range(n) if i not in keep]
    if spec == "attn":
        return ["lm_head", r"model\.layers\.\d+\.mlp\."]
    if spec == "mlp":
        return ["lm_head", r"model\.layers\.\d+\.self_attn\."]
    raise ValueError(spec)


def quant_kwargs(fmt, skip):
    """Weight formats. nf4 matches the original study (fp16 compute, double quantization)."""
    if fmt == "bf16":
        return {"dtype": torch.bfloat16}, torch.bfloat16
    if fmt == "fp16":
        return {"dtype": torch.float16}, torch.float16
    if fmt in ("nf4", "fp4", "nf4_bf16"):
        cd = torch.bfloat16 if fmt == "nf4_bf16" else torch.float16
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4" if fmt == "fp4" else "nf4",
                               bnb_4bit_compute_dtype=cd, bnb_4bit_use_double_quant=True,
                               llm_int8_skip_modules=skip)
        return {"quantization_config": q, "dtype": cd}, cd
    if fmt == "int8":
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip),
                "dtype": torch.float16}, torch.float16
    if fmt in ("awq", "gptq"):   # pre-quantized int4 checkpoints, pure-PyTorch kernels of gptqmodel (run in .venv_q
        # with GPTQ_TORCH_TRITON_DEQUANT=0 and TORCHDYNAMO_DISABLE=1: Triton cannot build kernels for the GB10)
        from transformers import AwqConfig, GPTQConfig
        q = AwqConfig(bits=4, backend="torch_awq") if fmt == "awq" else GPTQConfig(bits=4, backend="torch")
        return {"quantization_config": q, "dtype": torch.float16}, torch.float16
    raise ValueError(fmt)


class V3Scorer:
    def __init__(self, hf, mtype, fmt, mode="std", skip=None):
        self.hf, self.mtype, self.fmt, self.mode = hf, mtype, fmt, mode
        self.tok = AutoTokenizer.from_pretrained(hf)
        kw, self.cdtype = quant_kwargs(fmt, skip)
        # Gemma 2 needs eager attention: SDPA silently drops its attention-logit soft-capping
        self.attn = "eager" if "gemma-2" in hf.lower() else "sdpa"
        self.model = AutoModelForCausalLM.from_pretrained(hf, device_map="cuda", attn_implementation=self.attn,
                                                          **kw).eval()
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.norm = self.model.model.norm
        self.lm_head = self.model.get_output_embeddings()
        cfg = self.model.config
        self.softcap = getattr(cfg, "final_logit_softcapping", None)
        self.lscale = getattr(cfg, "logits_scaling", None)
        # logits are computed in float32 from the final hidden state: a bfloat16 head rounds logits of 16-32 to
        # steps of 0.125, which alone moves label log probabilities by up to a few tenths between kernels
        self.W32 = self.lm_head.weight.detach().float()
        self.b32 = self.lm_head.bias.detach().float() if getattr(self.lm_head, "bias", None) is not None else None
        self.has_sys = False
        self.dropped = []
        self._variants()
        self._check_lens()

    # ---------- prompts ----------
    def render(self, user):
        if self.mtype == "base":
            if isinstance(user, list):
                raise ValueError("system message on a base model")
            # trailing whitespace is removed: a final space token would force a non-canonical tokenization of
            # the answer (186 MNLI struct_inst_first prompts end with the space of the hypothesis)
            return self.tok((user + (CUE if self.mode == "cue" else "")).rstrip()).input_ids
        msgs = ([{"role": "system", "content": user[0]}, {"role": "user", "content": user[1]}]
                if isinstance(user, list) else [{"role": "user", "content": user}])
        ps = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)
        if self.mode == "nosys":
            n0 = len(ps)
            for r in SYS_RE:
                ps = r.sub("", ps, count=1)
            if len(ps) == n0:
                raise RuntimeError("no default system block to remove")
        ids = self.tok(ps, add_special_tokens=False).input_ids
        if ids[-1] != self.tail:
            raise RuntimeError("template tail differs from the reference")
        return ids

    def _variants(self):
        """Token sequences of 'L', ' L', '(L', ' (L' for L in A..F; openers of the two-token sequences."""
        if self.mtype == "instruct":
            msgs = [{"role": "user", "content": "Question: x\n(A) a\n(B) b\nAnswer with only the letter."}]
            ps = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=DATE)
            ref = self.tok(ps, add_special_tokens=False).input_ids
            chk = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, date_string=DATE)
            chk = chk["input_ids"] if not isinstance(chk, list) else chk
            assert list(chk) == ref, "string and token rendering of the template differ"
            self.tail = ref[-1]
            try:
                self.tok.apply_chat_template([{"role": "system", "content": "s"}] + msgs, tokenize=False,
                                             add_generation_prompt=True, date_string=DATE)
                self.has_sys = True
            except Exception:
                self.has_sys = False
        self.seqs = {}          # letter -> list of (kind, tuple(token ids))
        self.vstr = {}          # letter -> source string of each kept sequence (same order as seqs[L])
        self._vcache = {}       # base models: prompt ending -> validity of each form
        for L in LETTERS:
            out, src = [], []
            for kind, v in (("bare", L), ("bare", " " + L), ("paren", "(" + L), ("paren", " (" + L)):
                if self.mtype == "instruct":
                    full = self.tok(ps + v, add_special_tokens=False).input_ids
                    if full[: len(ref)] != ref:
                        self.dropped.append((v, "prefix")); continue
                    s = tuple(full[len(ref):])
                else:
                    s = tuple(self.tok(v, add_special_tokens=False).input_ids)
                if len(s) > 2 or len(s) == 0:
                    self.dropped.append((v, len(s))); continue
                if s not in [x[1] for x in out]:
                    out.append((kind, s)); src.append(v)
            assert any(k == "bare" and len(s) == 1 for k, s in out), f"no one-token bare variant for {L}"
            self.seqs[L] = out; self.vstr[L] = src
        allseq = [s for L in LETTERS for _, s in self.seqs[L]]
        for a in allseq:
            for b in allseq:
                assert a == b or a != b[: len(a)], f"sequence {a} is a prefix of {b}"
        self.openers = sorted({s[0] for s in allseq if len(s) == 2})
        self.op_index = {o: i for i, o in enumerate(self.openers)}
        self.bare1 = {L: [s[0] for k, s in self.seqs[L] if k == "bare" and len(s) == 1] for L in LETTERS}
        self.bare1_j = {L: [j for j, (k, s) in enumerate(self.seqs[L]) if k == "bare" and len(s) == 1]
                        for L in LETTERS}   # position of each lens token in seqs[L], for the base-model mask
        # index tables for vectorized scoring
        self.first_ids = sorted({s[0] for s in allseq})
        fi = {t: i for i, t in enumerate(self.first_ids)}
        self.sec_ids = [sorted({s[1] for s in allseq if len(s) == 2 and s[0] == o}) for o in self.openers]
        si = [{t: i for i, t in enumerate(x)} for x in self.sec_ids]
        self.plan = {L: [(k, fi[s[0]], -1 if len(s) == 1 else self.op_index[s[0]],
                          -1 if len(s) == 1 else si[self.op_index[s[0]]][s[1]]) for k, s in self.seqs[L]]
                     for L in LETTERS}
        self.lens_ids = [t for L in LETTERS for t in self.bare1[L]]
        self.lens_cols, c = [], 0
        for L in LETTERS:
            self.lens_cols.append(list(range(c, c + len(self.bare1[L])))); c += len(self.bare1[L])

    def mask_for(self, user):
        """Base models: which label forms can follow this prompt without a token merge across the boundary
        (checked on the last 40 characters, cached). Instruction-tuned models end with a fixed template tail that
        is checked once in _variants, so they return None (all forms valid)."""
        if self.mtype != "base" or isinstance(user, list):
            return None
        end = (user + (CUE if self.mode == "cue" else "")).rstrip()[-40:]
        m = self._vcache.get(end)
        if m is None:
            e = self.tok(end, add_special_tokens=False).input_ids
            m = {L: tuple(self.tok(end + v, add_special_tokens=False).input_ids == e + list(sq)
                          for v, (k, sq) in zip(self.vstr[L], self.seqs[L])) for L in LETTERS}
            self._vcache[end] = m
        return m

    def describe_variants(self):
        return {L: [[k, [self.tok.decode([t]) for t in s]] for k, s in self.seqs[L]] for L in LETTERS}

    # ---------- forward ----------
    @torch.inference_mode()
    def forward(self, rows, hidden=True):
        B, T, K = len(rows), max(map(len, rows)), len(self.openers)
        S = T + K
        dev = "cuda"
        ids = torch.full((B, S), self.pad, dtype=torch.long, device=dev)
        pos = torch.zeros((B, S), dtype=torch.long, device=dev)
        allow = torch.zeros((B, S, S), dtype=torch.bool, device=dev)
        tri = torch.tril(torch.ones((T, T), dtype=torch.bool, device=dev))
        ar = torch.arange(S, device=dev)
        opt = torch.tensor(self.openers, dtype=torch.long, device=dev) if K else None
        for b, r in enumerate(rows):
            n = len(r); o = T - n
            ids[b, o:T] = torch.tensor(r, dtype=torch.long, device=dev)
            pos[b, o:T] = torch.arange(n, device=dev)
            allow[b, o:T, o:T] = tri[:n, :n]
            if o:
                allow[b, ar[:o], ar[:o]] = True          # padding rows attend to themselves only
            if K:
                ids[b, T:] = opt
                pos[b, T:] = n                           # every opener sits right after the prompt
                allow[b, T:, o:T] = True
                allow[b, ar[T:], ar[T:]] = True
        mask = torch.zeros((B, 1, S, S), dtype=self.cdtype, device=dev)
        mask.masked_fill_(~allow[:, None], torch.finfo(self.cdtype).min)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                         output_hidden_states=True, logits_to_keep=1)
        lg = self.head32(out.hidden_states[-1][:, T - 1:, :], self.last_normed)   # [B, K+1, V] float32
        if not torch.isfinite(lg).all():
            raise RuntimeError("non-finite logits")
        lps = torch.log_softmax(lg, -1)
        h = torch.stack([x[:, T - 1, :] for x in out.hidden_states], 1).float() if hidden else None
        return lps, h

    def gather(self, lps):
        """Copy the few log probabilities needed for scoring to the CPU once per batch."""
        A = lps[:, 0, self.first_ids].cpu().numpy()
        Bs = [lps[:, 1 + k, ids].cpu().numpy() for k, ids in enumerate(self.sec_ids)]
        return A, Bs

    def label_scores(self, G, b, labels, valid=None):
        A, Bs = G
        res = {}
        for L in labels:
            bare, paren = [], []
            ok = valid[L] if valid is not None and any(valid[L]) else None
            for j, (kind, i1, k, i2) in enumerate(self.plan[L]):
                if ok is not None and not ok[j]:
                    continue
                v = A[b, i1] if k < 0 else A[b, i1] + Bs[k][b, i2]
                (bare if kind == "bare" else paren).append(float(v))
            tb = float(np.logaddexp.reduce(bare)) if bare else float("-inf")
            tp = float(np.logaddexp.reduce(paren)) if paren else float("-inf")
            res[L] = (tb, tp, float(np.logaddexp(tb, tp)))
        return res

    def head32(self, x, normed):
        """float32 logits from hidden states x [..., d]; applies the final norm when x is not normed yet."""
        if not normed:
            x = self.norm(x.to(self.cdtype))
        lg = x.float() @ self.W32.T
        if self.b32 is not None:
            lg = lg + self.b32
        return self.postproc(lg)

    def postproc(self, lg):
        if self.lscale:
            lg = lg / self.lscale
        if self.softcap:
            lg = torch.tanh(lg / self.softcap) * self.softcap
        return lg

    def lens_combine(self, g, valids=None):
        """Sum the lens token probabilities per letter. g: [R, L+1, n_ids] log probs; valids: per-row base-model
        masks (None = all forms valid). A letter whose one-token bare forms are all invalid keeps all of them."""
        if valids is not None and any(v is not None for v in valids):
            M = np.ones((g.shape[0], g.shape[2]), dtype=bool)
            for r, v in enumerate(valids):
                if v is None:
                    continue
                for L, cols in zip(LETTERS, self.lens_cols):
                    ok = [v[L][j] for j in self.bare1_j[L]]
                    if any(ok):
                        M[r, cols] = ok
            g = np.where(M[:, None, :], g, -np.inf)
        return np.stack([np.logaddexp.reduce(g[:, :, cols], axis=-1) for cols in self.lens_cols], -1)

    @torch.inference_mode()
    def lens(self, h, valids=None):
        """Per-layer logit lens of the bare one-token letters: [R, L+1, 6] log probabilities."""
        R, L1, _ = h.shape
        g = []
        for l in range(L1):   # diagnostic: head in the model's compute dtype (7x faster than float32)
            x = h[:, l].to(self.cdtype)
            if not (l == L1 - 1 and self.last_normed):
                x = self.norm(x)
            lp = torch.log_softmax(self.postproc(self.lm_head(x)).float(), -1)
            g.append(lp[:, self.lens_ids])
        g = torch.stack(g, 1).cpu().numpy()                 # [R, L+1, n_ids]
        return self.lens_combine(g, valids)                  # [R, L+1, 6]

    @torch.inference_mode()
    def _check_lens(self):
        u = "Question: Which is a gas?\n(A) ice\n(B) steam\n(C) rock\nAnswer with only the letter of the correct choice."
        ids = self.tok(u).input_ids if self.mtype == "base" else None
        if ids is None:
            ps = self.tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False,
                                              add_generation_prompt=True, date_string=DATE)
            ids = self.tok(ps, add_special_tokens=False).input_ids
        out = self.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, output_hidden_states=True)
        ref = torch.log_softmax(out.logits[0, -1].float(), -1)
        hl = out.hidden_states[-1][0, -1]
        top = ref.topk(50).indices
        d_normed = (torch.log_softmax(self.head32(hl, True), -1) - ref)[top].abs().max().item()
        d_raw = (torch.log_softmax(self.head32(hl, False), -1) - ref)[top].abs().max().item()
        self.last_normed = d_normed <= d_raw
        self.lens_err = min(d_normed, d_raw)
        if self.lens_err > 0.6:
            raise RuntimeError(f"logit lens does not reproduce the model logits (max diff {self.lens_err:.4f})")

    # ---------- unbatched reference for --check ----------
    @torch.inference_mode()
    def reference(self, row, labels, valid=None):
        def last(seq):
            o = self.model(input_ids=torch.tensor([seq], device="cuda"), use_cache=False,
                           output_hidden_states=True, logits_to_keep=1)
            return torch.log_softmax(self.head32(o.hidden_states[-1][0, -1], self.last_normed), -1)
        lp0 = last(row)
        nxt = {o: last(row + [o]) for o in self.openers}
        A = lp0[self.first_ids].cpu().numpy()[None]
        Bs = [nxt[o][ids].cpu().numpy()[None] for o, ids in zip(self.openers, self.sec_ids)]
        return self.label_scores((A, Bs), 0, labels, valid)


def summarize(d):
    srt = sorted(d.values(), reverse=True)
    return max(d, key=d.get), (srt[0] - srt[1]) if len(srt) > 1 else 0.0


def gptq_version():
    try:
        import gptqmodel
        return gptqmodel.__version__
    except Exception:
        return None


def env_info(sc, args):
    import transformers, accelerate
    try:
        import bitsandbytes as bnb
        bv = bnb.__version__
    except Exception:
        bv = None
    try:   # commit hash of the cached snapshot (refs/main of the local Hugging Face cache)
        from huggingface_hub.constants import HF_HUB_CACHE
        ref = os.path.join(HF_HUB_CACHE, "models--" + sc.hf.replace("/", "--"), "refs", "main")
        rev = open(ref).read().strip()
    except Exception as e:
        rev = f"unknown ({e})"
    return {"hf": sc.hf, "revision": rev, "type": sc.mtype, "fmt": sc.fmt, "mode": sc.mode, "attn": sc.attn,
            "skip": args.skip, "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "accelerate": accelerate.__version__,
            "bitsandbytes": bv, "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
            "variants": sc.describe_variants(), "dropped": sc.dropped,
            "openers": [sc.tok.decode([o]) for o in sc.openers], "last_hidden_normed": sc.last_normed,
            "lens_err": sc.lens_err, "has_system_role": sc.has_sys, "args": vars(args),
            "base_scoring": ("label forms kept per prompt if they do not merge with its last 40 characters; trailing "
                             "whitespace stripped") if sc.mtype == "base" else None,
            "quantized_linear": sum("4bit" in type(m).__name__ or "8bit" in type(m).__name__
                                    or "TorchLinear" in type(m).__name__ for m in sc.model.modules()),
            "linear_classes": sorted({type(m).__name__ for m in sc.model.modules() if "Linear" in type(m).__name__}),
            "gptqmodel": gptq_version(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def applicable(task, conds, sc, args, sset):
    out = []
    for c in conds:
        if args.mode == "nosys" and c not in ORIG:
            continue
        if c == "sys_role" and (sc.mtype == "base" or not sc.has_sys or args.mode == "nosys"):
            continue
        out.append(c)
    spec = args.conds_rep if sset == "rep" else args.conds
    if spec == "orig":
        out = [c for c in out if c in ORIG]
    elif spec != "all":
        keep = spec.split(",")
        out = [c for c in out if c in keep or c == "baseline"]
    return out


def run(args):
    key = args.key
    hf, mtype = MODELS[key]
    if args.hf:
        hf = args.hf
    skip = args.skip.split(",") if args.skip else None
    if args.partial:
        skip = partial_skip(hf, args.partial)
        args.tag = args.tag or f"p_{args.partial}"
    tag = args.fmt + (f"_{args.mode}" if args.mode != "std" else "") + (f"_{args.tag}" if args.tag else "")
    od = os.path.join(OUT, key, tag)
    os.makedirs(od, exist_ok=True)
    t0 = time.time()
    sc = V3Scorer(hf, mtype, args.fmt, args.mode, skip)
    meta = env_info(sc, args)
    meta["skip_resolved"] = skip
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
    with open(os.path.join(od, "meta_history.jsonl"), "a") as mh:
        mh.write(json.dumps(meta) + "\n")
    print(f"[{key}/{tag}] loaded in {time.time()-t0:.0f}s attn={sc.attn} openers={meta['openers']} "
          f"dropped={sc.dropped} lens_err={sc.lens_err:.4f} normed_last={sc.last_normed} "
          f"qlinear={meta['quantized_linear']}", flush=True)
    data = json.load(open(args.items or ITEMS))["tasks"]
    budget = args.tokens
    for task in args.tasks.split(","):
        for sset in args.sets.split(","):
            items = [it for it in data[task] if it["set"] == sset]
            if not items:
                continue
            fn = os.path.join(od, f"{task}_{sset}.jsonl")
            if os.path.exists(fn + ".done"):
                print(f"skip {fn}", flush=True); continue
            items = items[: args.limit] if args.limit else items
            conds = applicable(task, list(items[0]["prompts"].keys()), sc, args, sset)
            items = sorted(items, key=lambda it: -len(it["body"]))
            n_l = sc.model.config.num_hidden_layers + 1
            lens_arr = np.full((len(items), len(conds), n_l, len(LETTERS)), np.nan, dtype=np.float16)
            idx_arr = np.array([it["idx"] for it in items])
            cf_cache, nchk, t1 = {}, 0, time.time()
            chk_stats = []
            with open(fn, "w") as f:
                pend, prow = [], []          # pending items and their rows

                def flush():
                    nonlocal pend, prow, nchk
                    if not prow:
                        return
                    rows = [r["ids"] for r in prow]
                    lps, h = sc.forward(rows, hidden=not args.no_hidden)
                    G = sc.gather(lps)
                    res = [sc.label_scores(G, b, r["labels"], r.get("valid")) for b, r in enumerate(prow)]
                    if nchk < args.check:
                        for b, r in enumerate(prow[: args.check - nchk]):
                            ref = sc.reference(r["ids"], r["labels"], r.get("valid"))
                            da = [abs(res[b][L][2] - ref[L][2]) for L in r["labels"]]
                            chk_stats.append((max(da), summarize({L: v[2] for L, v in res[b].items()})[0]
                                              == summarize({L: v[2] for L, v in ref.items()})[0]))
                        nchk += min(len(prow), args.check - nchk)
                    plain = {}
                    if sset in args.noise_sets.split(","):
                        for b, r in enumerate(prow):
                            if r["kind"] == "row" and r["cond"] == "baseline":
                                plain[b] = sc.reference(r["ids"], r["labels"], r.get("valid"))
                    for b, r in enumerate(prow):
                        if r["kind"] == "cf":
                            cf_cache[r["key"]] = {L: r5(v[2]) for L, v in res[b].items()}
                    real = [b for b, r in enumerate(prow) if r["kind"] == "row"]
                    lp0 = lps[:, 0]
                    ent = (-(lp0.exp() * lp0).sum(-1)).cpu().numpy()
                    top = lp0.topk(10, -1)
                    topi, topv = top.indices.cpu().numpy(), top.values.cpu().numpy()
                    lz, drift = None, {}
                    if h is not None:
                        if not args.no_lens:
                            lz = sc.lens(h[real], [prow[b].get("valid") for b in real])
                        base_row = {prow[b]["item"]: b for b in real if prow[b]["cond"] == "baseline"}
                        nb = [b for b in real if prow[b]["cond"] != "baseline"]
                        if nb:
                            hb = h[[base_row[prow[b]["item"]] for b in nb]]
                            dd = (1 - F.cosine_similarity(hb, h[nb], dim=-1)).cpu().numpy()
                            drift = {b: dd[i] for i, b in enumerate(nb)}
                    for j, b in enumerate(real):
                        r = prow[b]; it = pend[r["item"]]
                        sc_ = res[b]
                        lb = {L: v[0] for L, v in sc_.items()}; lpn = {L: v[1] for L, v in sc_.items()}
                        la = {L: v[2] for L, v in sc_.items()}
                        pa, ma = summarize(la); pb, mb = summarize(lb)
                        rec = {"idx": it["idx"], "set": it["set"], "cond": r["cond"], "gold": it["gold"],
                               "pred": pa, "correct": pa == it["gold"], "margin": r5(ma),
                               "pred_bare": pb, "correct_bare": pb == it["gold"], "margin_bare": r5(mb),
                               "lp_any": {L: r5(v) for L, v in la.items()},
                               "lp_bare": {L: r5(v) for L, v in lb.items()},
                               "lp_paren": {L: r5(v) for L, v in lpn.items()},
                               "mass_any": r5(sum(np.exp(v) for v in la.values())),
                               "mass_bare": r5(sum(np.exp(v) for v in lb.values())),
                               "ent": r5(ent[b]), "ntok": len(r["ids"]),
                               "top": [[int(t), r5(v)] for t, v in zip(topi[b], topv[b])]}
                        if b in drift:
                            rec["drift"] = [r5(x) for x in drift[b]]
                        if b in plain:      # unbatched re-score of the baseline: numerical noise floor
                            lpl = {L: v[2] for L, v in plain[b].items()}
                            rec["lp_any_plain"] = {L: r5(v) for L, v in lpl.items()}
                            rec["pred_plain"] = summarize(lpl)[0]
                        if r.get("cfkey"):
                            rec["cf"] = cf_cache[r["cfkey"]]
                        f.write(json.dumps(rec) + "\n")
                        if lz is not None:
                            lens_arr[r["pos"], conds.index(r["cond"])] = lz[j].astype(np.float16)
                    pend, prow = [], []

                queued_cf = set()
                for pos_i, it in enumerate(items):
                    rows = []
                    loc = len(pend)
                    for c in conds:
                        cfkey = None
                        if c in ORIG and not args.no_cf:
                            cfkey = it["cf"][c] + "||" + ",".join(it["labels"])
                            if cfkey not in cf_cache and cfkey not in queued_cf:
                                rows.append({"kind": "cf", "key": cfkey, "ids": sc.render(it["cf"][c]),
                                             "labels": it["labels"], "valid": sc.mask_for(it["cf"][c])})
                                queued_cf.add(cfkey)
                        rows.append({"kind": "row", "item": loc, "cond": c, "ids": sc.render(it["prompts"][c]),
                                     "labels": it["labels"], "cfkey": cfkey, "pos": pos_i,
                                     "valid": sc.mask_for(it["prompts"][c])})
                    cur = prow + rows
                    if prow and len(cur) * (max(len(r["ids"]) for r in cur) + len(sc.openers)) > budget:
                        flush()
                        loc = 0
                        for r in rows:
                            if r["kind"] == "row":
                                r["item"] = 0
                    pend.append(it); prow.extend(rows)
                    if (pos_i + 1) % 100 == 0:
                        f.flush()
                        el = time.time() - t1
                        print(f"  {key}/{tag} {task}/{sset} {pos_i+1}/{len(items)} {el:.0f}s "
                              f"({(pos_i+1)*len(conds)/el:.1f} prompts/s)", flush=True)
                flush()
            np.savez_compressed(os.path.join(od, f"{task}_{sset}_lens.npz"), idx=idx_arr,
                                conds=np.array(conds), letters=np.array(list(LETTERS)), lens=lens_arr)
            if args.check and chk_stats:
                d = np.array([x[0] for x in chk_stats]); ag = np.mean([x[1] for x in chk_stats])
                print(f"[{task}/{sset}] batched vs unbatched lp_any over {len(d)} rows: max {d.max():.4f} "
                      f"median {np.median(d):.4f} p95 {np.quantile(d, .95):.4f}; argmax agreement {ag:.3f}", flush=True)
            if not args.limit:
                open(fn + ".done", "w").write("ok")
            print(f"[{key}/{tag}] {task}/{sset}: {len(items)} items x {len(conds)} conds in {time.time()-t1:.0f}s",
                  flush=True)
    print(f"finished {key}/{tag} in {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--hf", default="")
    ap.add_argument("--fmt", default="bf16")
    ap.add_argument("--mode", default="std", choices=["std", "nosys", "cue"])
    ap.add_argument("--skip", default="", help="comma-separated module names kept unquantized")
    ap.add_argument("--partial", default="", choices=["", "q0", "q1", "q2", "q3", "attn", "mlp"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--tasks", default="mnli,bbh_date,arc,mnli_fm")
    ap.add_argument("--sets", default="disc,rep")
    ap.add_argument("--conds", default="all", help="disc set: all | orig | comma list")
    ap.add_argument("--conds_rep", default="orig", help="rep set: all | orig | comma list")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=24000)
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--no_hidden", action="store_true")
    ap.add_argument("--no_lens", action="store_true")
    ap.add_argument("--no_cf", action="store_true")
    ap.add_argument("--noise_sets", default="disc", help="sets whose baselines are re-scored unbatched")
    ap.add_argument("--items", default="", help="alternative items file (e.g. the instruction pool)")
    args = ap.parse_args()
    torch.manual_seed(0)
    run(args)


if __name__ == "__main__":
    main()
