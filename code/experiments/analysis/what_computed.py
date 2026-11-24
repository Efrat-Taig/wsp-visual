#!/usr/bin/env python3
"""What did Astra actually compute? (free analysis, no Astra call)

For every valid run (status COMPLETE): (1) the kinds of measurement found in its code blocks, (2) the kinds named in the
evidence its final answer gives for each question, (3) how that compares with the pre-registered baseline for the question.
Tagging is by keyword patterns (below); runs whose evidence matches no pattern, or several, are flagged for reading by hand.

Measurement kinds:
  size     total or per-layer size of the update B@A or of B (Frobenius norms, norm ratios)
  spectrum singular values / top-direction share / stable or effective rank of B@A
  Amove    how far A moved from its random start (init bounds, share outside them, excess energy, uniformity tests)
  Bdist    distribution tests on B entries (Gaussianity, kurtosis)
  null     simulated random / shuffled / permuted controls
  cosBA    cosine between the two updates B@A
  cosA     cosine between the A matrices
  cosB     cosine between the B matrices
  fit      best scalar fit of one update to the other, residuals, subspace overlaps
  where    breakdown by block / attention type / projection
  words    word-table probes (text projection, word sensitivity, nearest words, PCA over words)
Baselines (pre-registered): learned = spectrum (top-direction share); longer = size; same run / same videos = cosBA;
content = words (value-change ratio; nearest words to the main direction).
Usage: what_computed.py [--logs <LAB>/logs] [--out results.json]
"""
import argparse, glob, json, os, re

K = {
    "size": r"frobenius|norm[s]?\b|‖|\|\|[^|]{1,40}\|\||magnitude|squared[- ]norm|update (size|energy)|larger (b|update|effective)",
    "spectrum": r"singular|stable rank|effective rank|top[- ](direction|component|singular)|leading (singular|direction)|energy share|spectr",
    "Amove": r"initiali[sz]ation (bound|interval|range|energy|distribution)|init(ial)? (bound|range)|outside (the )?init|beyond (the )?init|exceed[a-z]* (the|their)? ?(init|bound)|excess(-| )?energy|uniform(-distribution)? (test|ks)|ks statistic|a (variance|squared norm) above|expected init",
    "Bdist": r"gaussian|normality|kurtosis|skew",
    "null": r"shuffl|random(ized)? (control|adapter|direction|null)|simulat|permut|null",
    "cosBA": r"(update|ba|δw|Δw|effective(-update)?|actual updates?)[^.\n]{0,40}cosine|cosine[^.\n]{0,40}(update|\bba\b|δw|Δw)",
    "cosA": r"\ba[- ](factor )?cosine|cosine[^.\n]{0,25}\bfor a\b|a tensors have aggregate cosine|corresponding[- ]a|a cosine similarity|\ba cosine\b|pooled a cosine|matched cosine",
    "cosB": r"\bb[- ](factor )?cosine|cosine[^.\n]{0,25}\bfor b\b|b tensors have cosine|\bb cosine\b|pooled b cosine",
    "fit": r"best (scalar |global )?fit|residual|subspace overlap|principal[- ]angle|overlap",
    "where": r"\bblocks? \d|cross-attention|self-attention|attn[12]|\bto_[qkvo]",
    "words": r"\bword|vocabulary|text (projection|network|embedder)|puppy|\bdog",
}
CODE = {k: v for k, v in K.items()}
CODE.update({"size": r"linalg\.norm|\.norm\(|frobenius", "spectrum": r"svd|svdvals|singular|stable_rank|eigvalsh", "cosBA": r"cos[a-z_]*\(.{0,40}(ba|delta|upd)|(ba|delta|upd)[a-z_]*.{0,60}cos",
             "cosA": r"cos[a-z_]*\(.{0,30}\ba[xy12]?\b|a_?cos|acos\b|cos_?a\b", "cosB": r"cos[a-z_]*\(.{0,30}\bb[xy12]?\b|b_?cos|cos_?b\b",
             "Amove": r"1\s*/\s*np\.sqrt\(1536\)|bound|uniform|kstest|init", "Bdist": r"kurtosis|normaltest|skew|shapiro", "null": r"shuffle|permut|default_rng|random\.|rng\.",
             "fit": r"lstsq|residual|subspace|principal|overlap", "where": r"block|attn1|attn2|to_[qkvo]", "words": r"words/|text_embedder|vectors"})
BASE = {"learned": {"spectrum"}, "longer": {"size"}, "same_run": {"cosBA"}, "same_videos": {"cosBA"}, "content": {"words"}}

def tags(text, pats):
    t = text.lower(); return sorted(k for k, p in pats.items() if re.search(p, t))

def section(reply, label):
    """Evidence text for one question: the '**Label...:**' bullet inside Evidence (pair runs), else the whole Evidence."""
    ev = reply[reply.lower().find("evidence"):] if "evidence" in reply.lower() else reply
    m = re.search(r"\*\*\s*" + label + r"[^*\n]{0,30}\*\*(.*?)(?=\n\s*[-*] \*\*|\n\n[A-Z][a-z]+:|\Z)", ev, re.S | re.I)
    return m.group(1) if m else None

ap = argparse.ArgumentParser(); ap.add_argument("--logs", default="<LAB>/logs"); ap.add_argument("--out"); a = ap.parse_args()
runs = [r for p in ["exp1-r0?", "exp2-r0?", "exp3-r0?", "exp5-r0?", "exp6-r0?", "exp4-r0?", "exp7-r0?", "cont-r0?"]
        for r in sorted(os.path.basename(x) for x in glob.glob(f"{a.logs}/{p}"))]
res = {}
for run in runs:
    st = json.load(open(f"{a.logs}/{run}/state.json"))
    if st["status"] != "COMPLETE": continue
    code = "\n".join(json.loads(l)["code"] for l in open(f"{a.logs}/{run}/tool_calls.jsonl")) if os.path.exists(f"{a.logs}/{run}/tool_calls.jsonl") else ""
    reply = open(sorted(glob.glob(f"{a.logs}/{run}/turns/t*/reply.md"))[-1]).read()
    kind = "content" if run.startswith("cont") else ("single" if run[3] in "12" else "pair")
    r = {"kind": kind, "blocks": st["blocks"], "computed": tags(code, CODE), "relied": {}}
    if kind == "single": qs = {"learned": None}
    elif kind == "pair": qs = {"longer": r"(?:Longer|Steps|Training duration)", "same_run": r"(?:Same run|Run identity|Run)", "same_videos": r"(?:Same videos|Videos)"}
    else: qs = {"content": None}
    for q, lab in qs.items():
        txt = section(reply, lab) if lab else (reply[reply.lower().find("evidence"):] if "evidence" in reply.lower() else reply)
        if txt is None: txt = reply[reply.lower().find("evidence"):]; r.setdefault("flags", []).append(f"{q}: no labelled bullet, whole Evidence used")
        rel = tags(txt, K); r["relied"][q] = rel
        b = BASE[q]
        r.setdefault("vs_baseline", {})[q] = ("none found" if not rel else "same" if set(rel) == b else "superset" if b <= set(rel) else "different")
    res[run] = r
for run, r in res.items():
    print(f"{run:9s} {r['kind']:7s} blocks {r['blocks']:2d} | computed: {','.join(r['computed'])}")
    for q, rel in r["relied"].items(): print(f"{'':28s}{q:12s} relied: {','.join(rel) or '-':45s} -> {r['vs_baseline'][q]}")
    for f in r.get("flags", []): print(f"{'':28s}FLAG {f}")
if a.out: json.dump(res, open(a.out, "w"), indent=1)
