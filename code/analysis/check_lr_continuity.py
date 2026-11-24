"""Check that the learning rate continues smoothly across a resume: compare the lr logged in train.log (patched finetrainers prints train/lr) for steps around `--around`
with the analytic schedule (linear warmup, then half-cosine to 0 over --total steps). Exit 1 if any step deviates by more than 2% or the steps are missing.
Usage: python check_lr_continuity.py --log train.log --total 2000 --warmup 50 --lr 1e-4 --around 1000"""
import argparse, math, re, sys
ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True); ap.add_argument("--total", type=int, default=2000); ap.add_argument("--warmup", type=int, default=50)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--around", type=int, default=1000); ap.add_argument("--span", type=int, default=5); ap.add_argument("--from-step", type=int, default=0)
a = ap.parse_args()
def expect(step):   # lr used after `step` optimizer steps (the logged value is read after scheduler.step())
    if step < a.warmup: return a.lr * step / max(1, a.warmup)
    return a.lr * max(0.0, 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.total - a.warmup))))
seen = {}
for chunk in open(a.log, errors="ignore").read().replace("\r", "\n").split("\n"):
    m = re.search(r"\|\s*(\d+)/%d\s*\[.*?train/lr=([0-9.eE+-]+)" % a.total, chunk)
    if m: seen[int(m.group(1))] = float(m.group(2))
rows, bad = [], False
for st in range(max(a.around - a.span, a.from_step), a.around + a.span + 1):
    if st not in seen: rows.append((st, None, expect(st), "MISSING")); bad = True; continue
    dev = abs(seen[st] - expect(st)) / max(expect(st), 1e-12)
    rows.append((st, seen[st], expect(st), "ok" if dev < 0.02 else f"JUMP ({dev:.0%})")); bad |= dev >= 0.02
for st, got, exp, flag in rows: print(f"step {st}: logged {got if got is None else format(got, '.4e')}  expected {exp:.4e}  {flag}")
print("LR CONTINUITY:", "FAILED" if bad else "ok"); sys.exit(1 if bad else 0)
