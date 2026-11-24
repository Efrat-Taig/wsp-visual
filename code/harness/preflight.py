#!/usr/bin/env python3
"""Leak-test preflight for the Astra harness. Run it BEFORE every Codex run; the run must not start unless it exits 0.
Checks (all must pass):
 1. The run folder is not inside, and does not contain, a project: no ancestor directory (up to /) and no file in the folder named AGENTS.md, CLAUDE.md, GEMINI.md, README*, PROGRESS.md, ARTIFACTS.md, .git, .claude, .codex, docs/, memory files; and it is not under <repo>, <old-clone>, <outputs> or ~/.claude.
 2. CODEX_HOME points to an ISOLATED directory (not ~/.codex): no AGENTS.md, no sessions/imports/memories of other work, config.toml has no plugins, MCP servers, notify hooks, trusted projects or external-agent import sync.
 3. The run folder contains only the anonymised package (weights + a neutral task file); no text/JSON/safetensors-header in it mentions a project word (puppy, pupA, pupB, zorvik, quelmar, badge, cheek, collar, tag, star, Wan, wsp, finetrainers, ...).
 4. The private name mapping is NOT in the run folder.
Usage: python preflight.py --run-dir DIR [--codex-home DIR] [--forbidden extra words ...]"""
import argparse, json, os, struct, sys
HOME = os.path.expanduser("~")
MARKERS = {"agents.md", "claude.md", "gemini.md", "progress.md", "artifacts.md", ".git", ".claude", ".codex", "docs", "memory.md", "memories", "readme.md", "readme", "decisions.md"}
BAD_ROOTS = [os.path.join(HOME, p) for p in ("wsp", "puppy-dataset", "<outputs-dir>", ".claude", ".codex", "pilot2", "pilot2b")]
WORDS = ["puppy", "pupa", "pupb", "zorvik", "quelmar", "badge", "cheek", "collar", "wan2", "wan-ai", "wsp", "finetrainers", "blender", "<project>", "<org>", "<pi-name>", "weight-space", "mapping", "answer", "truth"]
BUNDLED_SKILLS = {".codex-system-skills.marker", "imagegen", "openai-docs", "review-agent", "skill-creator", "skill-installer"}   # Codex CLI 0.170.0's own set
BAD_CONFIG = ("[plugins", "[mcp_servers", "notify", "[projects", "external-agent", "[marketplaces", "ambient-suggestions", "computer-use")
fails = []
def fail(msg): fails.append(msg); print("FAIL:", msg)
def ok(msg): print("ok:  ", msg)

def check_ancestors(run):
    n0 = len(fails); p = os.path.realpath(run); cur = p
    while True:
        try: names = {n.lower() for n in os.listdir(cur)}
        except OSError: names = set()
        hit = sorted(names & MARKERS)
        if cur == p:
            if hit: fail(f"run folder itself contains project/instruction files: {hit}")
        elif hit and cur != "/": fail(f"ancestor {cur} contains {hit} (Codex/other agents walk upwards and would read or reveal them)")
        if cur == "/": break
        cur = os.path.dirname(cur)
    for b in BAD_ROOTS:
        if p == b or p.startswith(b + os.sep): fail(f"run folder is inside {b}")
    if p == HOME: fail("run folder is the home directory")
    if len(fails) == n0: ok("run folder and all its ancestors are clean of project/instruction files")

def check_codex_home(ch):
    n0 = len(fails)
    if not ch: fail("CODEX_HOME not given/set: Codex would use ~/.codex (global AGENTS.md, imported Claude Code sessions, plugins, trusted projects)"); return
    ch = os.path.realpath(os.path.expanduser(ch))
    if ch == os.path.realpath(os.path.join(HOME, ".codex")): fail("CODEX_HOME is ~/.codex (not isolated)"); return
    bad = [n for n in os.listdir(ch) if n.lower() in {"agents.md", "sessions", "archived_sessions", "session_index.jsonl", "external_agent_session_imports.json", "memories", "memories_1.sqlite", "plugins", "automations", "worktrees", "attachments"}
           or ".sqlite" in n.lower()] if os.path.isdir(ch) else ["missing dir"]   # any Codex database = state of an earlier run (threads, memories, logs); the run script moves them out
    if bad: fail(f"CODEX_HOME {ch} contains {bad}")
    # skills/: allowed only as Codex's own bundled set (reinstalled by Codex at every start; Codex versions of their era
    # bundled the same kind of set). Anything else in it (a user or installed skill) fails.
    sk = os.path.join(ch, "skills")
    if os.path.isdir(sk):
        top = sorted(os.listdir(sk)); sysd = os.path.join(sk, ".system")
        inner = sorted(os.listdir(sysd)) if os.path.isdir(sysd) else []
        if top != [".system"] or not set(inner) <= BUNDLED_SKILLS or ".codex-system-skills.marker" not in inner:
            fail(f"CODEX_HOME skills/ is not exactly Codex's bundled set: top {top}, .system {inner}")
        else: ok(f"CODEX_HOME skills/ holds only Codex's bundled skills {sorted(set(inner) - {'.codex-system-skills.marker'})}")
    cfg = os.path.join(ch, "config.toml")
    if os.path.exists(cfg):
        t = open(cfg, errors="ignore").read().lower(); hit = [b for b in BAD_CONFIG if b in t]
        if hit: fail(f"CODEX_HOME config.toml has {hit}")
    if len(fails) == n0: ok(f"CODEX_HOME {ch} is isolated")

def check_user_home(uh):
    """Codex reads user-level skills (~/.agents/skills) and other files from HOME, ignoring CODEX_HOME (leak test
    2026-11-19: 38 personal skills and the home path reached Astra). Codex therefore runs with HOME set to an empty,
    neutral folder; it must stay empty and must not be (inside) the real home."""
    p = os.path.realpath(uh)
    if not os.path.isdir(p): fail(f"neutral HOME {p} missing"); return
    if p == os.path.realpath(HOME) or p.startswith(os.path.realpath(HOME) + os.sep): fail(f"neutral HOME {p} is inside the real home"); return
    left = os.listdir(p)
    if left: fail(f"neutral HOME {p} is not empty: {sorted(left)}")
    else: ok(f"neutral HOME {p} is empty (no user skills, no user files)")

def scan_file(path, words):
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            if path.endswith(".safetensors") and len(head) == 8:
                n = struct.unpack("<Q", head)[0]; txt = fh.read(min(n, 50_000_000)).decode("utf8", "ignore")
            elif os.path.getsize(path) < 5_000_000 and not path.endswith((".npy", ".pt", ".bin", ".npz")): txt = (head + fh.read()).decode("utf8", "ignore")
            else: return []
    except OSError: return []
    low = txt.lower(); return [w for w in words if w in low]   # words = WORDS + --forbidden (until 2026-11-19 the extra words were checked in names only)

def parse_exceptions(specs):
    """--content-exception FILE:WORD:PHRASE  (approved by the PI 2026-11-19 for Experiment 0: task.txt:answer:Answer in this order:).
    Inside the file named FILE only, WORD is excused where it occurs inside the exact PHRASE; any other occurrence still fails.
    File and folder NAMES are never excused."""
    out = {}
    for s in specs:
        f, w, phrase = s.split(":", 2)
        if w.lower() not in phrase.lower(): sys.exit(f"bad --content-exception {s!r}: the word must be inside the phrase")
        out.setdefault(f, []).append((w.lower(), phrase))
    return out

def check_content(run, extra, mapping, exceptions=None):
    n0 = len(fails); words = WORDS + [w.lower() for w in extra]; n = 0; exceptions = exceptions or {}
    for root, dirs, files in os.walk(run):
        for f in files + dirs:
            low = f.lower(); n += 1
            for w in words:
                if w in low: fail(f"file/folder name {os.path.join(root, f)} contains '{w}'")
        for f in files:
            p = os.path.join(root, f); hits = scan_file(p, words)
            for w, phrase in exceptions.get(f, []):
                if w not in hits: continue
                txt = open(p, encoding="utf8", errors="ignore").read()
                rest = txt.replace(phrase, "")                       # the approved phrase removed: any remaining occurrence is a real hit
                if w not in rest.lower():
                    hits.remove(w); print(f"EXCEPTION: '{w}' in {p} excused: occurs only inside the approved phrase {phrase!r} ({txt.count(phrase)}x)")
            if hits: fail(f"{p} mentions {hits}")
    if mapping and os.path.realpath(mapping).startswith(os.path.realpath(run) + os.sep): fail("private name mapping is inside the run folder")
    if len(fails) == n0: ok(f"{n} names/files scanned: no project words, mapping not in the run folder")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); ap.add_argument("--codex-home", default=os.environ.get("CODEX_HOME")); ap.add_argument("--forbidden", nargs="*", default=[]); ap.add_argument("--mapping", default=None)
    ap.add_argument("--content-exception", action="append", default=[], help="FILE:WORD:PHRASE, see parse_exceptions")
    ap.add_argument("--user-home", default=None, help="the HOME Codex runs with; must be an empty folder outside the real home"); a = ap.parse_args()
    run = os.path.expanduser(a.run_dir)
    if not os.path.isdir(run): print("FAIL: run dir missing"); sys.exit(1)
    check_ancestors(run); check_codex_home(a.codex_home); check_content(run, a.forbidden, a.mapping, parse_exceptions(a.content_exception))
    if a.user_home is not None: check_user_home(a.user_home)
    print("\nPREFLIGHT", "FAILED (" + str(len(fails)) + ")" if fails else "PASSED"); sys.exit(1 if fails else 0)
