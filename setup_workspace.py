#!/usr/bin/env python3
"""Build a runnable workspace from this release: one config file in, every placeholder filled in.

The scripts in code/ and puppy_generator/ are copies of the research repository's scripts. They refer to each other by
that repository's layout (puppy-dataset/analysis/, astra/exp2_6/, pipeline/, requirements/ ...), and identifying values
are replaced by placeholders such as <LAB>, <outputs> or <bucket>. This script:
  1. reads config.env (copy config.example.env and edit it) and checks every value;
  2. copies the scripts into ~/wsp/puppy-dataset in the research layout, replacing every placeholder by its value
     (text files only; the release itself is never changed);
  3. creates the lab folders (LAB_DIR/runs, logs, codex_home, home) and the outputs folders (astra/, astra_private/);
  4. checks the result: no placeholder left, and every script path named in the code exists in the workspace
     (paths that are made at run time or downloaded are listed separately);
  5. with --venvs: creates the three Mac Python environments in ~/.venvs (wsp-exp0, wsp-enc, wsp-fig).
Run it again after editing config.env: it rewrites the copied scripts and leaves everything else (runs, outputs) alone.

Usage: python3 setup_workspace.py [--config config.env] [--venvs] [--check-only]
Standard library only; Python 3.9 or newer.
"""
import argparse, os, re, shutil, stat, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "wsp")                      # fixed: code/pipeline/*.py assume ~/wsp/puppy-dataset
PD = os.path.join(WORK, "puppy-dataset")
MARK = os.path.join(WORK, ".wsp_workspace")           # marks a workspace made by this script (never overwrite anything else)

# release path (prefix) -> workspace path, relative to ~/wsp/puppy-dataset; first match wins
LAYOUT = [
    ("code/harness/converse.py", "astra/converse/converse.py"), ("code/harness/report.py", "astra/converse/report.py"),
    ("code/harness/tests/", "astra/converse/tests/"),
    ("code/harness/preflight.py", "astra/preflight.py"), ("code/harness/lora_io.py", "astra/lora_io.py"),
    ("code/harness/", "astra/exp0/"),                 # session_audit.py, score.py, leak_test.sh, leak_test_questions.md
    ("code/sandbox/", "astra/sandbox/"),
    ("code/experiments/exp0/", "astra/exp0/"), ("code/experiments/exp1/", "astra/exp1/"),
    ("code/experiments/exp2_7/", "astra/exp2_6/"), ("code/experiments/content/", "astra/content/"),
    ("code/experiments/damage_and_scaled/", "astra/arith/"), ("code/experiments/trigger_word/", "astra/trigger/"),
    ("code/experiments/public_lora/", "astra/public/"), ("code/experiments/forensics/", "astra/forensics/"),
    ("code/experiments/merge/", "astra/merge/"), ("code/experiments/layer_map/", "astra/layermap/"),
    ("code/experiments/analysis/", "astra/analysis/"),
    ("code/detectors/", "analysis/"), ("code/analysis/", "analysis/"),
    ("code/training/", "training/"), ("code/pipeline/", "pipeline/"),
    ("code/setup/a100.lock.txt", "requirements/a100.lock.txt"), ("code/setup/l4.lock.txt", "requirements/l4.lock.txt"),
    ("code/setup/mac_", "requirements/mac_"), ("code/setup/", ""),
    ("puppy_generator/README.md", None),              # the generator's files sit at the top of puppy-dataset/
    ("puppy_generator/", ""),
    ("requirements-mac.txt", "requirements/mac_harness.lock.txt"),
]
SOURCES = ["code/harness", "code/sandbox", "code/experiments", "code/detectors", "code/analysis", "code/training",
           "code/pipeline", "code/setup", "puppy_generator", "requirements-mac.txt"]   # code/figures and code/site run in the release itself

KEYS = {  # config key -> (placeholder, kind)
    "LAB_DIR": ("<LAB>", "abspath"), "OUTPUTS_DIRNAME": ("<outputs-dir>", "name"), "BUCKET": ("<bucket>", "bucket"),
    "SANDBOX_VM": ("<vm-name>", "name"), "GPU_VM": ("<gpu-vm>", "name"), "RESEARCH_REPO": ("<research-repo>", "repo"),
    "USER_NAME": ("<user>", "word"), "PI_NAME": ("<pi-name>", "word"), "ORG_NAME": ("<org>", "word"),
    "GCP_PROJECT": ("<project>", "word"), "IDENTIFYING_WORD_1": ("<internal-dataset-1>", "word"),
    "IDENTIFYING_WORD_2": ("<internal-dataset-2>", "word"),
}
KINDS = {
    "abspath": (re.compile(r"/[A-Za-z0-9._/-]+"), "an absolute path of letters, digits, . _ - /"),
    "name": (re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*"), "letters, digits, . _ -"),
    "bucket": (re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]"), "a bucket name only (lowercase, no gs prefix)"),
    "repo": (re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+"), "owner/name"),
    "word": (re.compile(r"[a-z0-9][a-z0-9._-]{2,}"), "lowercase letters, digits, . _ -, at least 3 characters"),
}
TEXT_EXT = (".py", ".sh", ".txt", ".md", ".json", ".patch", ".jsonl", ".toml", ".cfg", "")
# file paths named in the code: from the puppy-dataset root, and relative to a script ($HERE/x, {HERE}/x, $A/x, ../x)
CODE_REF = re.compile(r"(?<![\w-])((?:analysis|pipeline|training|requirements|astra)/[A-Za-z0-9_./-]*[A-Za-z0-9_-]\.(?:py|sh|patch|lock\.txt))\b")
REL_REF = re.compile(r'(?:\$\{?(HERE|A)\}?|\{(HERE|A)\}|(\.\.))/([A-Za-z0-9_./-]+\.(?:py|sh|txt|md|json))'
                     r'|os\.path\.join\((HERE|A)\s*,\s*"([^"]+\.(?:py|sh|txt|md|json))"')
# named paths that are not files of this release, with the reason
NOT_SHIPPED = {}
MADE_AT_RUN_TIME = {"sandbox_ip.txt": "written by astra/sandbox/create_sandbox_vm.sh when the sandbox machine is made"}


def die(msg): sys.exit(f"setup_workspace: {msg}")


def read_config(path):
    if not os.path.exists(path): die(f"{path} not found. Copy config.example.env to config.env and edit it.")
    vals = {}
    for n, line in enumerate(open(path, encoding="utf8"), 1):
        line = line.strip()
        if not line or line.startswith("#"): continue
        if "=" not in line: die(f"{path}:{n}: expected KEY=value")
        k, v = (x.strip() for x in line.split("=", 1))
        if k not in KEYS: die(f"{path}:{n}: unknown key {k}")
        vals[k] = v
    missing = [k for k in KEYS if not vals.get(k)]
    if missing: die(f"missing or empty in {path}: {', '.join(missing)} (an empty identifying word would match every text)")
    for k, v in vals.items():
        rx, what = KINDS[KEYS[k][1]]
        if not rx.fullmatch(v): die(f"{k}={v!r}: must be {what} (no spaces or quotes: values are written into Python and shell code)")
    lab = os.path.normpath(vals["LAB_DIR"])
    if lab == HOME or lab.startswith(HOME + os.sep): die(f"LAB_DIR={lab} is inside your home folder; the preflight refuses run folders there")
    words = [vals[k] for k in KEYS if KEYS[k][1] == "word"]
    if len(set(words)) != len(words): die("the identifying words must be different from each other")
    return vals


def placeholders(vals):
    lab = os.path.normpath(vals["LAB_DIR"]); out = os.path.join(HOME, vals["OUTPUTS_DIRNAME"])
    m = {KEYS[k][0]: v for k, v in vals.items()}
    m.update({"<LAB>": lab, "<outputs>": out, "<repo>": WORK, "<venv>": os.path.join(HOME, ".venvs"),
              "<shared>": os.path.dirname(lab), "<home-path>": HOME.lower(), "<old-clone>": os.path.join(HOME, "puppy-dataset")})
    return dict(sorted(m.items(), key=lambda kv: -len(kv[0])))   # longest first: <outputs-dir> before <outputs>


def target(rel):
    for src, dst in LAYOUT:
        if rel == src or (src.endswith(("/", "_")) and rel.startswith(src)):
            return None if dst is None else os.path.join(PD, dst + rel[len(src):] if src.endswith(("/", "_")) else dst)
    die(f"no layout rule for {rel}")


def release_files():
    for s in SOURCES:
        p = os.path.join(HERE, s)
        if os.path.isfile(p): yield s; continue
        for d, dirs, fs in os.walk(p):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in fs:
                if f != ".DS_Store": yield os.path.relpath(os.path.join(d, f), HERE)


def is_text(path):
    raw = open(path, "rb").read(8192)
    return b"\0" not in raw and os.path.splitext(path)[1] in TEXT_EXT


def build(m):
    if os.path.exists(WORK) and not os.path.exists(MARK):
        die(f"{WORK} exists and was not made by this script; move it away first (nothing was changed)")
    os.makedirs(PD, exist_ok=True); open(MARK, "w").write("made by setup_workspace.py; safe to rebuild\n")
    n = 0
    for rel in release_files():
        dst = target(rel)
        if dst is None: continue
        src = os.path.join(HERE, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if is_text(src):
            t = open(src, encoding="utf8").read()
            for k, v in m.items(): t = t.replace(k, v)
            open(dst, "w", encoding="utf8").write(t)
        else: shutil.copyfile(src, dst)
        mode = os.stat(src).st_mode
        if mode & stat.S_IXUSR or rel.endswith(".sh"): os.chmod(dst, 0o755)
        n += 1
    lab, out = m["<LAB>"], m["<outputs>"]
    for d in (f"{lab}/runs", f"{lab}/logs", f"{lab}/codex_home", f"{lab}/home", f"{out}/astra", f"{out}/astra_private"):
        os.makedirs(d, exist_ok=True)
    return n


def check(m):
    left, refs = [], set()
    tokens = re.compile("|".join(re.escape(k) for k in m))
    for d, dirs, fs in os.walk(PD):
        dirs[:] = [x for x in dirs if x not in ("runs", "__pycache__")]
        for f in fs:
            p = os.path.join(d, f)
            if not is_text(p): continue
            t = open(p, encoding="utf8", errors="replace").read()
            for x in tokens.finditer(t): left.append(f"{os.path.relpath(p, PD)}: {x.group(0)}")
            if not p.endswith((".py", ".sh")): continue
            for x in CODE_REF.finditer(t): refs.add(os.path.join(PD, x.group(1)))
            for x in REL_REF.finditer(t):
                var, rel = x.group(1) or x.group(2) or x.group(3) or x.group(5), x.group(4) or x.group(6)
                base = os.path.dirname(d) if var == "A" else d                        # A="$HERE/.." in the run scripts
                refs.add(os.path.normpath(os.path.join(base, ("../" if var == ".." else "") + rel)))
    known = lambda r: os.path.relpath(r, PD) in NOT_SHIPPED or os.path.basename(r) in MADE_AT_RUN_TIME
    missing = sorted(os.path.relpath(r, PD) for r in refs if not os.path.exists(r) and not known(r))
    named = sorted(os.path.relpath(r, PD) for r in refs if not os.path.exists(r) and known(r))
    return left, missing, named, len(refs)


def venvs():
    for name, py, req in (("wsp-exp0", "3.12", "requirements-mac.txt"), ("wsp-enc", "3.13", "code/setup/mac_words.lock.txt"),
                          ("wsp-fig", "3.12", "code/setup/mac_figures.lock.txt")):
        v = os.path.join(HOME, ".venvs", name)
        if os.path.exists(v): print(f"  {v} exists, left as it is"); continue
        exe = shutil.which(f"python{py}")
        if not exe: die(f"python{py} not found on PATH (needed for ~/.venvs/{name}); install it, then run again with --venvs")
        subprocess.run([exe, "-m", "venv", v], check=True)
        subprocess.run([f"{v}/bin/pip", "install", "-q", "-r", os.path.join(HERE, req)], check=True)
        print(f"  {v}: created from {req}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=os.path.join(HERE, "config.env")); ap.add_argument("--venvs", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="only check an existing workspace")
    a = ap.parse_args()
    m = placeholders(read_config(a.config))
    if not a.check_only: print(f"workspace {PD}: {build(m)} files written, placeholders filled")
    left, missing, named, nrefs = check(m)
    for x in left: print("PLACEHOLDER LEFT:", x)
    for x in missing: print("MISSING FILE:", x)
    for x in named: print(f"not a release file: {x} ({NOT_SHIPPED.get(x) or MADE_AT_RUN_TIME[os.path.basename(x)]})")
    print(f"check: {nrefs} file paths named in the code, {nrefs - len(missing) - len(named)} present, {len(named)} made at "
          f"run time, {len(missing)} missing; {len(left)} placeholders left")
    if a.venvs: venvs()
    if left or missing: sys.exit(1)
    print("OK. Lab:", m["<LAB>"], "| outputs:", m["<outputs>"], "| next steps: REPRODUCE.md")
