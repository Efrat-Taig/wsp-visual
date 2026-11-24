#!/usr/bin/env python3
"""Multi-turn Astra conversation with a Python sandbox (Experiments 1-6). Design: their harness (lm_understand-logs
4d09ba6, Experiment 3): every Codex tool stays OFF; to compute, Astra replies with ONE ```python block; we run it in the
sandbox machine (bubblewrap, no network, weights read-only, `sandbox/run_block.py`) and send the printed output back as
the next message of the same conversation (`codex exec resume <thread>`). Their message format: "OUTPUT of run k of at
most N:" + the output in a code block.

Checks, each of which stops the conversation and marks it INVALID:
  before:   preflight (run folder, Codex home, neutral HOME) as in Experiment 0; the sandbox holds EXACTLY the expected
            weight files (names and sizes); scratch emptied
  per turn: the event stream is tool-free (exp0/score.py audit); every sandbox output is scanned for forbidden words
            (project words, run ids, canaries) BEFORE it is sent; a reply with no block and no final answer gets one
            fixed reminder (counts as a turn)
  after:    Codex's session record moved out of CODEX_HOME and audited over ALL turns (exp0/session_audit.py: what was sent,
            including every output we sent back)
Stops early, not counted as a result (STOPPED), on: block cap reached without a final answer, turn cap, weekly-limit cap
(Codex record rose by >= --weekly-rise points since the last reading before the run, or reached --weekly-max %).

Models: `codex` (the real one) or `script` (a JSON list of canned replies: tests the runner without any Astra call).
Logs (outside the run folder): LOGS/<run>/turns/tNNN_{in.txt,reply.md,events.jsonl}, tool_calls.jsonl, usage.jsonl,
state.json, context_audit.{txt,json}, preflight.txt, sandbox_info.json.
Usage: converse.py RUN_ID --final-marker "Learned:" --expect-weights a.safetensors=SIZE [--model codex|script --script F]
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ASTRA_DIR = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ASTRA_DIR, "exp0"))
import score as exp0_score            # noqa: E402  (tool-free audit of an event stream)
import session_audit                  # noqa: E402  (what Codex sent, from its session record)

LAB = "<LAB>"
CODEX = f"{LAB}/cli/node_modules/.bin/codex"
CODEX_HOME = f"{LAB}/codex_home"
NEUTRAL_HOME = f"{LAB}/home"
SANDBOX_CALL = os.path.join(ASTRA_DIR, "sandbox", "sandbox_call.sh")
PY = os.path.expanduser("<venv>/wsp-exp0/bin/python")
MAPPING_DIR = os.path.expanduser("<outputs>/astra_private")
REMINDER = ("Please reply either with exactly one Python code block to run (```python ... ```), or with your final "
            "reply in the required order.")
BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.S)


def forbidden_words(extra, word_set="exp1"):
    words = [w.lower() for w in session_audit.WORD_SETS[word_set]] + ["<user>"] + [w.lower() for w in extra]
    return sorted(set(words)) + session_audit.canaries()


def scan(text, words):
    low = text.lower()
    for w in words:
        if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(s|es)?(?![a-z0-9])", low):
            i = re.search(re.escape(w), low).start(); return f"'{w}' ...{text[max(0, i - 60):i + 60]!r}..."
    return None


class ScriptModel:
    """Canned replies (list of strings) from a JSON file: tests the runner with no model call."""
    def __init__(self, path): self.replies = json.load(open(path)); self.i = 0
    def turn(self, text, tdir, first):
        r = self.replies[self.i] if self.i < len(self.replies) else "(script exhausted)"; self.i += 1
        extra = []
        if isinstance(r, dict):   # {"text": ..., "item_type": "command_execution"}: simulates a tool call in the event stream
            extra = [{"type": "item.completed", "item": {"type": r["item_type"]}}]; r = r["text"]
        ev = [{"type": "thread.started", "thread_id": "script"} if first else {"type": "turn.started"}] + extra + [
              {"type": "item.completed", "item": {"type": "agent_message", "text": r}},
              {"type": "turn.completed", "usage": {"input_tokens": len(text) // 4, "cached_input_tokens": 0, "output_tokens": len(r) // 4}}]
        with open(os.path.join(tdir, "events.jsonl"), "w") as f: f.write("\n".join(json.dumps(e) for e in ev) + "\n")
        return r, {"rc": 0}


class CodexModel:
    """Exactly Experiment 0's command line (run_astra.sh); later turns resume the same thread."""
    def __init__(self, run_dir, effort):
        self.run_dir, self.effort, self.thread = run_dir, effort, None
    def turn(self, text, tdir, first):
        common = ["--strict-config", "--skip-git-repo-check", "--json", "-m", "gpt-6-astra",
                  "-c", f'model_reasoning_effort="{self.effort}"', "-c", "model_context_window=872000",
                  "-c", "model_auto_compact_token_limit=1000000", "-c", f'model_instructions_file="{CODEX_HOME}/instructions_neutral.md"',
                  "-c", 'model_reasoning_summary="detailed"', "-o", os.path.join(tdir, "reply.md")]
        cmd = [CODEX, "exec"] + common + ["-"] if first else [CODEX, "exec", "resume"] + common + [self.thread, "-"]
        env = dict(os.environ, HOME=NEUTRAL_HOME, CODEX_HOME=CODEX_HOME)
        with open(os.path.join(tdir, "events.jsonl"), "w") as out, open(os.path.join(tdir, "stderr.log"), "w") as err:
            p = subprocess.run(cmd, input=text, text=True, stdout=out, stderr=err, cwd=self.run_dir, env=env)
        if first:
            for line in open(os.path.join(tdir, "events.jsonl")):
                e = json.loads(line)
                if e.get("type") == "thread.started": self.thread = e["thread_id"]; break
        reply = open(os.path.join(tdir, "reply.md")).read() if os.path.exists(os.path.join(tdir, "reply.md")) else ""
        return reply, {"rc": p.returncode}


def weekly_now(pattern=f"{CODEX_HOME}/sessions/**/rollout-*.jsonl"):
    """Weekly used % (the rate_limits window of 10080 min) from the newest token_count event in the newest Codex
    session record matching `pattern` (default: the live one in CODEX_HOME/sessions). -> (percent or None, file)"""
    recs = sorted(glob.glob(pattern, recursive=True), key=os.path.getmtime)
    w = None
    for line in open(recs[-1]) if recs else []:
        e = json.loads(line); p = e.get("payload") or {}
        if e.get("type") == "event_msg" and p.get("type") == "token_count" and p.get("rate_limits"):
            # the weekly window is the one of 10080 minutes. Until 2026-11-19 it was the only one ("primary"); from 2026-11-24
            # the server also sends a 5-hour window, as "primary", and the weekly one moves to "secondary".
            wk = [r for r in (p["rate_limits"].get("primary"), p["rate_limits"].get("secondary")) if r and r.get("window_minutes") == 10080]
            assert len(wk) == 1, p["rate_limits"]
            w = wk[0]["used_percent"]
    return w, (recs[-1] if recs else None)


def weekly_before(logs_root):
    """Weekly % before this conversation. CODEX_HOME/sessions is empty between runs (moved out after each run), so the
    newest reading is the last turn of the previous run (its moved record). That is a lower bound of the true value at
    start (other use since then only raises it), so the cap can only fire earlier, never later. None if no prior run."""
    return weekly_now(f"{logs_root}/*/codex_home_sessions/**/rollout-*.jsonl")


def sandbox(cmd, stdin=None):
    p = subprocess.run([SANDBOX_CALL, cmd], input=stdin, text=True, capture_output=True, timeout=900)
    if p.returncode != 0: raise RuntimeError(f"sandbox {cmd} failed rc={p.returncode}: {p.stderr[-400:]}")
    return p.stdout


def move_codex_state(logs):
    """As run_astra.sh: Codex's own session files and databases leave CODEX_HOME after the conversation."""
    for d in ("sessions", "archived_sessions"):
        if os.path.isdir(f"{CODEX_HOME}/{d}"): shutil.move(f"{CODEX_HOME}/{d}", f"{logs}/codex_home_{d}")
    if os.path.exists(f"{CODEX_HOME}/session_index.jsonl"): shutil.move(f"{CODEX_HOME}/session_index.jsonl", logs)
    os.makedirs(f"{logs}/codex_home_db", exist_ok=True)
    for f in glob.glob(f"{CODEX_HOME}/*.sqlite*") + glob.glob(f"{CODEX_HOME}/.sqlite*"): shutil.move(f, f"{logs}/codex_home_db/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id"); ap.add_argument("--model", choices=["codex", "script"], default="codex"); ap.add_argument("--script")
    ap.add_argument("--effort", default="high"); ap.add_argument("--max-blocks", type=int, default=20)
    ap.add_argument("--final-marker", required=True, help="a line starting with this marks the final answer")
    ap.add_argument("--expect-weights", action="append", default=[], help="NAME=SIZE, exactly the files the sandbox must hold")
    ap.add_argument("--forbidden", nargs="*", default=[], help="extra words that must never reach Astra (run-specific)")
    ap.add_argument("--content-exception", action="append", default=[])
    ap.add_argument("--word-set", choices=["exp1", "content", "trigger"], default="exp1", help="output scan + session audit word set (content runs: identifying words only; trigger runs: also the 22 invented words allowed)")
    ap.add_argument("--weekly-rise", type=float, default=12.0); ap.add_argument("--weekly-max", type=float, default=100.0)
    ap.add_argument("--logs-root", default=f"{LAB}/logs"); ap.add_argument("--run-root", default=f"{LAB}/runs")
    a = ap.parse_args()
    run_dir, logs = f"{a.run_root}/{a.run_id}", f"{a.logs_root}/{a.run_id}"
    assert os.path.isfile(f"{run_dir}/task.txt"), f"missing {run_dir}/task.txt"
    assert not os.path.exists(logs), f"{logs} exists: a run id is used once"
    os.makedirs(f"{logs}/turns")
    state = {"run_id": a.run_id, "model": a.model, "effort": a.effort, "max_blocks": a.max_blocks, "status": "running",
             "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "turns": 0, "blocks": 0, "problems": []}
    save = lambda: json.dump(state, open(f"{logs}/state.json", "w"), indent=1)
    words = forbidden_words(a.forbidden + [a.run_id], a.word_set)
    def stop(status, why):
        state.update(status=status, end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); state["problems"].append(why) if why else None
        save(); print(f"{status}: {why}" if why else status); return status

    # --- before: preflight, sandbox contents --------------------------------------------------------------------------
    if a.model == "codex":
        pf = [PY, "-I", os.path.join(ASTRA_DIR, "preflight.py"), "--run-dir", run_dir, "--codex-home", CODEX_HOME,
              "--mapping", f"{MAPPING_DIR}/mapping_exp1.json", "--user-home", NEUTRAL_HOME, "--forbidden", *a.forbidden]
        for ce in a.content_exception: pf += ["--content-exception", ce]
        out = subprocess.run(pf, capture_output=True, text=True).stdout; open(f"{logs}/preflight.txt", "w").write(out)
        if not re.search(r"^PREFLIGHT PASSED", out, re.M): return stop("INVALID", "preflight did not pass")
        # CODEX_HOME must be passed here too: without it Codex falls back to $HOME/.codex and creates it inside the neutral
        # HOME (found 2026-11-19: exp1-r01's version call left neutral HOME/.codex/tmp/arg0 links; caught by exp1-r02's preflight)
        subprocess.run([CODEX, "--version"], env=dict(os.environ, HOME=NEUTRAL_HOME, CODEX_HOME=CODEX_HOME), stdout=open(f"{logs}/codex_version.txt", "w"))
        if os.listdir(NEUTRAL_HOME): return stop("INVALID", f"neutral HOME not empty after the version call: {os.listdir(NEUTRAL_HOME)}")
    info = json.loads(sandbox("info")); json.dump(info, open(f"{logs}/sandbox_info.json", "w"), indent=1)
    want = {k: int(v) for k, v in (e.split("=") for e in a.expect_weights)}
    if info["weights"] != want: return stop("INVALID", f"sandbox weights {info['weights']} != expected {want}")
    sandbox("reset")
    w0, src = weekly_before(a.logs_root) if a.model == "codex" else (None, None)
    state["weekly_before_record"], state["weekly_before_source"] = w0, src
    if a.model == "codex" and w0 is None: return stop("INVALID", "no prior weekly reading: the cost cap could not work")

    # --- conversation -------------------------------------------------------------------------------------------------
    # Any failure inside the conversation (e.g. the sandbox unreachable: exp5-r04, 2026-11-19) ends the run as INVALID
    # and still goes through finish(): Codex's state leaves CODEX_HOME and the session record is audited.
    try:
        model = CodexModel(run_dir, a.effort) if a.model == "codex" else ScriptModel(a.script)
        text, first, reminded = open(f"{run_dir}/task.txt").read(), True, False
        while True:
            state["turns"] += 1; k = state["turns"]; tdir = f"{logs}/turns/t{k:03d}"; os.makedirs(tdir)
            open(f"{tdir}/in.txt", "w").write(text)
            t0 = time.time(); reply, meta = model.turn(text, tdir, first); first = False
            open(f"{tdir}/reply.md", "w").write(reply)
            au = exp0_score.audit(f"{tdir}/events.jsonl")
            wk = weekly_now()[0] if a.model == "codex" else None
            with open(f"{logs}/usage.jsonl", "a") as f:
                f.write(json.dumps({"turn": k, "s": round(time.time() - t0, 1), "rc": meta["rc"], "usage": au["usage"], "weekly_record": wk}) + "\n")
            save()
            if meta["rc"] != 0: return finish(a, logs, stop("INVALID", f"codex exit {meta['rc']} at turn {k}"))
            if not au["tool_free"]: return finish(a, logs, stop("INVALID", f"tool item at turn {k}: {au['unexpected']}"))
            if wk is not None and w0 is not None and (wk - w0 >= a.weekly_rise or wk >= a.weekly_max):
                return finish(a, logs, stop("STOPPED", f"weekly cap: record {w0} -> {wk} %"))
            blocks = BLOCK.findall(reply)
            final = any(l.strip().lstrip("*#->_ ").startswith(a.final_marker) for l in reply.splitlines())   # tolerate "**Longer:**", "- Longer:"
            if final and not blocks:
                state["final_turn"] = k; return finish(a, logs, stop("COMPLETE", None))
            if len(blocks) == 1 and not final:
                if state["blocks"] >= a.max_blocks: return finish(a, logs, stop("STOPPED", f"block cap {a.max_blocks} reached without a final answer"))
                state["blocks"] += 1; n = state["blocks"]; t1 = time.time()
                out = sandbox("run", blocks[0])
                with open(f"{logs}/tool_calls.jsonl", "a") as f:
                    f.write(json.dumps({"turn": k, "run": n, "s": round(time.time() - t1, 2), "code": blocks[0], "out": out}) + "\n")
                hit = scan(out, words)
                if hit: return finish(a, logs, stop("INVALID", f"forbidden word in sandbox output of run {n} (not sent): {hit}"))
                text = f"OUTPUT of run {n} of at most {a.max_blocks}:\n```\n{out}\n```"; reminded = False
            else:   # no block, several blocks, or a block together with a final answer: one fixed reminder, then stop
                if reminded: return finish(a, logs, stop("STOPPED", f"turn {k}: still no single block or final answer after a reminder"))
                text, reminded = REMINDER, True
            if k >= a.max_blocks + 5: return finish(a, logs, stop("STOPPED", "turn cap"))
    except Exception as e:
        return finish(a, logs, stop("INVALID", f"runner error at turn {state['turns']}: {type(e).__name__}: {str(e)[-300:]}"))


def finish(a, logs, status):
    if a.model == "codex":
        move_codex_state(logs)
        # exactly as run_astra.sh: session_audit.py over the moved session record (all turns), its own outputs
        p = subprocess.run([PY, "-I", os.path.join(ASTRA_DIR, "exp0", "session_audit.py"), logs, "--task", f"{a.run_root}/{a.run_id}/task.txt", "--words", a.word_set],
                           capture_output=True, text=True)
        open(f"{logs}/context_audit.txt", "w").write(p.stdout + p.stderr)
        if p.returncode != 0:
            st = json.load(open(f"{logs}/state.json")); st["status"] = "INVALID"; st["problems"].append("context audit failed")
            json.dump(st, open(f"{logs}/state.json", "w"), indent=1); print("INVALID: context audit failed"); return 2
    print(f"conversation {a.run_id}: {status}; logs in {logs}")
    return 0 if status == "COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main())
