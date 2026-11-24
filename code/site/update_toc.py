#!/usr/bin/env python3
"""Regenerate the table of contents of README.md between <!-- toc --> and <!-- /toc -->, with GitHub-style anchors
(the same anchors build_site.py gives the web page). Headings: ## and ###, except the title block and the TOC itself.
Usage (from the repo root): python code/site/update_toc.py"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(ROOT, "README.md")
s = open(P, encoding="utf8").read()
slug = lambda t: re.sub(r"[^\w\- ]", "", t.strip().lower()).replace(" ", "-")
plain = lambda t: re.sub(r"[*`_]", "", re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)).strip()
body = s[s.index("<!-- /toc -->"):]
items, seen, in_code = [], {}, False
for line in body.splitlines():
    if line.startswith("```"): in_code = not in_code
    m = None if in_code else re.match(r"^(#{2,3}) (.+)$", line)
    if not m or plain(m.group(2)) in ("Contents",): continue
    text = plain(m.group(2)); a = slug(text)
    if a in seen: seen[a] += 1; a = f"{a}-{seen[a]}"
    else: seen[a] = 0
    items.append(("  " if m.group(1) == "###" else "") + f"- [{text}](#{a})")
s = s[:s.index("<!-- toc -->") + len("<!-- toc -->")] + "\n" + "\n".join(items) + "\n" + body
open(P, "w", encoding="utf8").write(s)
print(len(items), "entries")
