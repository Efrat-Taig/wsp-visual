#!/usr/bin/env python3
"""Build the blog page from README.md (README.md stays the single source).

  python code/site/build_site.py                     -> index.html at the repo root (GitHub Pages; figures and repo files
                                                         linked relatively)
  python code/site/build_site.py --embed --out F     -> one self-contained HTML file: figures embedded as base64, links to
                                                         repo files linked to the GitHub repository
Requires: markdown (pip install markdown). Our own layout and CSS (MIT, like the rest of code/).
"""
import argparse, base64, html, os, re
import markdown

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_URL = "https://github.com/Efrat-Taig/wsp-visual"   # links of the self-contained copy (--embed)
ap = argparse.ArgumentParser(); ap.add_argument("--embed", action="store_true"); ap.add_argument("--out", default=os.path.join(ROOT, "index.html"))
a = ap.parse_args()
src = open(os.path.join(ROOT, "README.md"), encoding="utf8").read()

# --- title block: title, subtitle, authors, date are lifted out of the markdown and laid out as a centered header ------
m = re.match(r"# (.+?)\n\n\*(.+?)\*\n\n### Authors\n(.+?)\n\n### Published\n(.+?)\n\n---\n", src, re.S)
title, subtitle, authors, published = (x.strip() for x in m.groups()); body_md = src[m.end():]
# GitHub nests lists at 2-space indents; Python-Markdown needs 4. Double leading indentation outside code fences.
lines, fence = [], False
for ln in body_md.split("\n"):
    if ln.lstrip().startswith("```"): fence = not fence
    if not fence and ln.startswith("  "):
        k = len(ln) - len(ln.lstrip(" ")); ln = " " * (2 * k) + ln.lstrip(" ")
    lines.append(ln)
def gh_slug(value, separator="-"):
    """GitHub's heading anchors: lowercase, punctuation dropped (hyphens and underscores kept), spaces -> hyphens."""
    return re.sub(r"[^\w\- ]", "", value.strip().lower()).replace(" ", "-")


body = markdown.markdown("\n".join(lines), extensions=["tables", "fenced_code", "sane_lists", "md_in_html", "toc"],
                         extension_configs={"toc": {"slugify": gh_slug}})

# --- semantic classes on top of plain markdown output ------------------------------------------------------------------
body = re.sub(r"<p><strong>(Figure \d+:)</strong>", r'<p class="caption"><strong>\1</strong>', body)                       # captions
body = re.sub(r"<p><em>(Relation to the original:.*?)</em></p>", r'<p class="relation">\1</p>', body, flags=re.S)          # relation notes
body = re.sub(r"<p><strong>(Experiment \d+|Experiments \d+.\d+|Content questions \(word route\))</strong></p>", r'<p class="kicker">\1</p>', body)
def boxed(b, label):
    """Wrap '<p><strong>label</strong></p>' and the whole list after it (nested lists included) in a result box."""
    mm = re.search(r"<p><strong>" + re.escape(label) + r"</strong></p>\s*<ul>", b)
    if not mm: return b
    depth, i = 0, mm.end() - 4
    for t in re.finditer(r"</?ul>", b[i:]):
        depth += 1 if t.group() == "<ul>" else -1
        if depth == 0:
            end = i + t.end(); break
    return b[:mm.start()] + f'<div class="box"><p class="boxtitle">{label}</p>' + b[mm.end() - 4:end] + "</div>" + b[end:]
body = boxed(body, "Key findings")
body = re.sub(r'<p><strong>(Results:|Cost:|Limits:|Practical takeaway:)</strong>', r'<p class="label"><strong>\1</strong>', body)
body = re.sub(r'<p align="center">(<img[^>]*>)</p>', r'<figure>\1</figure>', body)
body = re.sub(r'<table>', r'<div class="tablewrap"><table>', body); body = re.sub(r'</table>', r'</table></div>', body)

n = {"img": 0, "link": 0}
if a.embed:
    def embed(mm):
        p = os.path.join(ROOT, mm.group(2)); assert os.path.exists(p), mm.group(2); n["img"] += 1
        return f'{mm.group(1)}data:image/png;base64,{base64.b64encode(open(p, "rb").read()).decode()}"'
    body = re.sub(r'(<img[^>]*?src=")([^"]+)"', embed, body)
    def unlink(mm):   # a self-contained copy cannot resolve repo paths: point them at the GitHub repository instead
        href = mm.group(1)
        if href.startswith(("http://", "https://", "#", "mailto:")): return mm.group(0)
        path, _, frag = href.partition("#"); kind = "tree" if os.path.isdir(os.path.join(ROOT, path)) else "blob"
        n["link"] += 1; return f'<a href="{REPO_URL}/{kind}/main/{path.rstrip("/")}{"#" + frag if frag else ""}">{mm.group(2)}</a>'
    body = re.sub(r'<a href="([^"]+)">(.*?)</a>', unlink, body, flags=re.S)
body = re.sub(r'<a href="(https?://[^"]+)">', r'<a href="\1" target="_blank" rel="noopener">', body)

CSS = """
:root { --ink:#1b1f24; --muted:#5b636d; --faint:#8a929b; --rule:#e3e6ea; --bg:#ffffff; --panel:#f6f7f9; --accent:#a3342f;
        --link:#1f5fbf; --box:#f4f7fb; --boxedge:#c9d6e8; --serif: "Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
        --sans: -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; --mono: ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
@media (prefers-color-scheme: dark) { :root { --ink:#e7eaee; --muted:#a3abb4; --faint:#7d858e; --rule:#2c3138; --bg:#111418; --panel:#181c21;
        --accent:#e07a72; --link:#7fb0ff; --box:#151b24; --boxedge:#2b3a50; } figure img { background:#fff; border-radius:4px; } }
* { box-sizing:border-box; }
html { background:var(--bg); }
body { margin:0; background:var(--bg); color:var(--ink); font-family:var(--serif); font-size:19px; line-height:1.62; -webkit-font-smoothing:antialiased; }
main { max-width:760px; margin:0 auto; padding:56px 20px 96px; }
header.title { text-align:center; margin:0 0 40px; }
header.title h1 { font-family:var(--sans); font-weight:700; font-size:2.15rem; line-height:1.18; letter-spacing:-0.01em; margin:0 0 .35em; }
header.title .subtitle { font-style:italic; font-size:1.2rem; color:var(--muted); margin:0 0 1.2em; }
header.title .meta { font-family:var(--sans); font-size:.86rem; color:var(--muted); line-height:1.5; }
header.title .meta b { color:var(--ink); font-weight:600; }
header.title .draft { display:inline-block; margin-top:.8em; font-family:var(--sans); font-size:.75rem; letter-spacing:.06em; text-transform:uppercase;
                      color:var(--accent); border:1px solid currentColor; border-radius:999px; padding:.15em .8em; }
h2 { font-family:var(--sans); font-size:1.45rem; line-height:1.3; margin:2.4em 0 .7em; padding-bottom:.3em; border-bottom:1px solid var(--rule); }
h3 { font-family:var(--sans); font-size:1.12rem; line-height:1.35; margin:1.9em 0 .6em; } .kicker + h3 { margin-top:.2em; }
p { margin:.75em 0; } a { color:var(--link); text-decoration:none; } a:hover { text-decoration:underline; }
strong { font-weight:650; } hr { border:0; border-top:1px solid var(--rule); margin:2.6em 0; }
ul, ol { padding-left:1.3em; } li { margin:.25em 0; } li > ul { margin:.2em 0; }
.kicker { font-family:var(--sans); font-size:.78rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:var(--accent); margin:2.2em 0 .2em; }
.relation { font-family:var(--sans); font-size:.88rem; color:var(--muted); border-left:3px solid var(--rule); padding:.15em 0 .15em .8em; margin:.4em 0 1em; }
.label { margin-top:1.1em; }
figure { margin:1.8em -40px .4em; text-align:center; } figure img { max-width:100%; height:auto; }
.caption { font-family:var(--sans); font-size:.86rem; line-height:1.5; color:var(--muted); margin:.3em 0 1.8em; }
.caption strong { color:var(--ink); }
.box { background:var(--box); border:1px solid var(--boxedge); border-radius:8px; padding:14px 20px 12px; margin:1.4em 0; font-size:.97rem; }
.boxtitle { font-family:var(--sans); font-weight:700; font-size:.82rem; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); margin:.1em 0 .4em; }
blockquote { background:var(--box); border:1px solid var(--boxedge); border-left:4px solid var(--accent); border-radius:8px; margin:1.4em 0; padding:10px 20px; font-size:.96rem; }
blockquote p { margin:.4em 0; }
.tablewrap { overflow-x:auto; margin:1.2em 0; }
table { border-collapse:collapse; width:100%; font-family:var(--sans); font-size:.84rem; line-height:1.45; }
th, td { border-bottom:1px solid var(--rule); padding:7px 10px; text-align:left; vertical-align:top; }
thead th { border-bottom:2px solid var(--ink); font-weight:650; }
code { font-family:var(--mono); font-size:.84em; background:var(--panel); padding:.08em .35em; border-radius:4px; }
pre { background:var(--panel); padding:14px 16px; border-radius:6px; overflow-x:auto; font-size:.85rem; line-height:1.5; } pre code { background:none; padding:0; }
.repolink { border-bottom:1px dotted var(--faint); cursor:help; }
@media (max-width:820px) { figure { margin-left:0; margin-right:0; } }
@media (max-width:560px) { body { font-size:17px; } main { padding:32px 16px 72px; } header.title h1 { font-size:1.65rem; } }
"""
draft = '<div class="draft">Draft, not public</div>' if "DRAFT" in published.upper() else ""
date = re.sub(r"(?i)\(not public\)|draft,?", "", published).strip(" .,")
page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><meta name="description" content="{html.escape(subtitle)}">
<style>{CSS}</style></head>
<body><main>
<header class="title"><h1>{html.escape(title)}</h1><p class="subtitle">{html.escape(subtitle)}</p>
<div class="meta"><b>{html.escape(authors)}</b><br>{html.escape(date)}</div>{draft}</header>
{body}
</main></body></html>
"""
open(a.out, "w", encoding="utf8").write(page)
left = re.findall(r'(?:src)="(?!data:|https?://)([^"]+)"', page) if a.embed else []
print(f"wrote {a.out}: {os.path.getsize(a.out):,} bytes" + (f"; images embedded {n['img']}; repo links pointed to GitHub {n['link']}; local images left {left}" if a.embed else ""))
