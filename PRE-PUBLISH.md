# PRE-PUBLISH checklist

**Nothing in this repository is public.** It lives in a **private** repository on the author's personal GitHub
account, and the artifacts sit in a private bucket folder (see [ARTIFACTS.md](ARTIFACTS.md)). Every item below must be
done, and ticked, before anything is made public: a public repository, a Hugging Face upload, a blog post, or a shared
link.

## 1. Approvals (blocking)
- [ ] **Employer approval, in writing,** for publishing the blog, the code, the data, the LoRAs and the logs. Keep the
      written approval. Nothing goes public before it.
- [ ] **Model provider's terms for the transcripts and logs.** `data/transcripts/` (81 conversations) and the dataset's
      `logs/` hold GPT-6 Astra outputs, and the logs also hold Codex's context items. Check that publishing them is
      allowed. If it is not, remove them and publish only quoted excerpts in the blog. Each transcript carries a banner
      until this is checked.

## 2. Content
- [x] **Sanitization audit** on the final tree, its history and every file of the bucket release folder: no names
      other than the author's byline, no employer, internal bucket or project IDs, emails, usernames, IPs, machine
      names, keys, local paths or session IDs, no third-party franchise references, and no embedded metadata in images,
      videos or weight files. Result in the release report (2026-11-24). **Re-run it after any change.**
- [ ] **Remove the "DRAFT" status line** from `README.md`, set the publication date, and rebuild `index.html`
      (`python code/site/build_site.py`).
- [x] **Every link resolves** (link check 2026-11-24: relative links, in-page anchors, external pages, Hugging Face paths).
      Re-run it after any change.
- [x] **The positive control** (a LoRA trained with detail-naming captions) is listed as future work, deliberately.

## 3. Licenses
- [x] License files present: `LICENSE` (MIT, code), `LICENSE-TEXT` (CC BY 4.0, text, figures, data write-ups),
      `puppy_generator/COPYING` (GPL-3.0-or-later).
- [x] Third-party material linked, not copied, as listed in `LICENSES.md` (Wan2.1, finetrainers, the original authors'
      logs, wordfreq, the public Flat Color LoRA).
- [x] **Licenses decided (2026-11-24):** Apache-2.0 for the LoRA weights and test adapters, CC BY 4.0 for the dataset;
      both cards in `data/huggingface/` say so.

## 4. Hugging Face (personal account `efratT`, not an employer account)
- [x] **Uploaded as private repositories (2026-11-24):**
  [efratT/wsp-visual-loras](https://huggingface.co/efratT/wsp-visual-loras) (model) and
  [efratT/wsp-visual-data](https://huggingface.co/datasets/efratT/wsp-visual-data) (dataset).
- [x] **Verified:** every file's path, size and sha256 against `MANIFEST.tsv`.
- [x] **Links:** `README.md` and `ARTIFACTS.md` point to the real Hugging Face URLs.
- [ ] **Before making them public:** re-run the audit on both cards, and make them public only after the blog is
  public (step 5).
- **To update a file later:** change it in the staging folder, re-run the audit, then
  `huggingface-cli upload efratT/<repo> <local folder> . --repo-type model|dataset`, and verify again.

## 5. Making the GitHub repository public
1. **Publish from a fresh, single-commit history.** The private repository already has one (the release commit); if
   more commits are added, squash them again into a new orphan branch, so no draft history is published.
2. Check the commit identity: author "Efrat Taig" with the GitHub noreply address only.
3. Re-run the sanitization audit on the tree and the history.
4. Switch the repository to public in the GitHub settings, and enable GitHub Pages from the root of `main` for
   `index.html`.
5. Then make the two Hugging Face repositories public, and share the blog link.
