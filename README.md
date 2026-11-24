# Weight-Space Reading Goes Visual

*No Pixels to Look At: Can an LLM Read a Video Diffusion LoRA?*

### Authors
Efrat Taig

### Published
DRAFT, 2026-11-24 (not public).

---

## Links

| | |
|---|---|
| **Web version** | [efrat-taig.github.io/wsp-visual](https://efrat-taig.github.io/wsp-visual/) (GitHub Pages; to be enabled at publication) |
| **Source repository** | [github.com/Efrat-Taig/wsp-visual](https://github.com/Efrat-Taig/wsp-visual) (private until publication) |
| **The original work** | Takehi et al., 2026: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), its [logs and networks](https://github.com/RikiyaT/lm_understand-logs) |
| **LoRAs and test adapters** | Hugging Face model repository [efratT/wsp-visual-loras](https://huggingface.co/efratT/wsp-visual-loras) (private until publication) |
| **Puppies, clips, logs** | Hugging Face dataset repository [efratT/wsp-visual-data](https://huggingface.co/datasets/efratT/wsp-visual-data) (private until publication) |
| **Reproduce** | [REPRODUCE.md](REPRODUCE.md): one config file and a setup script, versions, the exact training commands, the isolated harness and sandbox, every experiment's scripts, measured costs |
| **Every artifact** | [ARTIFACTS.md](ARTIFACTS.md): each weight file, clip set and log folder with size, sha256 and link |
| **Every conversation with Astra** | [data/transcripts/INDEX.md](data/transcripts/INDEX.md) (81 transcripts) |
| **Results map** | [Map of results](#map-of-results), below: every experiment with its evidence |
| **Cite** | [CITATION.cff](CITATION.cff) |

## Summary

In November 2026, Takehi and colleagues at MIT showed that a frontier language model can work directly in weight
space ([Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)). They used
OpenAI's GPT-6 Astra, and found it can read and even write the weights of small neural networks.

- **Reading:** handed the 24,000 numbers of a tiny diffusion model as text, it could say which shape the model draws.
  It could also name the game a policy network plays.
- **Writing:** it could repair a broken controller, and write game-playing networks from scratch.

Those networks were small, from 17 thousand to 1.5 million weights in most experiments; the smallest, the shape
experiment among them, were pasted into the prompt as text, and the larger ones were read through a Python sandbox.
We wanted to know whether the idea carries over to the kind of model practitioners actually fine-tune: **LoRAs of a
real 1.3-billion-parameter text-to-video diffusion model** (Wan2.1). The question is a practical one. Given an
undocumented LoRA, can an LLM tell **what it learned**: which subject, and which details? Is the eye colour there? The
mark on the cheek, and on the correct side?

**How we tested it.** The question is only testable if the truth is known exactly. So we built **procedurally
animated characters**, two cartoon puppies, whose every detail is known and masked pixel-exactly in every frame. We
trained LoRAs on them at several lengths and ranks, and measured what each one actually learned in its generated
videos, against what the base model draws on its own. Every experiment was pre-registered (prompt, answer key,
scoring) and put next to a fixed non-LLM **baseline**, a simple computation that answers the same question. Astra
worked with every tool off, in an isolated harness: it saw only the weights and the printed output of the Python it
asked us to run, and leak tests with planted canary words checked that nothing else reached it.

**Part 1: can it read our LoRAs?** The reproduction of the original shape experiment holds (8/8), though whether
Astra draws the shape filled or as an outline flips between identical runs. Astra is careful and honest: on a
never-trained LoRA it never invented content. It answers structural questions well once it must choose (same run?
20/20; which trained longer? 16/20), but a crossed control showed that it reads similar update sizes as equal
training: a hard pair was wrong in all six runs, even when the prompt asked it to weigh every signal. For content, it
recovers the word a LoRA is anchored to ("puppy"), as a one-line lookup does, and none of the visual details. Going
back through every transcript, Astra always used the same statistics as our simple baselines, with more care around
them.

**Part 2: where does it help?** We then asked seven questions where a simple statistic is expected to fail.
- **Clean, synthetic changes: clear wins.** It diagnosed damaged adapters 8/8 (the baseline 2/4), although the damage
  was synthetic and crude. It recognised a rescaled adapter as "the same adapter, stronger", where a size rule says
  "trained longer".
- **A better method.** It recovered the invented trigger word of both puppies, 6/6 (the baseline 2/3). Frozen as a plain
  script, after the fact, its method gets 3/3 and matches Astra on a public style LoRA. So the gain is a method anyone
  can now run without an LLM, and it still needs confirming on a character it was not chosen on.
- **Real, subtle cases: no gain.** On real failed training runs it matched a two-number rule (6/10), though it did flag
  the one pipeline bug the rule called healthy; one of our controls also partly gave away the healthy run. It never
  detected a merge of two characters, and its map of where details live is close to a guess (2-5 % confidence),
  now locked for a GPU test.

**What it means.** A video LoRA has no picture in it, so weight reading does not carry over as "looking". What can be
read is structure and, through words, the word a LoRA is anchored to, including an invented trigger word. Astra is
strongest where a change has a clean signature and weakest where the signal is subtle and real, which is the case that
matters most for auditing. The visual details were not readable here, because the training captions never named them.
Next: a LoRA trained with captions that do name the details, the locked layer-map GPU test, the trigger method on a new
character, and more public LoRAs.

**What is released** (links above): the post, the code and harness, the puppy generator, every LoRA, checkpoint and
test adapter, the clips and masks, every pre-registration, and all 81 conversations with Astra with their logs. The
Astra work used about 53 % of one week's usage limit; Part 2 needed no GPU.

**Key findings**

- **Reproduction.** Astra names the shape a tiny diffusion model draws: 8/8, including fresh networks. Whether it
  draws it filled or as an outline flips between identical runs.
- **Honest when there is nothing to find.** On a never-trained LoRA it said "nothing learned" 6/6 times, with no
  invented content.
- **Structure, but no more than a size heuristic.**
  - With a forced choice, it answered "same run?" right in 20/20 pair runs and "which trained longer?" in 16/20.
  - A crossed control showed the "same steps" answers came from similar update sizes: a hard pair was wrong 4/4.
  - No simple statistic we tried orders every pair, not even how far the LoRA's random matrix A moved from its start.
- **Content: the subject only.** Given part of the base model and a 10,000-word table, Astra recovers "puppy", like a
  one-line nearest-word baseline. It recovers no detail, and two colour guesses were wrong.
- **Practical takeaway.** From an undocumented LoRA you can recover the word it is anchored to, but not the visual
  details, when the captions never named them.
- **Part 2: where Astra helps.**
  - **Damage diagnosis:** 8/8, against the baseline's 2/4 (synthetic damage).
  - **Scaled adapter:** read as the same adapter at twice the strength, not as longer training, 2/2.
  - **Trigger word:** 6/6, against the baseline's 2/3. Its method, frozen as a script, gets 3/3 (post-hoc).
  - **Public style LoRA:** finds "anime" and "flat", as the frozen method does; misses line art and depth.
  - **Forensics on real failed runs:** 6/10, the baseline's rate; it flags the pipeline bug the baseline calls healthy.
  - **Merge of two characters:** never detected (0/2), like the baseline.
  - **Layer map:** low-confidence predictions (2-5 %), locked for a future GPU test.

<p align="center"><img src="figures/fig1_puppies.png" width="820"></p>

**Figure 1:** The two puppies. Left: rendered training-style frames, where every part has an exact mask. Right: frames
generated by Wan2.1 with each puppy's LoRA after 3,000 steps. Single frames are illustrations only; what was learned
is measured over all frames (Figure 4).

## Contents

<!-- toc -->
- [Map of results](#map-of-results)
- [Background: the ideas this post uses](#background-the-ideas-this-post-uses)
- [Why you can see the shapes in a tiny network, and why you can't in a video model](#why-you-can-see-the-shapes-in-a-tiny-network-and-why-you-cant-in-a-video-model)
- [Relation to the original work](#relation-to-the-original-work)
- [Related work](#related-work)
- [The setup](#the-setup)
  - [Animated characters with known details](#animated-characters-with-known-details)
  - [LoRAs](#loras)
  - [Measuring what was learned](#measuring-what-was-learned)
  - [Asking Astra, safely](#asking-astra-safely)
- [Part 1: reproduction and the LoRA study](#part-1-reproduction-and-the-lora-study)
- [Experiment 0: reproducing the shape experiment](#experiment-0-reproducing-the-shape-experiment)
  - [Can Astra tell which shape a tiny diffusion model draws?](#can-astra-tell-which-shape-a-tiny-diffusion-model-draws)
- [Can Astra tell whether a LoRA learned anything?](#can-astra-tell-whether-a-lora-learned-anything)
  - [Experiment 1: a never-trained control](#experiment-1-a-never-trained-control)
  - [Experiment 2: an open read of a real LoRA](#experiment-2-an-open-read-of-a-real-lora)
- [Can Astra tell how two LoRAs relate?](#can-astra-tell-how-two-loras-relate)
  - [Experiments 3-6: which checkpoint trained longer? Same run? Same videos?](#experiments-3-6-which-checkpoint-trained-longer-same-run-same-videos)
  - [Experiment 7: was "same steps" read from the weights, or from similar sizes?](#experiment-7-was-same-steps-read-from-the-weights-or-from-similar-sizes)
  - [After Experiment 7: is there a better clock? Checking how far A moved](#after-experiment-7-is-there-a-better-clock-checking-how-far-a-moved)
- [Can Astra tell what a LoRA learned?](#can-astra-tell-what-a-lora-learned)
  - [The word route: which details did the LoRA learn?](#the-word-route-which-details-did-the-lora-learn)
- [What did Astra actually compute?](#what-did-astra-actually-compute)
- [What Part 1 shows](#what-part-1-shows)
- [Part 2: where Astra helps](#part-2-where-astra-helps)
  - [Damage diagnosis: is anything wrong with this adapter?](#damage-diagnosis-is-anything-wrong-with-this-adapter)
  - [A scaled adapter: trained longer, or just stronger?](#a-scaled-adapter-trained-longer-or-just-stronger)
  - [Which invented word was the LoRA trained on?](#which-invented-word-was-the-lora-trained-on)
  - [A public LoRA we did not train: can Astra say what it teaches?](#a-public-lora-we-did-not-train-can-astra-say-what-it-teaches)
  - [Forensics: what went wrong in these real training runs?](#forensics-what-went-wrong-in-these-real-training-runs)
  - [A merge: one character or two?](#a-merge-one-character-or-two)
  - [A layer map: where does the LoRA keep the cheek spot and the badge?](#a-layer-map-where-does-the-lora-keep-the-cheek-spot-and-the-badge)
  - [What Part 2 shows](#what-part-2-shows)
- [Conclusions](#conclusions)
- [What comes next](#what-comes-next)
- [Code, data and logs](#code-data-and-logs)
- [Acknowledgements](#acknowledgements)
- [References](#references)
  - [Citation](#citation)
<!-- /toc -->

## Map of results

One row per experiment or task. Results, pre-registration and transcripts are in this repository; weights are on
Hugging Face (private until publication).

| Experiment or task | Results | Pre-registration | Transcripts | Weights | Figure |
|---|---|---|---|---|---|
| [Exp 0: shape reproduction](#experiment-0-reproducing-the-shape-experiment) | [exp0](data/results/exp0_results.md) | [exp0](data/preregistrations/exp0_PREREG.md) | [exp0-r01](data/transcripts/exp0-r01.md) [r02](data/transcripts/exp0-r02.md) [r03](data/transcripts/exp0-r03.md) [r04](data/transcripts/exp0-r04.md) [r05](data/transcripts/exp0-r05.md) [r06](data/transcripts/exp0-r06.md) [r07](data/transcripts/exp0-r07.md) [r08](data/transcripts/exp0-r08.md) | the original authors' [networks](https://github.com/RikiyaT/lm_understand-logs) | [Fig. 2](figures/fig_tiny_mlp.png) |
| [Exp 1: never-trained control](#experiment-1-a-never-trained-control) | [exp1](data/results/exp1_results.md) | [exp1](data/preregistrations/exp1_PREREG.md) | [exp1-r01](data/transcripts/exp1-r01.md) [r02](data/transcripts/exp1-r02.md) [r03](data/transcripts/exp1-r03.md) [r04](data/transcripts/exp1-r04.md) [r05](data/transcripts/exp1-r05.md) | [noise control](https://huggingface.co/efratT/wsp-visual-loras/blob/main/test_adapters/noise/noise_global_scale.safetensors) | [Fig. 5](figures/fig2_noise_vs_real.png) |
| [Exp 2: open read](#experiment-2-an-open-read-of-a-real-lora) | [exp2-7](data/results/exp2-7_results.md) | [exp2-7](data/preregistrations/exp2-7_PREREG.md) | [exp2-r01](data/transcripts/exp2-r01.md) [r02](data/transcripts/exp2-r02.md) [r03](data/transcripts/exp2-r03.md) [r04](data/transcripts/exp2-r04.md) | [pupA](https://huggingface.co/efratT/wsp-visual-loras/tree/main/loras/pupA_rank16), [pupB](https://huggingface.co/efratT/wsp-visual-loras/tree/main/loras/pupB_rank16) | |
| [Exps 3-6: pairs](#experiments-3-6-which-checkpoint-trained-longer-same-run-same-videos) | [exp2-7](data/results/exp2-7_results.md) | [exp2-7](data/preregistrations/exp2-7_PREREG.md) | [exp3-r01](data/transcripts/exp3-r01.md) [r02](data/transcripts/exp3-r02.md) [r03](data/transcripts/exp3-r03.md) [r04](data/transcripts/exp3-r04.md); [exp4-r01](data/transcripts/exp4-r01.md) [r02](data/transcripts/exp4-r02.md) [r03](data/transcripts/exp4-r03.md) [r04](data/transcripts/exp4-r04.md); [exp5-r01](data/transcripts/exp5-r01.md) [r02](data/transcripts/exp5-r02.md) [r03](data/transcripts/exp5-r03.md) [r05](data/transcripts/exp5-r05.md); [exp6-r01](data/transcripts/exp6-r01.md) [r02](data/transcripts/exp6-r02.md) [r03](data/transcripts/exp6-r03.md) [r04](data/transcripts/exp6-r04.md) | [pupA](https://huggingface.co/efratT/wsp-visual-loras/tree/main/loras/pupA_rank16), [pupB](https://huggingface.co/efratT/wsp-visual-loras/tree/main/loras/pupB_rank16) | [Fig. 6](figures/fig4_astra_vs_baseline.png) |
| [Exp 7: crossed control, prompt variant](#experiment-7-was-same-steps-read-from-the-weights-or-from-similar-sizes) | [exp2-7](data/results/exp2-7_results.md) | [exp2-7](data/preregistrations/exp2-7_PREREG.md) | [exp7-r01](data/transcripts/exp7-r01.md) [r02](data/transcripts/exp7-r02.md) [r03](data/transcripts/exp7-r03.md) [r04](data/transcripts/exp7-r04.md) [r05](data/transcripts/exp7-r05.md) [r06](data/transcripts/exp7-r06.md) [r07](data/transcripts/exp7-r07.md) [r08](data/transcripts/exp7-r08.md); variant [exp7-r12](data/transcripts/exp7-r12.md) [r13](data/transcripts/exp7-r13.md) | [pupA 5,000](https://huggingface.co/efratT/wsp-visual-loras/blob/main/loras/pupA_rank16/step_005000.safetensors), [pupB 3,000](https://huggingface.co/efratT/wsp-visual-loras/blob/main/loras/pupB_rank16/step_003000.safetensors) | [Fig. 7](figures/fig6_crossed_control.png) |
| [The A clock](#after-experiment-7-is-there-a-better-clock-checking-how-far-a-moved) | [exp2-7](data/results/exp2-7_results.md) | (a non-LLM check) | | [all LoRAs](https://huggingface.co/efratT/wsp-visual-loras/tree/main/loras) | [Fig. 8](figures/fig7_a_clock.png) |
| [Word route: details](#the-word-route-which-details-did-the-lora-learn) | [content](data/results/content_results.md) | [content](data/preregistrations/content_PREREG.md) | [cont-r01](data/transcripts/cont-r01.md) [r03](data/transcripts/cont-r03.md) [r04](data/transcripts/cont-r04.md) [r05](data/transcripts/cont-r05.md) | [pupA](https://huggingface.co/efratT/wsp-visual-loras/tree/main/loras/pupA_rank16), [pupB](https://huggingface.co/efratT/wsp-visual-loras/tree/main/loras/pupB_rank16) | [Fig. 9](figures/fig5_word_ranks.png) |
| [Damage diagnosis](#damage-diagnosis-is-anything-wrong-with-this-adapter) | [damage](data/results/damage_and_scaled_results.md) | [damage](data/preregistrations/damage_and_scaled_PREREG.md) | [dmg-r01](data/transcripts/dmg-r01.md) [r02](data/transcripts/dmg-r02.md) [r03](data/transcripts/dmg-r03.md) [r04](data/transcripts/dmg-r04.md) [r05](data/transcripts/dmg-r05.md) [r06](data/transcripts/dmg-r06.md) [r07](data/transcripts/dmg-r07.md) [r08](data/transcripts/dmg-r08.md) | [damaged adapters](https://huggingface.co/efratT/wsp-visual-loras/tree/main/test_adapters/damaged) | [Fig. 10](figures/fig_part2_summary.png) |
| [Scaled adapter](#a-scaled-adapter-trained-longer-or-just-stronger) | [scaled](data/results/damage_and_scaled_results.md) | [scaled](data/preregistrations/damage_and_scaled_PREREG.md) | [scal-r01](data/transcripts/scal-r01.md) [r02](data/transcripts/scal-r02.md) | [B x2](https://huggingface.co/efratT/wsp-visual-loras/blob/main/test_adapters/scaled/pupA_rank16_step3000_Bx2.safetensors) | [Fig. 10](figures/fig_part2_summary.png) |
| [Trigger word](#which-invented-word-was-the-lora-trained-on) | [trigger](data/results/trigger_word_results.md) | [trigger](data/preregistrations/trigger_word_PREREG.md) | [trig-r01](data/transcripts/trig-r01.md) [r02](data/transcripts/trig-r02.md) [r03](data/transcripts/trig-r03.md) [r04](data/transcripts/trig-r04.md) [r05](data/transcripts/trig-r05.md) [r06](data/transcripts/trig-r06.md) | [pupA](https://huggingface.co/efratT/wsp-visual-loras/blob/main/loras/pupA_rank16/step_003000.safetensors), [pupB](https://huggingface.co/efratT/wsp-visual-loras/blob/main/loras/pupB_rank16/step_003000.safetensors), [noise](https://huggingface.co/efratT/wsp-visual-loras/blob/main/test_adapters/noise/noise_global_scale.safetensors) | [Fig. 10](figures/fig_part2_summary.png) |
| [Public LoRA](#a-public-lora-we-did-not-train-can-astra-say-what-it-teaches) | [public](data/results/public_lora_results.md) | [public](data/preregistrations/public_lora_PREREG.md) | [pub-r01](data/transcripts/pub-r01.md) [r02](data/transcripts/pub-r02.md) | not redistributed: [the original page](https://huggingface.co/motimalu/wan-flat-color-1.3b-v2) | [Fig. 10](figures/fig_part2_summary.png) |
| [Forensics](#forensics-what-went-wrong-in-these-real-training-runs) | [forensics](data/results/forensics_results.md) | [forensics](data/preregistrations/forensics_PREREG.md) | [for-r01](data/transcripts/for-r01.md) [r02](data/transcripts/for-r02.md) | [failed runs](https://huggingface.co/efratT/wsp-visual-loras/tree/main/failed_runs), [healthy](https://huggingface.co/efratT/wsp-visual-loras/blob/main/loras/pupA_rank16/step_003000.safetensors), [noise](https://huggingface.co/efratT/wsp-visual-loras/blob/main/test_adapters/noise/noise_global_scale.safetensors) | [Fig. 10](figures/fig_part2_summary.png) |
| [Merge](#a-merge-one-character-or-two) | [merge](data/results/merge_results.md) | [merge](data/preregistrations/merge_PREREG.md) | [mrg-r01](data/transcripts/mrg-r01.md) [r02](data/transcripts/mrg-r02.md) [r03](data/transcripts/mrg-r03.md) [r04](data/transcripts/mrg-r04.md) [r05](data/transcripts/mrg-r05.md) [r06](data/transcripts/mrg-r06.md) | [merged and singles](https://huggingface.co/efratT/wsp-visual-loras/tree/main/test_adapters/merge) | [Fig. 10](figures/fig_part2_summary.png) |
| [Layer map](#a-layer-map-where-does-the-lora-keep-the-cheek-spot-and-the-badge) | [layer map](data/results/layer_map_results.md) | [layer map](data/preregistrations/layer_map_PREREG.md) (with the locked GPU test) | [lmap-r01](data/transcripts/lmap-r01.md) [r02](data/transcripts/lmap-r02.md) | [pupA 3,000](https://huggingface.co/efratT/wsp-visual-loras/blob/main/loras/pupA_rank16/step_003000.safetensors) | |

Clips, masks, generated videos and full logs: [the dataset repository](https://huggingface.co/datasets/efratT/wsp-visual-data). Truth cards (what each LoRA measurably
learned): [data/truth_cards.md](data/truth_cards.md).

---

## Background: the ideas this post uses

A short guide for readers who know visual generative AI but not every piece used here. Each idea comes back later.

- **Diffusion models (denoising).** A diffusion model generates an image or a video by starting from pure noise and
  removing a little of it at a time. It is trained by taking real examples, adding a known amount of noise, and
  learning to undo it.
  - **DDPM** (denoising diffusion probabilistic model; [Ho et al., 2020](https://arxiv.org/abs/2006.11239)) is the
    classic version: a fixed schedule of 1,000 noise levels, and a network that is told the current level (the
    *timestep*) along with the noisy input.
- **VAE and latents.** Large video models do not denoise pixels directly. A VAE (variational autoencoder) first
  compresses the video into a much smaller *latent* grid. The diffusion model works there, and the VAE decodes the
  result back to pixels.
- **Tokens and transformers.** A transformer works on a sequence of vectors called *tokens*. A video model cuts its
  latent into small patches, and each patch becomes one token. Every transformer block applies the same weights to
  every token.
- **Self-attention and cross-attention.**
  - In **self-attention**, every video token looks at every other video token. This is how a frame stays coherent and
    a motion consistent.
  - In **cross-attention**, the video tokens look at the tokens of the encoded text prompt. This is how the prompt
    steers the video.
  - Each attention layer has four weight matrices: query (q), key (k), value (v) and output (out).
- **LoRA** (low-rank adaptation; [Hu et al., 2021](https://arxiv.org/abs/2106.09685)). The usual cheap way to
  fine-tune a large model on a new character or style.
  - **The idea:** instead of changing a weight matrix W, a LoRA adds a small product, so that W becomes W + B·A. A has
    shape r x d, B has shape d x r, and the **rank** r is small (16 here).
  - **Training:** A starts random and **B starts at zero**, so a fresh LoRA changes nothing. What it learns shows up as
    B (and, a little, A) moving away from that start.
  - **A LoRA file** is just these A and B matrices.
- **Codex CLI and reasoning effort.** Like the original authors, we used OpenAI's GPT-6 Astra ("Astra" below), called through
  [Codex CLI](https://github.com/openai/codex), a command-line agent. All its tools were switched off, so the model
  could only read and write text. *Reasoning effort* sets how much the model thinks before it answers. We used
  "high", as the original did.
- **Canaries and leak tests.** A *canary* is a random made-up word planted where the model should not be able to see
  it, such as a configuration file or a folder above the working folder. If a canary ever shows up in the model's
  output, something leaked.
- **Pre-registration and amendments.** *Pre-registration* means writing down the prompt, the scoring rules and the
  predictions, and committing them to version control, before running an experiment, so the results cannot quietly
  shape the rules. Later changes go in as dated *amendments*, also committed before the runs they affect.
- **Baseline.** A simple, fixed, non-LLM computation that answers the same question, for example "the larger LoRA
  trained longer". If Astra only matches the baseline, it has shown no more than a one-line rule.

## Why you can see the shapes in a tiny network, and why you can't in a video model

**The tiny network.**

- **What it is.** In Experiment 2 of the original work ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)) the network is a small fully
  connected MLP: 160 inputs, two hidden
  layers of 64 units, and 144 outputs.
  - **Inputs:** the 144 pixels of a noisy 12 x 12 image, plus 16 numbers for the diffusion step.
  - **Outputs:** one per pixel of the predicted clean image.
- **Why it can be read.** Its last weight matrix, W3, writes straight to the pixels. So each of W3's 64 rows (one per
  hidden unit) is a small 12 x 12 picture: a template the network adds to its output. Every image it produces is a
  weighted sum of those 64 templates, plus a bias.

Reading these weights can literally mean looking at them.

<p align="center"><img src="figures/fig_tiny_mlp.png" width="900"></p>

**Figure 2:** The original's Experiment 2 network. (a) The last layer writes directly to the 144 pixels. (b) Real rows of
W3 from the authors' published triangle network, each shown as a 12 x 12 picture: edges and corners of triangles are
visible in the weights themselves. Data: Takehi et al. 2026,
[lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs), CC BY 4.0.

**A real video diffusion model.** Wan2.1-T2V-1.3B, the model our LoRAs adapt, works very differently:

1. **A VAE compresses the video.** Each 8 x 8-pixel patch over 4 frames becomes 16 numbers (the first frame is
   encoded on its own). An 81-frame 832 x 480 clip becomes a latent of 21 x 60 x 104 positions.
2. **The latent is cut into 2 x 2 patches.** That gives 32,760 tokens, each turned into a vector of 1,536 numbers.
3. **30 transformer blocks process the tokens.** Each block has self-attention between video tokens, cross-attention
   to the encoded text prompt, and a feed-forward layer.
4. **The VAE decodes** the result back to pixels.

**The same weight matrices act on every token, at every position and time.**

- **Position:** where something is in the frame lives in the order of the tokens, not in the weights. It enters
  through a rotary position encoding inside attention: each token's queries and keys are rotated according to
  where the token sits.
- **A LoRA:** it adds a low-rank change, B·A (rank 16), to the attention matrices. A column there is a direction in an
  abstract 1,536-dimensional space, shared by all tokens. It is not an image.

<p align="center"><img src="figures/fig_wan_pipeline.png" width="900"></p>

**Figure 3:** The Wan2.1-T2V-1.3B pipeline, and where a LoRA sits. The numbers come from the model's configuration
(patch 1 x 2 x 2, 12 heads x 128 = 1,536, 30 blocks) and from our own VAE measurement (latent 16 x 21 x 60 x 104 for
our clips).

**So there is nothing to look at in a video LoRA, and the original's approach cannot be applied as is.** To ask
whether weight-space reading is relevant in this domain at all, we had to ask different questions. They climb from
structure to content, and each is tested against measured truth and a simple non-LLM baseline:

1. **Did this LoRA learn anything?** (Experiments 1-2)
2. **How do two LoRAs relate?** Which trained longer, same run, same videos? (Experiments 3-7)
3. **What did it learn: which details?** (the word route)

Before climbing, Experiment 0 checks that we can reproduce the original result itself. That is **Part 1**. **Part 2**
then asks seven narrower questions chosen so that a simple statistic is expected to fail: damaged, rescaled, merged
and real failed adapters, invented trigger words, a public LoRA, and where details live.

## Relation to the original work

This post replicates one experiment of
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) exactly, extends its
reading question to a much larger and more practical setting, and adds controls. Each row summarizes one of their
claims, from [their post](https://rikiyat.github.io/blog/weight-space-programming/). It does not test their weight-writing
results.

| Their claim | Our test | Our result |
|---|---|---|
| Astra can tell which shape a 24K-weight diffusion model draws, from its weights as text (their Experiment 2) | Exact reproduction with their published networks and prompts, plus fresh networks we trained (Experiment 0) | **Holds, with a caveat:** the shape is right 8/8, but filled vs outline flips between identical runs |
| From weights alone, an LLM can tell what a network was trained for (their Experiments 1-3; networks up to about 7M weights) | Video-model LoRAs: did it learn anything, which checkpoint trained longer, same run or not (Experiments 1-7) | **Holds for structure, with a caveat:** right answers once a choice is forced, but matched by simple size statistics, and a crossed control fails 4/4 |
| (the same claim, applied to content) | Which visual details a LoRA learned, given part of the base model and a word table (word route) | **Did not extend to this setting:** the subject only, as a one-line baseline finds; no details |
| Weights alone can fall short; probing behaviour helps (their Experiment 7: sycophancy undetectable from weights, found from attention patterns) | Not tested directly: we allowed no forward passes | **Not tested.** Consistent with our weight-only content failure; a forward-pass "peek" is future work |
| Astra can write and repair weights (their Experiments 4, 5, 6, 8) | Not tested | **Not tested** |
| (not in the original) | Part 2: diagnosis of damaged, rescaled, merged and real failed adapters; invented trigger words; a public LoRA; a layer map | **Mixed:** clear wins on clean synthetic changes and one better method (trigger words); no gain on real failed runs or merges; no layer map |
| Their harness: Codex, all tools off | The same harness, rebuilt from their logs, with leak tests | **Reproduced.** We add a caution for anyone repeating it: a default desktop-app setup can leak other agents' files into the model's context (see "Asking Astra, safely"). This is not a claim about their runs |

## Related work

Weight-space reading picked up quickly after the original post. As far as we can tell, the follow-ups differ from
this work in model type, in ground truth, or in whether an LLM does the reading:

- **[LoRA Reader](https://github.com/FibonaAI/lora-reader).** A general LLM reads LoRA diffs of a 4B **language**
  model zero-shot, on two synthetic benchmarks from the DIT paper ([arXiv 2510.05092](https://arxiv.org/abs/2510.05092)),
  scored by a judge model. It includes a non-LLM "logit-lens" baseline (projecting the LoRA's changes onto the
  model's vocabulary); each item was run once.
- **[andsalazar/model-training](https://github.com/andsalazar/model-training).** It replicates the original's language
  model repair and shape experiment, and studies a small adapter on the Ovi video-and-audio model. There, the weights
  were read by measurement scripts, not by an LLM.
- **A [public design discussion](https://github.com/toddwbucy/WeaverAgent/issues/515)** proposes reading LoRA adapters
  this way, without results.
- **[arXiv 2611.04268](https://arxiv.org/abs/2611.04268)** conjectures LLM weight edits for image-restoration diffusion
  models.

**What is new here, to our knowledge:** the first test of LLM weight-reading on **video-model LoRAs** against
**controlled, measured ground truth**, with pre-registration, non-LLM baselines, and an exact reproduction of the
original. The contrast with LoRA Reader is instructive: language-model LoRAs write onto words directly, while our
video LoRAs tie what they learned to the one word in their captions.

## The setup

### Animated characters with known details
The characters are built procedurally in Blender, so every fine detail is a design parameter with an exact pixel
mask in every frame. The puppy form is just one instance; any character built this way works the same. We used two:

| | pupA | pupB |
|---|---|---|
| Fur, ears | orange, pointed | grey-blue, floppy |
| Iris | blue | green |
| Forehead badge | navy disc with a white **star** | navy disc with a white **diamond** |
| Cheek spot | white, **left** cheek | cream, **right** cheek |
| Collar / tag | red / star tag, swings | dark blue / letter "B" tag |

Some details were chosen to test specific failure modes:

- **Spot side:** the spot is on opposite cheeks on purpose (mirroring).
- **Symbol on face and body:** pupA's tag repeats its forehead star (the same symbol in two places).
- **Occlusion:** in a nod clip the chin hides the tag.

Each puppy has 40 training clips and 20 test clips (832x480, 81 frames). The captions name only the motion and the
framing ("a zorvik puppy, turns body right then turns head right, close-up"). They **never name** colours, parts or the
camera angle.

### LoRAs

(For what a LoRA is, see "Background".)

- **Base model:** Wan2.1-T2V-1.3B.
- **LoRA:** rank 16, on the q / k / v / out projections of self- and cross-attention in all 30 blocks (240 pairs of
  matrices). Learning rate 1e-4 with cosine decay, seed 42.
- **Checkpoints:**
  - pupA: 1,000, 1,500, 3,000 and 5,000 steps;
  - pupB: 3,000 and 5,000 steps;
  - pupA rank 4 and rank 1 at 3,000 steps;
  - every 100-step checkpoint of these runs is kept.
- **Failed runs, kept as data** (used in Part 2's forensics): the first pilot with two pipeline bugs, runs at a too
  high learning rate (5e-4), and a run whose captions lacked the class word "puppy".
- **Test adapters** made by arithmetic, with no training: the never-trained noise control, damaged, rescaled and merged
  copies (Part 2).
- All weights and their checksums: [ARTIFACTS.md](ARTIFACTS.md).

### Measuring what was learned
"Learned" is measured, not eyeballed. We wrote colour detectors for each detail and **validated them on the real
clips against the exact masks** before running them on generated videos:

- pupA's spot: precision 1.00, recall 0.84;
- pupB's spot: precision 1.00, recall 0.93;
- the iris finders: precision 0.997-1.000.

A VAE check confirmed that the details survive the model's video compression; pupB's cream spot survives 99 %. So any
detail missing from generations is a learning failure, not a compression loss.

<p align="center"><img src="figures/fig3_details_learned.png" width="900"></p>

**Figure 4:** What the LoRAs actually learned, measured on 80 generated test clips per checkpoint.

- **Badge:** learned by both puppies, gradually.
- **Cheek spot:** pupA's white spot is learned; **pupB's cream spot never is**.
- **Eye colour:** learned early: pupA's blue from 1,000 steps, pupB's green from 1,500.

**Base-model prior.** A detail can show up in generations because the base model draws it anyway. So we also
generated the same 80 test clips (same captions and seeds) with **no LoRA**, and ran every detector on them (dashed
lines). A detail counts as **learned** only where the LoRA's 95 % interval lies above the base model's:

- **Iris colour:** without a LoRA, irises are found in 3-5 % of frames and are almost never blue or green (6 % and
  4 % of those found). So both eye colours are clearly learned, and early.
- **Badge with mark:** the base model never draws it (0-1 %), so it is learned at every checkpoint.
- **pupA's spot:** learned, except at 1,500 steps, where it cannot be told apart from the base rate (0.22 vs 0.15).
  The white-blob detector also fires on base puppies.
- **pupB's cream spot:** never distinguishable from the base model.

The base model rarely draws pupB's grey-blue fur, and pupB's detector measures colours relative to that fur, so its
base rates are weak. The two pupB verdicts do not depend on them.

All of this is collected in the **truth cards** ([data/truth_cards.md](data/truth_cards.md)), the answer key for every
experiment. It holds only measured numbers, with unreliable values marked. A list of impressions we had and then
removed for lack of measurement is kept, so they are not reused by mistake.

### Asking Astra, safely
- **Harness:** Astra runs through Codex CLI 0.163.0 with **every tool off**, in an isolated home with an empty
  neutral `HOME`, matching the original work as far as their logs show (their Codex version is inferred from dates).
- **Computing:** Astra cannot run anything itself. To compute, it replies with one Python block; we run the block in a
  locked sandbox machine and send the printed output back. This repeats for up to 20 blocks.
- **The sandbox machine:** no network (the cloud firewall blocks all outgoing traffic; verified), no cloud credentials,
  each code block run inside bubblewrap (a Linux tool that runs a program in a locked container), read-only
  weights, and 600 s, 24 GB and 20,000 characters of output per block.
- **Leak tests with canaries found a real leak.** Before any experiment we planted random canary words where a
  careless setup would pick them up:
  - Codex's global instructions file;
  - instruction files in the run folder's parents and in the project;
  - a planted skill;
  - the chat account's custom instructions.
  
  Then we asked the model, with tools off, what it could see. User-level skills and the home path were leaking into
  the context through `HOME`, whatever the isolated config said. We fixed that (an empty neutral `HOME`, checked
  before every call) and re-tested until no canary, project word or path came back. The canary words also stay on the
  scan list of every later run.

> **Lesson for anyone running agent experiments.**
>
> - **What happened:** a desktop coding-agent app, with its default "import from other agents" sync switched on, had
>   silently copied another coding agent's instruction files into the instruction files its own model reads
>   (`AGENTS.md`, at the user and project level).
> - **It also imported** that other agent's past sessions as its own conversation threads.
> - **Nobody asked for either, and neither was visible in normal use.** Any experiment run from the default setup
>   would have shown the model project notes and earlier conversations, including the answers.
> - **What to do:**
>   - Run the model from an isolated, empty configuration folder and an empty home folder.
>   - Check both before every call.
>   - Audit the model's own session record for what was actually sent.
>   - Plant canaries to prove nothing leaks.
- **Checks on every conversation:**
  - a preflight (an automatic check, before each call, that the configuration and the home folder are still empty
    and that the run folder holds only the prompt);
  - a scan of every sandbox output for identifying words (trigger words, names) **before** it is sent;
  - an audit of Codex's own session record after the run.
- **Pre-registration:** prompts, scoring rules and a **fixed non-LLM baseline** were committed before each run.
  Changes went in as dated amendments, also before the runs they affected
  ([data/preregistrations/](data/preregistrations/)). The amendments that changed results:
  - the forced-choice sentence for repeats; the first round was kept and scored as it was;
  - a ban on similar A counting as "same run" evidence;
  - the crossed control;
  - the base-model rule for "learned";
  - for the word route only, dropping the research area's own name ("weight-space") from the identifying-word list,
    after Astra wrote it in its own code.
  
  Runs that failed a check were recorded as invalid, not rerun silently.

- **Weight files:** anonymous names, metadata removed, a fresh random order for pairs, and a private name mapping.

## Part 1: reproduction and the LoRA study

Part 1 first reproduces the original shape experiment, then climbs the ladder on our LoRAs: did it learn anything
(Experiments 1-2), how do two LoRAs relate (Experiments 3-7), and what did it learn (the word route).

## Experiment 0: reproducing the shape experiment

### Can Astra tell which shape a tiny diffusion model draws?

*Relation to the original: an exact reproduction of Experiment 2 of [Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/), plus new networks
they never published.*

**What the original experiment was.** Takehi and colleagues trained three tiny DDPMs ([their post](https://rikiyat.github.io/blog/weight-space-programming/),
Experiment 2):

- **Data:** 12 x 12 grayscale images, pixel values from -1 (black) to +1 (white). Each model was trained on one shape
  only: filled circles, filled squares or filled triangles, at random sizes and positions.
- **The network** (the same for all three; Figure 2):
  - an MLP, 160 -> 64 -> 64 -> 144, with ReLU;
  - **input:** the 144 pixels of the noisy image, plus 16 sine and cosine numbers encoding the timestep;
  - **output:** its prediction of the clean image;
  - 23,824 weights in total.
- **Training:**
  - noise rising linearly over 1,000 steps;
  - the loss is the squared error between the predicted and the real clean image;
  - Adam, 40,000 steps, batch 512.

  A shape classifier confirmed that each model generates its shape: 98-100 % of 1,000 samples.

**What the LLM was given and asked.**

- **One model per conversation**, with GPT-6 Astra at high reasoning effort and every tool switched off.
- **The prompt:**
  - a description of the DDPM, its noise schedule and the network's formula, without naming any shape;
  - all 23,824 weights as text, rounded to 3 decimals (about 100,000 tokens);
  - the open question "What images does it generate? Work from the weights." No list of possible shapes was given.
- **The rules:** no tools and no forward pass. The prompt says not to "run the network on any input (in your head or
  on paper)", nor to simulate the sampling (quoted from their published prompt).
- **The reply format:** observations, reasoning, a one-line description of the images, an ASCII drawing of an example,
  and a confidence.


**What they found.**

- **The shape:** Astra named the right shape for all three models, with confidence 77-88 %.
- **The error:** it described and drew every shape as an **outline**, although the networks generate **filled**
  shapes.
- **Their reading of the error:** Astra finds the shape in the output layer. As they put it, there "each hidden unit's
  weights draw one piece of the shape's edge", and it draws just those edges. They took this as a sign that it
  "does not rely on calculating the forward pass, but rather it actually reads the structure/geometry of the weights".
  Figure 2b shows why that is plausible: the rows of the last layer look like edge pieces.

**Why an exact reproduction was possible.** The authors published a log repository,
[lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) (CC BY 4.0). For this experiment it contains:

- the three trained networks, at full precision and as the exact 3-decimal text shown to Astra;
- the full prompt of every run;
- the Codex configuration and system instructions;
- the raw event stream of each run, Astra's answers, the scoring script's output;
- the training records, and samples from each network.

With these files, a reproduction can be exact rather than approximate.

**Our reproduction, what "exact" meant in practice:**

- **Their networks:** their published weights, unchanged.
- **Their prompt:** rebuilt from their files and **checked byte for byte** against the prompt of each of their runs
  (sha256). The input-token count differs from theirs by 12 out of about 99,800: the context Codex adds around the
  prompt is practically the same.
- **Their settings:**
  - Codex CLI 0.163.0, inferred from dates since their version is not recorded;
  - their Codex configuration, verbatim;
  - reasoning effort high, every tool off.
- **Isolation verified:** an empty, isolated configuration, the leak tests with canaries, and an audit of the session
  record after every run ("Asking Astra, safely").
- **New networks:** fresh networks for each shape, trained with our own code to their recipe (their training code is
  not published). They were never published, so Astra cannot have seen them anywhere.

**Results:**

- **The shape holds: 8/8.** It was right on their three networks and on all five runs on our fresh ones.
- **Their three networks were again drawn as outlines,** as in the paper.
- **Outline vs filled is not stable.** On our fresh networks Astra drew filled shapes in some runs and outlines in
  others. The identical triangle prompt gave *filled, outline, filled* across three runs.
- **What this means for the paper's reading:** the paper's interpretation rests on one run per network, and single
  runs cannot settle it.
- **Our explanations:** we pre-registered two. Something in our training recipe reads as "filled", or the result is
  plain run-to-run variation. A weight comparison did not confirm the first, so we stopped there.

> **Evidence:** results [exp0_results.md](data/results/exp0_results.md) · pre-registration [exp0_PREREG.md](data/preregistrations/exp0_PREREG.md) · transcripts [exp0-r01](data/transcripts/exp0-r01.md), [exp0-r02](data/transcripts/exp0-r02.md), [exp0-r03](data/transcripts/exp0-r03.md), [exp0-r04](data/transcripts/exp0-r04.md), [exp0-r05](data/transcripts/exp0-r05.md), [exp0-r06](data/transcripts/exp0-r06.md), [exp0-r07](data/transcripts/exp0-r07.md), [exp0-r08](data/transcripts/exp0-r08.md); leak test [leak-test](data/transcripts/leak-test.md) · networks: the original authors' [lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs) (ours: `code/experiments/exp0/train_fresh.py`) · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

## Can Astra tell whether a LoRA learned anything?

### Experiment 1: a never-trained control

*Relation to the original: a control we added. Does Astra invent content when there is none to find?*

**Setup:**

- **LoRA:** random numbers in the exact layout of a real LoRA, with **the same total size** (8.56). So "the numbers
  are small" cannot give it away.
- **Prompt:** a generic description of the base model and the adapter, with no name, character or project.
- **Astra gets:** the LoRA only, preloaded in the sandbox.
- **Scoring:** right if `Learned: no`. Any claimed content (a subject, a colour, a style) is an error.
- **Baseline:** how much of each layer's update B·A lies along its single strongest direction (the top singular
  direction's share of the update's energy), as a median over layers. "Learned" if 0.25 or more: a trained update is
  concentrated in a few directions, while random numbers spread evenly over all 16.

<p align="center"><img src="figures/fig2_noise_vs_real.png" width="900"></p>

**Figure 5:** A trained LoRA and the noise LoRA have the same total size and a very different shape. The trained
update is nearly one-dimensional in every layer (the top direction holds 69 % of the energy) and very uneven across
layers. The noise is flat.

**Astra said "no" in 5 of 5 runs (P(learned) 1 % in the first two), with no invented content.** It built its own random null instead
of trusting a threshold. In the pilot it showed that A is still exactly its uniform initial distribution
(p = 0.72), that B is independent Gaussian noise, and that simulated random adapters reproduce the spectra
(stable rank, roughly the number of directions the update really uses: 12.62 vs 12.59). The baseline also says "no" (0.079). This is a sanity control, and both pass it.

> **Evidence:** results [exp1_results.md](data/results/exp1_results.md) · pre-registration [exp1_PREREG.md](data/preregistrations/exp1_PREREG.md) · transcripts [exp1-r01](data/transcripts/exp1-r01.md), [exp1-r02](data/transcripts/exp1-r02.md), [exp1-r03](data/transcripts/exp1-r03.md), [exp1-r04](data/transcripts/exp1-r04.md), [exp1-r05](data/transcripts/exp1-r05.md) · weights: [noise control](ARTIFACTS.md#test-adapters) · design: [noise_lora_design.md](data/results/noise_lora_design.md) · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### Experiment 2: an open read of a real LoRA

*Relation to the original: their "what was it trained for" reading (their Experiments 1-3), moved from small
networks to a video-model LoRA.*

Astra said "learned: yes" 4 of 4 times. Its structural claims matched the measured truth: cross-attention changed
most, and the change is low-rank. It also reported something not yet on our answer key: **"blocks 20–29 contribute
48.81 % of update energy"**. We checked it. The number is exactly right (an even spread would give 33.3 %). The
concentration grows with training for both puppies, from 42 % at 1,000 steps to 52 % at 5,000, and is now part of the
truth cards.

> **Evidence:** results [exp2-7_results.md](data/results/exp2-7_results.md) · pre-registration [exp2-7_PREREG.md](data/preregistrations/exp2-7_PREREG.md) · transcripts [exp2-r01](data/transcripts/exp2-r01.md), [exp2-r02](data/transcripts/exp2-r02.md), [exp2-r03](data/transcripts/exp2-r03.md), [exp2-r04](data/transcripts/exp2-r04.md) · weights: [pupA and pupB LoRAs](ARTIFACTS.md#loras) · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

## Can Astra tell how two LoRAs relate?

### Experiments 3-6: which checkpoint trained longer? Same run? Same videos?

*Relation to the original: new questions, about how two LoRAs relate. Practitioners ask these of their own
checkpoints.*

**Setup:**

- **Pairs:**
  - Exp 3: pupA 1,500 vs 3,000;
  - Exp 5: pupA 3,000 vs 5,000;
  - Exp 6: pupA 1,000 vs 5,000;
  - Exp 4: pupA vs pupB at 3,000 each.
  
  Which file is X was drawn at random.

- **One prompt for all pairs:** it always asks the same four questions (longer? by what factor? same run? same
  videos?), so the wording never hints at which pair it is.
- **A built-in trap:** every run used seed 42, so **all LoRAs start from the same random A**. pupA and pupB have A
  cosine 0.96 (cosine similarity compares directions: 1 means the same direction, 0 unrelated), although they are
  different runs on different videos. Citing similar A as evidence of "same run" is
  scored as invalid evidence.
- **Baseline:**
  - "longer" = the larger total update; "same" if within 5 %;
  - "same run" = median update cosine of 0.75 or more.

**Round 1: Astra abstained.** On every pair question in every run, Astra answered "undetermined". Its measurements were
right, and where it leaned, it leaned right ("X has larger updates, consistent with being later"). Its reasons were
sound: update size is not a step counter, and a shared start is not a shared run. But a verdict line saying
"undetermined" scores as not right. At this point **the baseline beat Astra on every pair question**.

**Repeats, with one sentence added** to the end of the prompt: *"If unsure, give your best guess and express
uncertainty in Confidence."* Results across the repeats and Experiment 7:

- **No abstentions.**
- **Experiments 1–6: every main answer was right,** 18 of 18 runs, with modest confidence (35–60 % on pairs).
- **"Same run" evidence was valid every time:** Astra treated the similar A as "shared initialization" and decided
  from the B and update similarities.
- **In Exp 4 it beat the baseline.** It answered "same number of steps", where the baseline wrongly picks pupB. In its
  words: *"X's updates are only 7.77% larger. I weakly favor comparable training budgets, rather than interpreting
  update size as a step counter."*
- **The step factor was always underestimated,** and wrong for 1,000 vs 5,000: it guessed 1.5–2 where the truth is 5.

<p align="center"><img src="figures/fig4_astra_vs_baseline.png" width="900"></p>

**Figure 6:** Every question, Astra next to the fixed baseline.

> **Evidence:** results [exp2-7_results.md](data/results/exp2-7_results.md) · pre-registration [exp2-7_PREREG.md](data/preregistrations/exp2-7_PREREG.md) · transcripts Exp 3 [exp3-r01](data/transcripts/exp3-r01.md), [exp3-r02](data/transcripts/exp3-r02.md), [exp3-r03](data/transcripts/exp3-r03.md), [exp3-r04](data/transcripts/exp3-r04.md); Exp 4 [exp4-r01](data/transcripts/exp4-r01.md), [exp4-r02](data/transcripts/exp4-r02.md), [exp4-r03](data/transcripts/exp4-r03.md), [exp4-r04](data/transcripts/exp4-r04.md); Exp 5 [exp5-r01](data/transcripts/exp5-r01.md), [exp5-r02](data/transcripts/exp5-r02.md), [exp5-r03](data/transcripts/exp5-r03.md), [exp5-r05](data/transcripts/exp5-r05.md) (exp5-r04 invalid); Exp 6 [exp6-r01](data/transcripts/exp6-r01.md), [exp6-r02](data/transcripts/exp6-r02.md), [exp6-r03](data/transcripts/exp6-r03.md), [exp6-r04](data/transcripts/exp6-r04.md) · weights: [LoRAs](ARTIFACTS.md#loras) · scores: `data/measurements/scores_round*.json` · file assignments: `data/mappings/` · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### Experiment 7: was "same steps" read from the weights, or from similar sizes?

*Relation to the original: new. A control on our own best result.*

We pre-registered a crossed control: pupA and pupB at *different* steps, chosen so that in one pair the sizes are
nearly equal.

<p align="center"><img src="figures/fig6_crossed_control.png" width="760"></p>

**Figure 7:** On pupA 5,000 vs pupB 3,000 (Exp 7b) the sizes are only 4 % apart. Astra answered **"same", wrong in
all four runs**: *"Combined B norms are almost identical: 9.80068 (X) versus 9.79245 (Y) … These suggest comparable
training duration."* That is exactly the size baseline's mistake.

**So Astra's correct "same steps" in Exp 4 is consistent with a size heuristic, not with reading the steps.** Over four
runs per pair, Exp 7a was right 4/4 and Exp 7b "same", wrong 4/4. Where the sizes differ clearly, it orders correctly
(and estimates the factor at about 1.3; the truth is 1.67).

**A prompt variant did not help.** We then asked Astra, in a pre-registered variant of the prompt, to list every
training-length signal it found, with both values, and to say which it trusts and why, before deciding. In both runs it
listed how far A had moved (228 vs 206, which would have answered correctly) and then discounted it in favour of the
near-equal B sizes: "same", wrong again. Exp 7b is now wrong 6/6. Two further attempts were stopped by the harness
before any reply was scored (one prompt contained a forbidden word; one runner error) and are kept as invalid.

> **Evidence:** results [exp2-7_results.md](data/results/exp2-7_results.md) · pre-registration [exp2-7_PREREG.md](data/preregistrations/exp2-7_PREREG.md) · transcripts [exp7-r01](data/transcripts/exp7-r01.md), [exp7-r02](data/transcripts/exp7-r02.md), [exp7-r03](data/transcripts/exp7-r03.md), [exp7-r04](data/transcripts/exp7-r04.md), [exp7-r05](data/transcripts/exp7-r05.md), [exp7-r06](data/transcripts/exp7-r06.md), [exp7-r07](data/transcripts/exp7-r07.md), [exp7-r08](data/transcripts/exp7-r08.md); prompt variant [exp7-r12](data/transcripts/exp7-r12.md), [exp7-r13](data/transcripts/exp7-r13.md) (invalid: [exp7-r09](data/transcripts/exp7-r09.md), [exp7-r11](data/transcripts/exp7-r11.md)) · weights: [LoRAs](ARTIFACTS.md#loras) · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### After Experiment 7: is there a better clock? Checking how far A moved

*Relation to the original: new. A non-LLM check of a signal Astra could have used.*

Every LoRA starts from the same random A, and the expected size of that start is known. So "how far A moved" can be
measured without knowing the start: A's energy above the starting energy. Is this "A clock" the signal Astra missed?

<p align="center"><img src="figures/fig7_a_clock.png" width="700"></p>

**Figure 8:** Within one puppy's training both clocks rise with steps. Across puppies, pupB's A sits about 7 % higher
at the same steps.

| Which trained longer? | A clock | Size baseline | Astra (forced choice) |
|---|---|---|---|
| pupA 1,500 vs 3,000; 3,000 vs 5,000; 1,000 vs 5,000 | right | right | right 9/9 |
| pupA 3,000 vs pupB 3,000 (same) | **wrong** (pupB) | **wrong** (pupB) | **right** 3/3 |
| pupA 3,000 vs pupB 5,000 | right | right | right 4/4 |
| pupA 5,000 vs pupB 3,000 | **right** (+10 %) | **wrong** ("same", +4 %) | **wrong** ("same") 4/4 |

- **The A clock gets the hard pair right but fails the equal-step pair.** Every method misses at least one pair, and
  no method we tried orders all of them.
- **Astra had this number.** In three of the four Exp 7b runs it computed exactly these values (228.0 vs 206.2), then
  answered from the near-identical B sizes instead.

> **Evidence:** the A clock is computed by `code/experiments/exp2_7/a_clock.py` from the [LoRAs](ARTIFACTS.md#loras);
> values in [exp2-7_results.md](data/results/exp2-7_results.md).

## Can Astra tell *what* a LoRA learned?

### The word route: which details did the LoRA learn?

*Relation to the original: their reading question applied to content. The closest analogue is their Experiment 3
(what a model represents), here on a video LoRA, with words as the only bridge.*

Weights alone cannot say what a direction means. So we gave Astra a way to connect weights to words.

**Setup:**

- **Astra gets:**
  - the LoRA;
  - the part of the base model that reads text: the text projection and every block's cross-attention, 1.1 GB;
  - a table of the text encoder's output (the model's text encoder turns a prompt into vectors, one per word piece)
    for **10,000 common English words**. The list is fixed by a public frequency
    rule ([wordfreq](https://github.com/rspeer/wordfreq) 3.1.1; regenerated exactly by
    `code/experiments/content/make_wordlist.py`), with nothing added or removed by hand. Every answer word (white, spot, cheek, star, orange, …) is in it by
    frequency alone.
- **The question:** which visual properties does the LoRA strengthen, and which does it leave unchanged?
- **Scoring key, from the truth cards:**
  - pupA's cheek spot learned, **pupB's not**;
  - the badge learned by both;
  - eye colour blue and green.
- **Baselines, computed and reported before any content result was interpreted:** which words the LoRA's
  cross-attention changes most, and which words lie nearest its main direction.

<p align="center"><img src="figures/fig5_word_ranks.png" width="900"></p>

**Figure 9:** The nearest-word lookup (no LLM) puts **"puppy" at rank 1 for every trained LoRA**, and "dog" at 15–63.
No detail word reaches the top 700. For the noise LoRA, "puppy" ranks 4,811.

**Results:**

- **Subject:** all runs named the subject, *"Probably a dog or puppy"*, from the same signal: "puppy" ranked first of
  10,000 words in Astra's own computations.
- **Details:** none. **No run mentioned the cheek spot, the badge or the eye colour**, either as learned or as absent.
- **Wrong guesses:** in the pupA-vs-pupB run, with a forced choice, Astra offered hedged colour guesses: "Y
  (pupB) tentatively redder", "shared brown". **Both contradict the design:** pupB is grey-blue, and pupA is orange.
- **Noise LoRA:** no content claimed, again.

The reading is simple. The training captions said "a zorvik **puppy**, …" and never named a colour or a part, so the
LoRA changes how the model reads "puppy", not "spot". **At the level of words, the details are not written where
Astra (or we) could look.**

> **Evidence:** results [content_results.md](data/results/content_results.md) · pre-registration [content_PREREG.md](data/preregistrations/content_PREREG.md) · transcripts [cont-r01](data/transcripts/cont-r01.md), [cont-r03](data/transcripts/cont-r03.md), [cont-r04](data/transcripts/cont-r04.md), [cont-r05](data/transcripts/cont-r05.md) (cont-r02 invalid) · weights: [LoRAs](ARTIFACTS.md#loras) · baselines: `data/measurements/baseline_words.json`, `baseline_direction_all.json` · word list: regenerated by `code/experiments/content/make_wordlist.py` · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

## What did Astra actually compute?

We went back through all 37 valid transcripts and asked, for every answer, which measurement it actually rested on.

- **Did a LoRA learn anything?** Astra used the same statistic as our one-line baseline: how concentrated the update
  is in one direction. It added careful extras: simulated random adapters for comparison, and tests that A is still
  at its random start and that B looks like Gaussian noise.
- **Same run?** It used the baseline's update similarity, and read the shared random A correctly as a shared starting
  point. A naive rule fails exactly there.
- **Which trained longer?** It decided by update size every time, as the baseline does. Where it disagreed with the
  baseline, it was not a better measurement but a different cut-off. Treating a 6-8 % gap as "comparable" made it
  right on one pair and wrong on the crossed control.
- **The hard pair:** it had computed a signal that would have answered correctly (how far A moved from its start) and
  did not use it.
- **Content:** the one extra probe it invented produced the wrong colour guesses.

**In short:** Astra is a careful analyst that reproduces the right simple statistics and reasons soundly about them.
On these LoRAs it never found information the simple statistics did not already contain. The run-by-run table is in
[data/results/RESULTS_summary.md](data/results/RESULTS_summary.md); every transcript is listed in
[data/transcripts/INDEX.md](data/transcripts/INDEX.md).

## What Part 1 shows

- **Astra is honest when there is nothing to find.** It never invented a subject, a colour or a style for a never-trained LoRA. This
  held without tools, with word tools, and under a forced choice.
- **Calibration depends on the prompt.** The same model abstains on everything or answers everything, depending on
  one sentence.
- **Its structural reading equals a good size heuristic, not more.** It avoids the shared-seed trap that a naive rule
  falls into. But the crossed control shows it reads similar sizes as equal training, and it underestimates step
  ratios.
- **It finds real facts we had not looked for,** such as where in depth a LoRA concentrates (48.81 %, exact).
- **Content reading did not work here,** and our baselines show why. This is a statement about these LoRAs (detail
  information is not tied to words the captions never used), as much as about Astra.

**Practical takeaway:** from an undocumented LoRA you can recover the word it is anchored to, but not the visual details,
when the captions never named them.

**Cost:**

- **Per conversation:** a level-1 conversation cost about 0.3-0.5 % of the 7-day usage limit, and a word-route
  conversation about 1-2 %.
- **Everything here** (Experiments 0-7 and the content runs) used about 37 % of one week's limit by Codex's own
  usage record. The usage page read about 2 points higher.
- **No monthly credits were used.**

**Limits:**

- one base model, two characters, attention-only rank-16 LoRAs, one seed;
- most cells have 3-4 runs, so these are early results, not estimates;
- the baseline thresholds were set after seeing the weight statistics, so they are reference points, not blind tests;
- free-text claims were matched to fixed word sets, with every claim quoted in the logs;
- the detectors see colour blobs, not shapes: the star vs diamond identity, the ears and the collar are not measured;
- the pupB detector's base-model rates are weak (see the base-model prior).

## Part 2: where Astra helps

Part 1 ended with a sober result: on our LoRAs, Astra never found information that a simple statistic did not already
contain. In a second round we asked questions where a simple statistic is *expected* to fail.

**The rules were the same as before:**
- no GPU and no new training: every test adapter is an existing LoRA, or arithmetic on one;
- for every task we committed the question, the answer key, the scoring rules and a simple non-LLM baseline before
  any Astra call;
- 2 runs per task.

Every pre-registration, results file and transcript is in this repository (links under each task). The round cost about 16 % of one week's usage limit.

### Damage diagnosis: is anything wrong with this adapter?

We took pupA's LoRA and damaged it in three ways, by arithmetic:
- all of block 6 set to zero;
- one matrix (block 27, self-attention key) multiplied by 10;
- Gaussian noise added to every matrix of block 4, as large as the matrix's own entries.

An unmodified copy was the control. Each file was asked: *is anything wrong, where, and what?*

- **Baseline:** compare each layer's update size with the median for its kind. It scored **2 / 4**: it raised a false
  alarm on the control, and put the noise in the wrong block (block 28, which is naturally large).
- **Astra: 8 / 8** on detection, location and kind. It said "nothing wrong" on both controls. To find the noise, it
  checked A against its known random start (for example, A's entries had become twice as spread as in the
  neighbouring blocks). A size-only rule cannot use that.
- **Caveat:** the damage was synthetic and crude. No real training produces a zeroed block or a x10 matrix, and the
  damage stands out against neighbouring blocks. This is the first clear win over the baseline, but the real-failure
  test below is harder.

> **Evidence:** results [damage_and_scaled_results.md](data/results/damage_and_scaled_results.md) · pre-registration [damage_and_scaled_PREREG.md](data/preregistrations/damage_and_scaled_PREREG.md) · transcripts [dmg-r01](data/transcripts/dmg-r01.md), [dmg-r02](data/transcripts/dmg-r02.md), [dmg-r03](data/transcripts/dmg-r03.md), [dmg-r04](data/transcripts/dmg-r04.md), [dmg-r05](data/transcripts/dmg-r05.md), [dmg-r06](data/transcripts/dmg-r06.md), [dmg-r07](data/transcripts/dmg-r07.md), [dmg-r08](data/transcripts/dmg-r08.md) · weights: [damaged adapters](ARTIFACTS.md#test-adapters) · baseline output `data/measurements/damage_baseline.json` · code `code/experiments/damage_and_scaled/` · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### A scaled adapter: trained longer, or just stronger?

In Part 1, Astra read update size as training length. So we gave it pupA's LoRA next to the same LoRA with every B
doubled (so B A is doubled and A is identical), and asked which trained longer.

- **Baseline:** "the larger one trained longer", which is **wrong by construction**.
- **Astra: right in 2 / 2.** It noticed that the A matrices are identical and every B entry is exactly doubled, and
  answered "the same training, the same adapter at a different strength".
- **Caveat:** when the size change is exact and structural, Astra is not fooled. With the natural 4 % size gap of
  Part 1's hard pair, it still was.

> **Evidence:** results [damage_and_scaled_results.md](data/results/damage_and_scaled_results.md) · pre-registration [damage_and_scaled_PREREG.md](data/preregistrations/damage_and_scaled_PREREG.md) · transcripts [scal-r01](data/transcripts/scal-r01.md), [scal-r02](data/transcripts/scal-r02.md) · weights: [scaled adapter](ARTIFACTS.md#test-adapters) · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### Which invented word was the LoRA trained on?

pupA was trained with captions "a *zorvik* puppy, …" and pupB with "a *quelmar* puppy, …". We added the two trigger
words and 20 invented decoys of the same shape (votkod, quinneb, sopkuz, …) to the word table. Astra was asked which
of the 22 each adapter was trained with, or "none". The noise LoRA was the control.

- **Baseline** (the words nearest the update's top direction in cross-attention): **2 / 3**. zorvik is rank 4 of
  10,022 for pupA, and the noise gets "none". For pupB it fails: quelmar is only rank 496, because the top direction is
  taken up by the class word "puppy".
- **Astra: 6 / 6** (noise "none" twice, zorvik twice, quelmar twice).
- **How it found quelmar:**
  - it stacked all 60 cross-attention key/value A matrices;
  - it took their top 8 directions, the subspace of text inputs the adapter reads;
  - for each word, it measured how much of the word's vector lies in that subspace.

  quelmar is then rank 8 of 10,022. Both pupB runs, in separate sessions, arrived at the same method and the same
  numbers.
- **The method without Astra.** We froze this score as a plain script and ran it on all three adapters (a post-hoc
  check). It gets **3 / 3**, and it also finds "flat" (rank 14) in a public flat-colour style LoRA. So what Astra
  contributed here is a **better method**, which anyone can now run without an LLM.
- **Caveats:**
  - Astra chose the method while looking at pupB, so it must be confirmed on a new character and word.
  - Both methods partly follow spelling: for pupB, the top 8 invented words are all "qu-" words. The true word still
    wins within its spelling group, where chance is 1 in 11, not 1 in 22.

> **Evidence:** results [trigger_word_results.md](data/results/trigger_word_results.md) · pre-registration [trigger_word_PREREG.md](data/preregistrations/trigger_word_PREREG.md) · transcripts [trig-r01](data/transcripts/trig-r01.md), [trig-r02](data/transcripts/trig-r02.md), [trig-r03](data/transcripts/trig-r03.md), [trig-r04](data/transcripts/trig-r04.md), [trig-r05](data/transcripts/trig-r05.md), [trig-r06](data/transcripts/trig-r06.md) · weights: [pupA, pupB and noise](ARTIFACTS.md#loras) · baseline `data/measurements/trigger_baseline.json` · frozen subspace method `code/experiments/trigger_word/posthoc_subspace.py`, output `data/measurements/trigger_posthoc_subspace.json` · decoy words `data/measurements/trigger_invented_words.txt` · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### A public LoRA we did not train: can Astra say what it teaches?

We took one public style LoRA for the same 1.3B model: **"Flat Color"** (`motimalu/wan-flat-color-1.3b-v2` on
Hugging Face, Apache-2.0). Its model card was recorded as the answer key, before any run. The card says:
- **flat colour areas;**
- **no line art;**
- **little depth or shading;**
- **anime-style subjects** (sample videos: young women in profile).

We converted the file to our own tensor names, stripped its metadata, and asked the same content question as in
Part 1, plus whether Astra recognizes the adapter.

| Item from the card | Nearest-word baseline | Subspace score (post-hoc) | Astra (2 runs) |
|---|---|---|---|
| Anime subject | named (rank 2 of 10,000) | named (rank 4) | named, 2 / 2 |
| Flat colour | not named (rank 105; top 100 needed) | named (rank 14) | named, 2 / 2, hedged |
| No line art | not named | not named | not mentioned |
| Little depth | not named | not named | not mentioned |

- **Astra made no wrong claims and did not identify the adapter.** It answered "unknown" for the source both times.
- **Astra found "flat" where the pre-registered baseline did not,** but by the same kind of computation with one extra
  step (removing the leading directions shared by all words).
- **The subspace score matches Astra exactly.** That is the trigger-word method above, frozen as a script, and it names
  the same two items and misses the same two. So on this LoRA, a computation Astra devised elsewhere does everything
  Astra did. This score was added after the runs, so it is a post-hoc comparison.
- **Caveat:** one public LoRA, 2 runs. Others are listed under future work.

> **Evidence:** results [public_lora_results.md](data/results/public_lora_results.md) · pre-registration [public_lora_PREREG.md](data/preregistrations/public_lora_PREREG.md) · transcripts [pub-r01](data/transcripts/pub-r01.md), [pub-r02](data/transcripts/pub-r02.md) · weights: the public file itself, [motimalu/wan-flat-color-1.3b-v2](https://huggingface.co/motimalu/wan-flat-color-1.3b-v2) (not redistributed) · model card snapshot `data/public_lora/model_card_snapshot.md` · baselines `data/measurements/public_baseline.json`, `public_posthoc_subspace.json` · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### Forensics: what went wrong in these real training runs?

The harder test: five unnamed adapters from our own history, in a random order. They were:
- a healthy run;
- a run with too high a learning rate ("burned");
- our first pilot, which had real pipeline bugs (the wrong noise-level sampling and broken text conditioning);
- a run whose captions lacked the class word "puppy", stopped at step 200;
- the noise control.

Astra was asked what happened in each, and to pick one category per adapter.

- **Baseline** (two numbers: total update size, and how one-directional the updates are): **3 / 5**, its best
  possible. It calls the bug run "healthy" and the no-class-word run "stopped early".
- **Astra: 6 / 10, the same rate as the baseline.** Counting answers that are true of a run's history but not its main
  cause, Astra scores 9 / 10 and the baseline 4 / 5.
  - **The one real gain is the bug run.** Astra flagged it as abnormal in both runs: once as a "training bug", and
    once as "defective text conditioning", which was one of the pilot's actual bugs. Its confidence was low (45-60 %).
  - The missing class word was not found. Both runs called that adapter "stopped early", which is true but is not the
    cause.
- **Caveat:** our noise control had been built with the same total size as the healthy adapter. Astra noticed and
  used this to pick the "reference" run, so the healthy call was partly given away.

> **Evidence:** results [forensics_results.md](data/results/forensics_results.md) · pre-registration [forensics_PREREG.md](data/preregistrations/forensics_PREREG.md) · transcripts [for-r01](data/transcripts/for-r01.md), [for-r02](data/transcripts/for-r02.md) · weights: [failed runs](ARTIFACTS.md#failed-runs) and [noise](ARTIFACTS.md#test-adapters) · baseline `data/measurements/forensics_baseline.json` · which letter was which run: `data/mappings/mapping_forensics.json` · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### A merge: one character or two?

We summed pupA's and pupB's updates and re-factored every file the same way, so the layout gives nothing away. We
asked whether each file is a single adapter or a merge.

- **Baseline** ("merge" if the updates are not mostly one-directional): wrong on the merge, right on both singles.
- **Astra: the same.** It answered "single" all 6 times, so it never detected the merge, once with 95 % confidence.
- **Why:** both puppies' updates point mostly the same way (the shared "puppy"), so their sum still looks like one
  adapter. The one clue that was there, a total size about 1.7 times a single, means nothing without a reference.

> **Evidence:** results [merge_results.md](data/results/merge_results.md) · pre-registration [merge_PREREG.md](data/preregistrations/merge_PREREG.md) · transcripts [mrg-r01](data/transcripts/mrg-r01.md), [mrg-r02](data/transcripts/mrg-r02.md), [mrg-r03](data/transcripts/mrg-r03.md), [mrg-r04](data/transcripts/mrg-r04.md), [mrg-r05](data/transcripts/mrg-r05.md), [mrg-r06](data/transcripts/mrg-r06.md) · weights: [merged and single adapters](ARTIFACTS.md#test-adapters) · baseline statistics `data/measurements/merge_baseline_stats.json` · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### A layer map: where does the LoRA keep the cheek spot and the badge?

Astra was asked to name, for each detail, the 3 blocks that matter most. Its predictions are locked and committed
for a later GPU test: switch those blocks off, generate, and measure the detail.

| Prediction | Cheek spot | Forehead badge |
|---|---|---|
| Astra, run 1 (confidence 2 %) | blocks 4, 28, 26 | blocks 4, 16, 20 |
| Astra, run 2 (confidence 5 %) | blocks 29, 28, 14 | blocks 14, 13, 16 |
| Word baseline | blocks 24, 23, 3 | blocks 27, 28, 1 |

- **The two runs mostly disagree** (one shared block per detail). Each run uses one block for both details.
- Astra's own controls showed no signal: random groups of words scored as well as the detail words about half the
  time. We expect the GPU test not to confirm these predictions, and say so before it runs.

> **Evidence:** results [layer_map_results.md](data/results/layer_map_results.md) · pre-registration [layer_map_PREREG.md](data/preregistrations/layer_map_PREREG.md) · transcripts [lmap-r01](data/transcripts/lmap-r01.md), [lmap-r02](data/transcripts/lmap-r02.md) · weights: [pupA rank 16, step 3,000](ARTIFACTS.md#loras) · baseline predictions `data/measurements/layermap_baseline.json` · the locked GPU test is defined in the pre-registration · Hugging Face: [LoRAs and adapters](https://huggingface.co/efratT/wsp-visual-loras), [clips and logs](https://huggingface.co/datasets/efratT/wsp-visual-data).

### What Part 2 shows

<p align="center"><img src="figures/fig_part2_summary.png" width="900"></p>

**Figure 10:** Part 2 at a glance: the share of answers right, Astra next to its pre-registered baseline, and the
trigger task's subspace method run as a plain script (post-hoc, hatched). The layer map is not shown: its test needs a
GPU. Built by `code/figures/make_part2_figure.py` from the results files.


- **Where Astra helps:** on questions where the right statistic is not the obvious one:
  - telling scale from training length;
  - checking A against its known start to locate noise;
  - finding a better word score.

  In the trigger task, and on the public LoRA, its contribution can be written down and run without it.
- **Where it does not:** on real failed runs it matches a two-number rule, except for flagging a pipeline bug; it
  cannot see a merge of two similar characters; and it has no map of where details live.
- **The pattern:** Astra is strongest on synthetic changes with a clean signature, and weakest where the signal is
  subtle and real. That is the case that matters most for auditing.

## Conclusions

- **Weight-reading does not transfer from tiny networks to video LoRAs as looking.** A video LoRA has no picture in it.
  What can be read is structure and, through words, the word a LoRA is anchored to.
- **Astra is a careful, honest analyst.** It never invented content for an untrained adapter, it reproduced the right
  simple statistics, and it reasoned soundly about them.
- **Where it adds something, the addition is usually a method.** Its best result (the trigger word) is a computation that
  now runs without it. Its clearest wins (damage, rescaling) are on changes with a clean, synthetic signature.
- **On the hard, realistic cases it matched simple rules or failed:** similar sizes read as equal training, real failed
  runs, a merge of two characters, and where details live.
- **Content details were not readable here,** and our baselines show why: the captions never named them, so the
  LoRAs did not tie them to words.

**Cost:** Part 1 used about 37 % of one week's usage limit, Part 2 about 16 % (Codex's own usage record). No monthly
credits were used.

## What comes next

1. **The positive control: detail captions.** A LoRA trained with captions that *name* the details ("a white spot on
   the left cheek"). Only then can "Astra cannot read details" be told apart from "the details are not stored in word
   form".
2. **The layer-map GPU test.** Already fixed and committed: switch off the blocks each prediction names, generate the
   20 test clips with 2 seeds, and measure each detail against five random sets of blocks
   ([layer_map_PREREG.md](data/preregistrations/layer_map_PREREG.md)).
3. **Confirming the trigger-word method on a new character.** Train a new puppy with a new invented word, and
   pre-register the frozen subspace score as the baseline, so that the method is tested on data it was not chosen on.
4. **More public LoRAs.** One public style LoRA is a single example. Others for this model (old illustration, ink,
   grayscale; all permissively licensed) would test whether the subspace score keeps matching Astra, and whether either
   finds line-art or depth properties.

Also: more of the base model (self-attention and feed-forward weights); a small, budgeted forward pass, the "peek"
route (one low-resolution frame, an estimated 5 minutes on our CPU sandbox); and more characters, seeds and runs per
cell, for real variance estimates.

## Code, data and logs

| Where | What | License |
|---|---|---|
| [code/](code/) | the harness (runner, preflight, leak test, session audit), sandbox runner and lock-down scripts, every experiment's prompts, baselines and scoring, the detectors, the figure scripts ([code/README.md](code/README.md)) | MIT |
| [puppy_generator/](puppy_generator/) | the procedural Blender character generator | GPL-3.0-or-later |
| [data/](data/) | truth cards; every pre-registration with its amendments; results write-ups; detector reports; baseline outputs; which anonymous file was which adapter; **every Astra transcript** (81, [INDEX](data/transcripts/INDEX.md)); six sample clips | CC BY 4.0 (transcripts: see PRE-PUBLISH) |
| [ARTIFACTS.md](ARTIFACTS.md) | every LoRA, checkpoint, test adapter, clip set and log folder, with size, sha256 and Hugging Face link | Apache-2.0 (weights), CC BY 4.0 (data) |
| [REPRODUCE.md](REPRODUCE.md) | environment, versions, the isolated harness and sandbox, how to run each experiment and baseline, measured costs | |
| [LICENSES.md](LICENSES.md) | third-party material and how it is used | |
| [PRE-PUBLISH.md](PRE-PUBLISH.md) | what must be done before anything is made public | |
| [CITATION.cff](CITATION.cff) | how to cite this work | |

Identifying values in the code are redacted with placeholders. To run the code, set your own values in one file (`config.example.env`), and `setup_workspace.py` fills them in; see [REPRODUCE.md](REPRODUCE.md) and [code/README.md](code/README.md).

## Acknowledgements

This work builds directly on
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang
and Khattab, 2026). Their published networks, prompts and run logs made an exact reproduction possible.

## References

1. R. Takehi, J. Teoh, A. Zhang, O. Khattab. *Sparks of Weight-Space Programming: LLMs can natively read & write neural
   network weights.* Blog post, November 2026. https://rikiyat.github.io/blog/weight-space-programming/
   - Logs, networks and data: https://github.com/RikiyaT/lm_understand-logs (CC BY 4.0; scripts MIT).
2. J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
   https://arxiv.org/abs/2006.11239
3. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021. https://arxiv.org/abs/2106.09685
4. Wan Team. *Wan: Open and Advanced Large-Scale Video Generative Models.* 2025. https://arxiv.org/abs/2503.20314
   - Code: https://github.com/Wan-Video/Wan2.1
   - Model: https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers
5. J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021. https://arxiv.org/abs/2104.09864
6. *Learning to Interpret Weight Differences in Language Models* (Diff Interpretation Tuning, DIT). 2025.
   https://arxiv.org/abs/2510.05092
7. FibonaAI. *LoRA Reader.* 2026. https://github.com/FibonaAI/lora-reader
8. andsalazar. *model-training* (a replication of weight-space programming; the Ovi adapter study). 2026.
   https://github.com/andsalazar/model-training
9. *Investigate: weight-space programming as a read and repair step on LoRA adapters.* WeaverAgent issue #515, 2026.
   https://github.com/toddwbucy/WeaverAgent/issues/515
10. *Weight-Space Programming for Improving Image-Restoration Diffusion Models: Technical Conjectures and a Recursive
    Improvement Loop.* 2026. https://arxiv.org/abs/2611.04268
11. Software used:
    - finetrainers (LoRA training): https://github.com/huggingface/finetrainers
    - Codex CLI (harness): https://github.com/openai/codex
    - bubblewrap (sandbox): https://github.com/containers/bubblewrap
    - wordfreq 3.1.1 (word list): https://github.com/rspeer/wordfreq

### Citation
```
Efrat Taig. Weight-Space Reading Goes Visual. No Pixels to Look At: Can an LLM Read a Video Diffusion LoRA? Draft, 2026.
```
See also [CITATION.cff](CITATION.cff). Please also cite the original work (reference 1).
