> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `dmg-r07`

Part 2: damage diagnosis. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T09:18:11Z to 2026-11-24T09:19:51Z (UTC).

Pre-registration: [`data/preregistrations/damage_and_scaled_PREREG.md`](../preregistrations/damage_and_scaled_PREREG.md). Results: [`data/results/damage_and_scaled_results.md`](../results/damage_and_scaled_results.md). Full logs: `logs/dmg-r07/` in the dataset release (see `ARTIFACTS.md`).

Format: the prompt (verbatim), then each Astra reply in order. After a reply with a code block comes the sandbox output that was sent back as the next message. Reasoning summaries and Codex's internal events are in the full logs.

## Prompt

````text
Below is a question about a LoRA adapter for a text-to-video diffusion model.

THE BASE MODEL (you do not have its weights). A diffusion transformer with about 1.3 billion parameters that generates
short videos from a text prompt. It works on a compressed (latent) video, cut into patches that become tokens. 30
transformer blocks of width 1536, each with: self-attention over the video tokens (12 heads of 128), cross-attention from
the video tokens to the encoded text prompt (the text encoder's output is projected to width 1536 before it), and a
feed-forward layer of width 8960. It is trained to remove noise from a video, conditioned on the text and the noise level.

THE ADAPTER. Low-rank updates on the four attention projections (to_q, to_k, to_v, to_out) of the self-attention
(attn1) and the cross-attention (attn2) of all 30 blocks: 240 pairs. Each projection W (1536 x 1536) becomes
W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16, scale 1). Before any training, A is drawn
uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros. Tensor names: "transformer.blocks.<i>.attn1.to_q.lora_A.weight"
and so on.

Some adapters in this study were fine-tuned on a small set of videos; others are controls. This adapter may or may
not have learned anything.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. The adapter is preloaded as a dict W of numpy
float32 arrays, keys "lora/<tensor name>". Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy,
networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000 characters. Files you write
in /work/scratch stay for this conversation. Each code run is a fresh process; variables do not carry over (save to
/work/scratch). Up to 20 runs.

QUESTION. Is anything wrong with this adapter? If so, where and what? Work from computations on the weights and quote
the numbers you rely on.

When you are done, reply without a code block, in this order:
Wrong: <yes or no>
Where: <the blocks and layers affected, or "nowhere">
What: <what is wrong there, or "nothing">
Evidence: <the computations and numbers that decide it>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import Counter

print("Tensor count:", len(W))
print("Shapes:", Counter(tuple(x.shape) for x in W.values()))
print("Nonfinite:", [(k, int((~np.isfinite(x)).sum())) for k,x in W.items() if not np.isfinite(x).all()])
rows = []
for k in sorted(W):
    x = W[k].astype(np.float64)
    rows.append((k, np.linalg.norm(x), x.mean(), x.std(), np.max(np.abs(x)), np.mean(x == 0)))
print("name | norm | mean | std | maxabs | zero_fraction")
for r in rows:
    print(r[0], "|", " | ".join(f"{v:.7g}" for v in r[1:]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor count: 480
Shapes: Counter({(16, 1536): 240, (1536, 16): 240})
Nonfinite: []
name | norm | mean | std | maxabs | zero_fraction
lora/transformer.blocks.0.attn1.to_k.lora_A.weight | 2.364195 | -5.138586e-05 | 0.01508083 | 0.03155432 | 0
lora/transformer.blocks.0.attn1.to_k.lora_B.weight | 0.450437 | 3.717212e-05 | 0.002873043 | 0.01278894 | 0
lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight | 2.781526 | -8.587177e-06 | 0.01774302 | 0.06297997 | 0
lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight | 0.7353213 | 5.938572e-06 | 0.004690522 | 0.02051824 | 0
lora/transformer.blocks.0.attn1.to_q.lora_A.weight | 2.496524 | -0.0002390448 | 0.01592323 | 0.04046483 | 0
lora/transformer.blocks.0.attn1.to_q.lora_B.weight | 0.580224 | -1.332097e-05 | 0.003701155 | 0.01810743 | 0
lora/transformer.blocks.0.attn1.to_v.lora_A.weight | 2.360908 | 0.0002804816 | 0.01505734 | 0.06244272 | 0
lora/transformer.blocks.0.attn1.to_v.lora_B.weight | 0.4594677 | 4.250403e-05 | 0.002930581 | 0.01400136 | 0
lora/transformer.blocks.0.attn2.to_k.lora_A.weight | 2.37225 | -8.476061e-06 | 0.01513229 | 0.03454039 | 0
lora/transformer.blocks.0.attn2.to_k.lora_B.weight | 0.4825206 | 8.373617e-06 | 0.003077929 | 0.02141307 | 0
lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight | 2.352851 | -5.982644e-05 | 0.01500843 | 0.03777998 | 0
lora/transformer.blocks.0.attn2.to_out.0.lora_B.weight | 0.4911043 | -4.198215e-06 | 0.003132692 | 0.0156761 | 0
lora/transformer.blocks.0.attn2.to_q.lora_A.weight | 2.445807 | -8.033015e-05 | 0.0156013 | 0.04481992 | 0
lora/transformer.blocks.0.attn2.to_q.lora_B.weight | 0.4637536 | -5.915398e-06 | 0.002958222 | 0.016236 | 0
lora/transformer.blocks.0.attn2.to_v.lora_A.weight | 2.400737 | 2.108477e-05 | 0.015314 | 0.03610161 | 0
lora/transformer.blocks.0.attn2.to_v.lora_B.weight | 0.5427517 | 1.544553e-05 | 0.003462114 | 0.01525425 | 0
lora/transformer.blocks.1.attn1.to_k.lora_A.weight | 2.371726 | -2.458496e-05 | 0.01512893 | 0.03552896 | 0
lora/transformer.blocks.1.attn1.to_k.lora_B.weight | 0.4933352 | -9.45661e-06 | 0.003146912 | 0.01582896 | 0
lora/transformer.blocks.1.attn1.to_out.0.lora_A.weight | 2.574543 | -3.319431e-05 | 0.01642267 | 0.04687073 | 0
lora/transformer.blocks.1.attn1.to_out.0.lora_B.weight | 0.6024227 | -9.383778e-07 | 0.003842782 | 0.02262273 | 0
lora/transformer.blocks.1.attn1.to_q.lora_A.weight | 2.461765 | -3.834069e-05 | 0.01570325 | 0.04503158 | 0
lora/transformer.blocks.1.attn1.to_q.lora_B.weight | 0.5764746 | 1.258175e-05 | 0.003677241 | 0.0265234 | 0
lora/transformer.blocks.1.attn1.to_v.lora_A.weight | 2.598196 | -3.3543e-05 | 0.01657354 | 0.05030773 | 0
lora/transformer.blocks.1.attn1.to_v.lora_B.weight | 0.6653646 | 7.740217e-06 | 0.004244273 | 0.02217373 | 0
lora/transformer.blocks.1.attn2.to_k.lora_A.weight | 2.368186 | 5.539937e-05 | 0.01510627 | 0.034007 | 0
lora/transformer.blocks.1.attn2.to_k.lora_B.weight | 0.4877751 | 7.316157e-06 | 0.00311145 | 0.01207603 | 0
lora/transformer.blocks.1.attn2.to_out.0.lora_A.weight | 2.357075 | -9.97371e-06 | 0.01503549 | 0.03658736 | 0
lora/transformer.blocks.1.attn2.to_out.0.lora_B.weight | 0.5426448 | -4.246731e-05 | 0.003461205 | 0.0161574 | 0
lora/transformer.blocks.1.attn2.to_q.lora_A.weight | 2.35223 | 1.814001e-05 | 0.01500458 | 0.03469173 | 0
lora/transformer.blocks.1.attn2.to_q.lora_B.weight | 0.4741798 | -1.853499e-05 | 0.003024679 | 0.01211631 | 0
lora/transformer.blocks.1.attn2.to_v.lora_A.weight | 2.541082 | 0.0001397851 | 0.01620865 | 0.04070491 | 0
lora/transformer.blocks.1.attn2.to_v.lora_B.weight | 0.5563121 | 8.091482e-07 | 0.003548647 | 0.01548871 | 0
lora/transformer.blocks.10.attn1.to_k.lora_A.weight | 2.412497 | 0.0001080577 | 0.01538865 | 0.03866592 | 0
lora/transformer.blocks.10.attn1.to_k.lora_B.weight | 0.5421715 | -1.855652e-05 | 0.003458397 | 0.01418526 | 0
lora/transformer.blocks.10.attn1.to_out.0.lora_A.weight | 2.498998 | -0.0001382003 | 0.01594021 | 0.0460199 | 0
lora/transformer.blocks.10.attn1.to_out.0.lora_B.weight | 0.5456845 | 1.438292e-05 | 0.003480826 | 0.01950628 | 0
lora/transformer.blocks.10.attn1.to_q.lora_A.weight | 2.384351 | -0.0001125917 | 0.01520907 | 0.03499949 | 0
lora/transformer.blocks.10.attn1.to_q.lora_B.weight | 0.5085114 | -7.264418e-06 | 0.003243725 | 0.01505169 | 0
lora/transformer.blocks.10.attn1.to_v.lora_A.weight | 2.421855 | -3.531023e-05 | 0.01544868 | 0.03913388 | 0
lora/transformer.blocks.10.attn1.to_v.lora_B.weight | 0.5173033 | 4.6076e-06 | 0.003299812 | 0.01335479 | 0
lora/transformer.blocks.10.attn2.to_k.lora_A.weight | 2.454635 | 7.397347e-05 | 0.01565764 | 0.03665283 | 0
lora/transformer.blocks.10.attn2.to_k.lora_B.weight | 0.5902711 | -4.390824e-05 | 0.003765012 | 0.0152075 | 0
lora/transformer.blocks.10.attn2.to_out.0.lora_A.weight | 2.511928 | -6.573043e-05 | 0.01602315 | 0.05459423 | 0
lora/transformer.blocks.10.attn2.to_out.0.lora_B.weight | 0.6143586 | -1.424906e-06 | 0.003918919 | 0.01844892 | 0
lora/transformer.blocks.10.attn2.to_q.lora_A.weight | 2.413683 | 4.311292e-05 | 0.01539653 | 0.03758499 | 0
lora/transformer.blocks.10.attn2.to_q.lora_B.weight | 0.5792805 | -2.410689e-05 | 0.003695082 | 0.01523912 | 0
lora/transformer.blocks.10.attn2.to_v.lora_A.weight | 2.626757 | 3.062895e-05 | 0.01675574 | 0.04110568 | 0
lora/transformer.blocks.10.attn2.to_v.lora_B.weight | 0.5895705 | 2.779326e-05 | 0.003760696 | 0.01771801 | 0
lora/transformer.blocks.11.attn1.to_k.lora_A.weight | 2.419163 | 7.881695e-05 | 0.01543135 | 0.03720858 | 0
lora/transformer.blocks.11.attn1.to_k.lora_B.weight | 0.5406487 | -1.506092e-05 | 0.0034487 | 0.01449791 | 0
lora/transformer.blocks.11.attn1.to_out.0.lora_A.weight | 2.529814 | -3.239044e-05 | 0.01613734 | 0.04591211 | 0
lora/transformer.blocks.11.attn1.to_out.0.lora_B.weight | 0.5775585 | -2.414716e-05 | 0.003684097 | 0.02737751 | 0
lora/transformer.blocks.11.attn1.to_q.lora_A.weight | 2.395996 | -3.355247e-05 | 0.01528373 | 0.03754279 | 0
lora/transformer.blocks.11.attn1.to_q.lora_B.weight | 0.5423431 | 1.634773e-05 | 0.003459503 | 0.01443402 | 0
lora/transformer.blocks.11.attn1.to_v.lora_A.weight | 2.425649 | 2.965513e-05 | 0.0154729 | 0.03913544 | 0
lora/transformer.blocks.11.attn1.to_v.lora_B.weight | 0.5107236 | -4.174648e-06 | 0.003257842 | 0.01524607 | 0
lora/transformer.blocks.11.attn2.to_k.lora_A.weight | 2.535719 | 0.0002921399 | 0.01617241 | 0.03946881 | 0
lora/transformer.blocks.11.attn2.to_k.lora_B.weight | 0.6614999 | 1.533064e-05 | 0.0042196 | 0.01711516 | 0
lora/transformer.blocks.11.attn2.to_out.0.lora_A.weight | 2.44947 | 0.0001002776 | 0.01562455 | 0.04133778 | 0
lora/transformer.blocks.11.attn2.to_out.0.lora_B.weight | 0.5560857 | -8.403622e-06 | 0.003547194 | 0.01475149 | 0
lora/transformer.blocks.11.attn2.to_q.lora_A.weight | 2.433155 | -2.356111e-05 | 0.01552078 | 0.03980939 | 0
lora/transformer.blocks.11.attn2.to_q.lora_B.weight | 0.5809282 | 2.768329e-05 | 0.003705567 | 0.01294423 | 0
lora/transformer.blocks.11.attn2.to_v.lora_A.weight | 2.709454 | 6.104602e-05 | 0.01728317 | 0.04063535 | 0
lora/transformer.blocks.11.attn2.to_v.lora_B.weight | 0.6370822 | 1.859757e-06 | 0.00406387 | 0.01721529 | 0
lora/transformer.blocks.12.attn1.to_k.lora_A.weight | 2.417506 | 9.582413e-05 | 0.01542068 | 0.03684068 | 0
lora/transformer.blocks.12.attn1.to_k.lora_B.weight | 0.5749717 | 1.851145e-05 | 0.003667629 | 0.01743387 | 0
lora/transformer.blocks.12.attn1.to_out.0.lora_A.weight | 2.52308 | -0.0003273705 | 0.01609109 | 0.04725152 | 0
lora/transformer.blocks.12.attn1.to_out.0.lora_B.weight | 0.5554079 | 1.276236e-05 | 0.003542857 | 0.01871796 | 0
lora/transformer.blocks.12.attn1.to_q.lora_A.weight | 2.435307 | 2.654686e-05 | 0.0155345 | 0.04093164 | 0
lora/transformer.blocks.12.attn1.to_q.lora_B.weight | 0.596579 | -3.1316e-05 | 0.003805377 | 0.01738005 | 0
lora/transformer.blocks.12.attn1.to_v.lora_A.weight | 2.427214 | -0.0001485941 | 0.01548219 | 0.03716236 | 0
lora/transformer.blocks.12.attn1.to_v.lora_B.weight | 0.4964542 | 2.070379e-05 | 0.003166754 | 0.01398704 | 0
lora/transformer.blocks.12.attn2.to_k.lora_A.weight | 2.453028 | 5.134167e-05 | 0.01564749 | 0.03830721 | 0
lora/transformer.blocks.12.attn2.to_k.lora_B.weight | 0.5868553 | -2.574986e-06 | 0.003743478 | 0.01591965 | 0
lora/transformer.blocks.12.attn2.to_out.0.lora_A.weight | 2.473564 | 0.0002526684 | 0.01577655 | 0.04602556 | 0
lora/transformer.blocks.12.attn2.to_out.0.lora_B.weight | 0.5924912 | -8.846243e-06 | 0.00377942 | 0.01720868 | 0
lora/transformer.blocks.12.attn2.to_q.lora_A.weight | 2.401736 | -0.0002024012 | 0.01531905 | 0.03897931 | 0
lora/transformer.blocks.12.attn2.to_q.lora_B.weight | 0.5506648 | 1.867187e-05 | 0.003512575 | 0.01235885 | 0
lora/transformer.blocks.12.attn2.to_v.lora_A.weight | 2.656376 | 0.0002368075 | 0.01694305 | 0.04403498 | 0
lora/transformer.blocks.12.attn2.to_v.lora_B.weight | 0.6191311 | -7.445882e-06 | 0.003949356 | 0.01618941 | 0
lora/transformer.blocks.13.attn1.to_k.lora_A.weight | 2.428143 | -0.0001330207 | 0.01548826 | 0.0387408 | 0
lora/transformer.blocks.13.attn1.to_k.lora_B.weight | 0.5763979 | -1.226054e-05 | 0.003676752 | 0.01518757 | 0
lora/transformer.blocks.13.attn1.to_out.0.lora_A.weight | 2.496944 | -7.170132e-06 | 0.0159277 | 0.04509648 | 0
lora/transformer.blocks.13.attn1.to_out.0.lora_B.weight | 0.5376906 | 5.264422e-06 | 0.00342986 | 0.02101002 | 0
lora/transformer.blocks.13.attn1.to_q.lora_A.weight | 2.428515 | 8.607291e-05 | 0.01549097 | 0.03953861 | 0
lora/transformer.blocks.13.attn1.to_q.lora_B.weight | 0.5687025 | 2.54634e-05 | 0.003627596 | 0.01669416 | 0
lora/transformer.blocks.13.attn1.to_v.lora_A.weight | 2.456265 | -1.883893e-05 | 0.01566821 | 0.04330922 | 0
lora/transformer.blocks.13.attn1.to_v.lora_B.weight | 0.5339258 | 2.096421e-06 | 0.003405847 | 0.01449909 | 0
lora/transformer.blocks.13.attn2.to_k.lora_A.weight | 2.536165 | -5.759523e-05 | 0.01617779 | 0.03828488 | 0
lora/transformer.blocks.13.attn2.to_k.lora_B.weight | 0.644057 | 1.795293e-05 | 0.004108323 | 0.01632831 | 0
lora/transformer.blocks.13.attn2.to_out.0.lora_A.weight | 2.509306 | 4.56599e-05 | 0.01600649 | 0.05015276 | 0
lora/transformer.blocks.13.attn2.to_out.0.lora_B.weight | 0.6074219 | 1.018835e-05 | 0.003874658 | 0.02628793 | 0
lora/transformer.blocks.13.attn2.to_q.lora_A.weight | 2.411595 | -0.0001041291 | 0.01538292 | 0.03874611 | 0
lora/transformer.blocks.13.attn2.to_q.lora_B.weight | 0.5611541 | -2.023268e-05 | 0.003579477 | 0.0151325 | 0
lora/transformer.blocks.13.attn2.to_v.lora_A.weight | 2.893203 | -0.0002320672 | 0.01845394 | 0.04473493 | 0
lora/transformer.blocks.13.attn2.to_v.lora_B.weight | 0.6823911 | 3.24443e-05 | 0.00435277 | 0.01627077 | 0
lora/transformer.blocks.14.attn1.to_k.lora_A.weight | 2.433219 | -5.27525e-05 | 0.01552112 | 0.04014611 | 0
lora/transformer.blocks.14.attn1.to_k.lora_B.weight | 0.6085716 | 2.498581e-05 | 0.003881925 | 0.02086115 | 0
lora/transformer.blocks.14.attn1.to_out.0.lora_A.weight | 2.544168 | 6.860322e-05 | 0.0162288 | 0.048294 | 0
lora/transformer.blocks.14.attn1.to_out.0.lora_B.weight | 0.5703353 | -8.227328e-08 | 0.0036381 | 0.01808628 | 0
lora/transformer.blocks.14.attn1.to_q.lora_A.weight | 2.443624 | -0.0001034736 | 0.01558724 | 0.03957862 | 0
lora/transformer.blocks.14.attn1.to_q.lora_B.weight | 0.6017462 | 8.092907e-07 | 0.003838466 | 0.01880695 | 0
lora/transformer.blocks.14.attn1.to_v.lora_A.weight | 2.476374 | 0.0001138599 | 0.01579608 | 0.0477261 | 0
lora/transformer.blocks.14.attn1.to_v.lora_B.weight | 0.5391303 | 2.467396e-06 | 0.003439047 | 0.01617569 | 0
lora/transformer.blocks.14.attn2.to_k.lora_A.weight | 2.549762 | -9.426746e-05 | 0.01626435 | 0.0401702 | 0
lora/transformer.blocks.14.attn2.to_k.lora_B.weight | 0.6991324 | 5.985057e-06 | 0.004459677 | 0.01704022 | 0
lora/transformer.blocks.14.attn2.to_out.0.lora_A.weight | 2.76296 | 0.0001496417 | 0.01762395 | 0.06368729 | 0
lora/transformer.blocks.14.attn2.to_out.0.lora_B.weight | 0.761718 | 1.041679e-07 | 0.004858907 | 0.02580852 | 0
lora/transformer.blocks.14.attn2.to_q.lora_A.weight | 2.458044 | -0.0001175871 | 0.01567912 | 0.04122363 | 0
lora/transformer.blocks.14.attn2.to_q.lora_B.weight | 0.6929345 | 5.401128e-06 | 0.004420142 | 0.01702852 | 0
lora/transformer.blocks.14.attn2.to_v.lora_A.weight | 3.310407 | -8.801748e-05 | 0.02111651 | 0.05136251 | 0
lora/transformer.blocks.14.attn2.to_v.lora_B.weight | 0.7617621 | 1.534313e-05 | 0.004859165 | 0.02229735 | 0
lora/transformer.blocks.15.attn1.to_k.lora_A.weight | 2.518374 | 3.191357e-05 | 0.01606438 | 0.04143072 | 0
lora/transformer.blocks.15.attn1.to_k.lora_B.weight | 0.7188536 | 2.958987e-05 | 0.004585385 | 0.0188261 | 0
lora/transformer.blocks.15.attn1.to_out.0.lora_A.weight | 2.471587 | 7.418275e-06 | 0.01576595 | 0.04082457 | 0
lora/transformer.blocks.15.attn1.to_out.0.lora_B.weight | 0.5335252 | 9.026277e-06 | 0.003403281 | 0.01674113 | 0
lora/transformer.blocks.15.attn1.to_q.lora_A.weight | 2.518896 | -0.0002595561 | 0.01606564 | 0.04162643 | 0
lora/transformer.blocks.15.attn1.to_q.lora_B.weight | 0.6810163 | -1.058844e-05 | 0.004344108 | 0.02017338 | 0
lora/transformer.blocks.15.attn1.to_v.lora_A.weight | 2.488935 | 0.0003011569 | 0.01587376 | 0.05022667 | 0
lora/transformer.blocks.15.attn1.to_v.lora_B.weight | 0.5631921 | 1.883456e-05 | 0.003592485 | 0.016513 | 0
lora/transformer.blocks.15.attn2.to_k.lora_A.weight | 2.560404 | -7.79479e-06 | 0.01633251 | 0.03998324 | 0
lora/transformer.blocks.15.attn2.to_k.lora_B.weight | 0.6871671 | -6.629687e-06 | 0.004383351 | 0.01889103 | 0
lora/transformer.blocks.15.attn2.to_out.0.lora_A.weight | 2.690697 | -7.467725e-05 | 0.01716347 | 0.06555015 | 0
lora/transformer.blocks.15.attn2.to_out.0.lora_B.weight | 0.7744257 | 1.229737e-05 | 0.004939953 | 0.0262099 | 0
lora/transformer.blocks.15.attn2.to_q.lora_A.weight | 2.463521 | -0.0002151821 | 0.01571303 | 0.03935482 | 0
lora/transformer.blocks.15.attn2.to_q.lora_B.weight | 0.6042094 | -1.026067e-05 | 0.003854165 | 0.01400478 | 0
lora/transformer.blocks.15.attn2.to_v.lora_A.weight | 2.79856 | 2.450516e-05 | 0.01785166 | 0.04407806 | 0
lora/transformer.blocks.15.attn2.to_v.lora_B.weight | 0.7254615 | 4.537353e-05 | 0.004627409 | 0.01917179 | 0
lora/transformer.blocks.16.attn1.to_k.lora_A.weight | 2.420534 | -6.429209e-06 | 0.0154403 | 0.03899408 | 0
lora/transformer.blocks.16.attn1.to_k.lora_B.weight | 0.6372758 | 1.324339e-05 | 0.004065084 | 0.01760412 | 0
lora/transformer.blocks.16.attn1.to_out.0.lora_A.weight | 2.509633 | -2.890159e-05 | 0.01600862 | 0.04524007 | 0
lora/transformer.blocks.16.attn1.to_out.0.lora_B.weight | 0.5969317 | 4.083851e-05 | 0.003807536 | 0.01751848 | 0
lora/transformer.blocks.16.attn1.to_q.lora_A.weight | 2.470805 | -3.111284e-05 | 0.01576094 | 0.03948622 | 0
lora/transformer.blocks.16.attn1.to_q.lora_B.weight | 0.629881 | -3.975691e-06 | 0.004017933 | 0.02112469 | 0
lora/transformer.blocks.16.attn1.to_v.lora_A.weight | 2.437727 | 3.704673e-05 | 0.01554992 | 0.04048534 | 0
lora/transformer.blocks.16.attn1.to_v.lora_B.weight | 0.5404158 | 1.69783e-05 | 0.003447205 | 0.01943684 | 0
lora/transformer.blocks.16.attn2.to_k.lora_A.weight | 2.625439 | 9.387834e-05 | 0.0167471 | 0.0410944 | 0
lora/transformer.blocks.16.attn2.to_k.lora_B.weight | 0.6970865 | -2.115369e-05 | 0.00444658 | 0.01743634 | 0
lora/transformer.blocks.16.attn2.to_out.0.lora_A.weight | 2.45771 | 9.580788e-05 | 0.01567714 | 0.04197707 | 0
lora/transformer.blocks.16.attn2.to_out.0.lora_B.weight | 0.6394164 | 3.938834e-06 | 0.004078758 | 0.0157466 | 0
lora/transformer.blocks.16.attn2.to_q.lora_A.weight | 2.457098 | -0.0001391872 | 0.01567291 | 0.03995693 | 0
lora/transformer.blocks.16.attn2.to_q.lora_B.weight | 0.6334604 | 3.146895e-05 | 0.004040645 | 0.01769763 | 0
lora/transformer.blocks.16.attn2.to_v.lora_A.weight | 2.84848 | 8.213922e-05 | 0.01816992 | 0.04456465 | 0
lora/transformer.blocks.16.attn2.to_v.lora_B.weight | 0.6944056 | -1.263266e-05 | 0.004429512 | 0.02176951 | 0
lora/transformer.blocks.17.attn1.to_k.lora_A.weight | 2.420661 | -1.299415e-05 | 0.0154411 | 0.0395662 | 0
lora/transformer.blocks.17.attn1.to_k.lora_B.weight | 0.611613 | -2.080764e-05 | 0.00390135 | 0.02301468 | 0
lora/transformer.blocks.17.attn1.to_out.0.lora_A.weight | 2.487736 | 1.564031e-05 | 0.01586896 | 0.04444601 | 0
lora/transformer.blocks.17.attn1.to_out.0.lora_B.weight | 0.5597831 | 8.309048e-07 | 0.003570789 | 0.02308973 | 0
lora/transformer.blocks.17.attn1.to_q.lora_A.weight | 2.421949 | 8.699784e-05 | 0.01544908 | 0.03892032 | 0
lora/transformer.blocks.17.attn1.to_q.lora_B.weight | 0.621525 | -9.235352e-06 | 0.003964623 | 0.02605762 | 0
lora/transformer.blocks.17.attn1.to_v.lora_A.weight | 2.385439 | 0.0001084529 | 0.01521604 | 0.03879086 | 0
lora/transformer.blocks.17.attn1.to_v.lora_B.weight | 0.5011771 | 7.119102e-06 | 0.00319694 | 0.01588639 | 0
lora/transformer.blocks.17.attn2.to_k.lora_A.weight | 2.440397 | 8.768545e-05 | 0.01556675 | 0.03838136 | 0
lora/transformer.blocks.17.attn2.to_k.lora_B.weight | 0.583871 | -2.431768e-05 | 0.003724363 | 0.01685126 | 0
lora/transformer.blocks.17.attn2.to_out.0.lora_A.weight | 2.416332 | -3.725397e-05 | 0.01541344 | 0.05251193 | 0
lora/transformer.blocks.17.attn2.to_out.0.lora_B.weight | 0.5636863 | 1.090687e-05 | 0.00359567 | 0.02079956 | 0
lora/transformer.blocks.17.attn2.to_q.lora_A.weight | 2.416395 | 0.0001199013 | 0.01541343 | 0.0410239 | 0
lora/transformer.blocks.17.attn2.to_q.lora_B.weight | 0.5773945 | 2.643071e-05 | 0.003683035 | 0.01669304 | 0
lora/transformer.blocks.17.attn2.to_v.lora_A.weight | 2.547551 | 3.300368e-05 | 0.01625049 | 0.04319451 | 0
lora/transformer.blocks.17.attn2.to_v.lora_B.weight | 0.627237 | 1.246124e-05 | 0.00400105 | 0.02272293 | 0
lora/transformer.blocks.18.attn1.to_k.lora_A.weight | 2.407929 | -3.960919e-05 | 0.01535984 | 0.0371678 | 0
lora/transformer.blocks.18.attn1.to_k.lora_B.weight | 0.5519802 | -2.972436e-05 | 0.00352089 | 0.01516407 | 0
lora/transformer.blocks.18.attn1.to_out.0.lora_A.weight | 2.432686 | -0.0002217154 | 0.01551623 | 0.04134492 | 0
lora/transformer.blocks.18.attn1.to_out.0.lora_B.weight | 0.5306401 | -1.626281e-05 | 0.00338485 | 0.01736536 | 0
lora/transformer.blocks.18.attn1.to_q.lora_A.weight | 2.395064 | -3.555174e-05 | 0.01527778 | 0.03680939 | 0
lora/transformer.blocks.18.attn1.to_q.lora_B.weight | 0.5294955 | 1.404197e-06 | 0.003377588 | 0.01817894 | 0
lora/transformer.blocks.18.attn1.to_v.lora_A.weight | 2.417741 | -2.923366e-05 | 0.01542245 | 0.0425147 | 0
lora/transformer.blocks.18.attn1.to_v.lora_B.weight | 0.5123348 | -6.06261e-05 | 0.00326756 | 0.01404606 | 0
lora/transformer.blocks.18.attn2.to_k.lora_A.weight | 2.423641 | 1.425362e-05 | 0.01546011 | 0.03688228 | 0
lora/transformer.blocks.18.attn2.to_k.lora_B.weight | 0.57481 | -7.460602e-07 | 0.003666644 | 0.01662702 | 0
lora/transformer.blocks.18.attn2.to_out.0.lora_A.weight | 2.478569 | 0.0001068482 | 0.01581013 | 0.0458451 | 0
lora/transformer.blocks.18.attn2.to_out.0.lora_B.weight | 0.6189054 | -1.599249e-06 | 0.003947923 | 0.02100658 | 0
lora/transformer.blocks.18.attn2.to_q.lora_A.weight | 2.412158 | 5.988774e-05 | 0.01538675 | 0.04099306 | 0
lora/transformer.blocks.18.attn2.to_q.lora_B.weight | 0.5796339 | -7.550999e-06 | 0.003697407 | 0.01644383 | 0
lora/transformer.blocks.18.attn2.to_v.lora_A.weight | 2.55247 | 7.431819e-05 | 0.01628173 | 0.04164316 | 0
lora/transformer.blocks.18.attn2.to_v.lora_B.weight | 0.6217342 | -5.904427e-06 | 0.003965963 | 0.02171815 | 0
lora/transformer.blocks.19.attn1.to_k.lora_A.weight | 2.405824 | 9.336053e-06 | 0.01534646 | 0.03716328 | 0
lora/transformer.blocks.19.attn1.to_k.lora_B.weight | 0.5591273 | -6.99758e-06 | 0.003566599 | 0.01969188 | 0
lora/transformer.blocks.19.attn1.to_out.0.lora_A.weight | 2.399154 | 8.495152e-05 | 0.01530368 | 0.04170642 | 0
lora/transformer.blocks.19.attn1.to_out.0.lora_B.weight | 0.5146513 | -6.903647e-05 | 0.003282173 | 0.02313512 | 0
lora/transformer.blocks.19.attn1.to_q.lora_A.weight | 2.416099 | 2.482435e-05 | 0.01541199 | 0.0422
[output cut at 20,000 characters]
```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd, re
from threadpoolctl import threadpool_limits
threadpool_limits(2)
rows=[]
for k in W:
    if ".lora_A." not in k: continue
    A=W[k].astype(float); B=W[k.replace(".lora_A.",".lora_B.")].astype(float)
    i=int(re.search(r"blocks\.(\d+)",k).group(1))
    layer=k.split(f"blocks.{i}.")[1].split(".lora_")[0]
    sa=np.linalg.svd(A,compute_uv=False); sb=np.linalg.svd(B,compute_uv=False)
    ra=np.linalg.qr(A.T,mode="reduced")[1]; rb=np.linalg.qr(B,mode="reduced")[1]
    s=np.linalg.svd(rb@ra.T,compute_uv=False)
    rows.append(dict(block=i,layer=layer,An=np.linalg.norm(A),Bn=np.linalg.norm(B),
                     Dn=np.linalg.norm(s),top=s[0],share=s[0]**2/(s@s),
                     Amin=sa[-1],Bmin=sb[-1],Amax=np.abs(A).max(),Bmax=np.abs(B).max()))
df=pd.DataFrame(rows).sort_values(["block","layer"])
print("Update Frobenius norms:")
print(df.pivot(index="block",columns="layer",values="Dn").round(5).to_string())
print("\nExtremes per diagnostic (five smallest/largest):")
for col in ["An","Bn","top","share","Amin","Bmin","Amax","Bmax"]:
    print("\n",col)
    print(pd.concat([df.nsmallest(5,col),df.nlargest(5,col)])[["block","layer",col]].to_string(index=False))
print("\nLargest tensor cosine similarities:")
for ab in ["A","B"]:
    keys=sorted(k for k in W if f".lora_{ab}." in k)
    X=np.stack([W[k].ravel() for k in keys]).astype(float)
    X/=np.linalg.norm(X,axis=1)[:,None]
    C=X@X.T
    np.fill_diagonal(C,0)
    inds=np.argpartition(np.abs(C).ravel(),-20)[-20:]
    for n in sorted(inds,key=lambda n:-abs(C.ravel()[n]))[::2]:
        i,j=np.unravel_index(n,C.shape)
        print(ab,keys[i],keys[j],C[i,j])
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Update Frobenius norms:
layer  attn1.to_k  attn1.to_out.0  attn1.to_q  attn1.to_v  attn2.to_k  attn2.to_out.0  attn2.to_q  attn2.to_v
block                                                                                                        
0         0.30398         1.19540     0.57551     0.34106     0.31876         0.33096     0.36884     0.40188
1         0.32235         0.70942     0.48372     0.80738     0.31661         0.33588     0.30507     0.51110
2         0.31214         0.29954     0.37311     0.30459     0.45971         0.28272     0.50468     0.38385
3         0.38395         0.35751     0.41720     0.34159     0.36395         0.35916     0.29992     0.36816
4         0.34224         0.37200     0.38447     0.37074     0.42340         0.36957     0.38066     0.54203
5         0.34016         0.35386     0.39336     0.33626     0.26603         0.36966     0.26934     0.65777
6         0.30484         0.34403     0.30580     0.31347     0.36310         0.33414     0.31310     0.40095
7         0.33200         0.36283     0.32783     0.32378     0.29515         0.37144     0.43269     0.42622
8         0.34757         0.38931     0.35245     0.33753     0.47021         0.39969     0.44661     0.72002
9         0.31944         0.41025     0.36115     0.33793     0.48375         0.39217     0.35137     0.56187
10        0.35988         0.44611     0.32174     0.35654     0.47664         0.48816     0.49055     0.71114
11        0.34097         0.44022     0.35133     0.34922     0.68092         0.41890     0.51976     0.87900
12        0.37336         0.41752     0.40062     0.33981     0.45478         0.47216     0.41832     0.64440
13        0.37812         0.37867     0.37848     0.37659     0.65630         0.52227     0.45418     1.08641
14        0.39021         0.43154     0.40741     0.39811     0.68284         0.72451     0.66910     1.59554
15        0.50478         0.38914     0.48480     0.39846     0.63457         0.87002     0.54409     0.93707
16        0.40818         0.43589     0.42783     0.35193     0.88030         0.50371     0.59038     1.05718
17        0.39721         0.39909     0.40929     0.32562     0.44289         0.37507     0.41137     0.57564
18        0.35168         0.37643     0.33368     0.37151     0.42405         0.52181     0.42222     0.68071
19        0.35447         0.37154     0.36210     0.34724     0.37746         0.34262     0.39230     0.43215
20        0.33861         0.34173     0.35156     0.32116     0.59833         1.47704     0.46899     0.98388
21        0.39403         0.34553     0.39126     0.30255     0.44736         0.85710     0.62385     0.97954
22        0.39227         0.39893     0.43107     0.35675     0.42502         0.41402     0.37062     0.57566
23        0.39114         0.38297     0.40342     0.35891     0.37488         0.45253     0.36619     0.48955
24        0.65132         0.42593     0.48434     0.35967     0.43711         0.69352     0.47186     0.45871
25        0.39685         0.51487     0.47320     0.38189     0.55157         0.48453     0.50936     0.54906
26        0.39479         0.57734     0.46970     0.52622     0.46169         1.12447     0.39452     1.68177
27        6.45426         0.61457     0.72071     0.44314     0.62820         0.87954     0.47789     1.03364
28        0.73111         0.83324     0.92643     0.56825     0.68653         0.85651     0.60075     1.57761
29        1.04353         0.82536     1.19002     0.60110     0.60640         0.68214     0.77474     1.08420

Extremes per diagnostic (five smallest/largest):

 An
 block          layer       An
     2 attn2.to_out.0 2.346108
     3     attn2.to_q 2.350242
     1     attn2.to_q 2.352230
     0 attn2.to_out.0 2.352851
     5     attn2.to_k 2.353040
    14     attn2.to_v 3.310407
    28     attn2.to_v 2.909292
    13     attn2.to_v 2.893203
    29     attn1.to_q 2.859541
    16     attn2.to_v 2.848480

 Bn
 block          layer       Bn
     5     attn2.to_q 0.434581
     5     attn2.to_k 0.436019
    21     attn1.to_v 0.446147
    27     attn2.to_q 0.446469
     2 attn2.to_out.0 0.448645
    27     attn1.to_k 7.745534
    26     attn2.to_v 1.014486
    28     attn2.to_v 0.995763
    27     attn2.to_v 0.987450
    20 attn2.to_out.0 0.924433

 top
 block          layer      top
     6     attn1.to_k 0.134679
     6     attn1.to_q 0.152044
     5     attn2.to_k 0.160615
    18     attn1.to_q 0.163931
    11     attn1.to_k 0.164625
    27     attn1.to_k 4.900727
    26     attn2.to_v 1.677283
    14     attn2.to_v 1.573958
    28     attn2.to_v 1.545994
    20 attn2.to_out.0 1.463515

 share
 block          layer    share
     6     attn1.to_k 0.195187
    11     attn1.to_k 0.233110
    18     attn1.to_q 0.241358
     6     attn1.to_q 0.247212
    14     attn1.to_k 0.263741
     0 attn1.to_out.0 0.995126
    26     attn2.to_v 0.994668
    29     attn2.to_q 0.988274
    29     attn1.to_q 0.986684
    20 attn2.to_out.0 0.981777

 Amin
 block      layer     Amin
     2 attn1.to_v 0.517595
    16 attn2.to_v 0.518789
    25 attn2.to_q 0.518918
    26 attn2.to_v 0.518960
    11 attn2.to_q 0.519615
    28 attn1.to_q 0.551944
    14 attn1.to_k 0.550757
    16 attn1.to_q 0.548969
    15 attn1.to_k 0.548866
    12 attn1.to_v 0.547825

 Bmin
 block          layer     Bmin
     0     attn1.to_v 0.003597
     0 attn2.to_out.0 0.003765
     0     attn2.to_q 0.004954
    27     attn2.to_q 0.004970
    29 attn2.to_out.0 0.007307
    27     attn1.to_k 0.531100
    15     attn1.to_k 0.078732
    16     attn1.to_k 0.077795
    22     attn1.to_k 0.069993
    17     attn1.to_k 0.068725

 Amax
 block          layer     Amax
     0     attn1.to_k 0.031554
    19     attn2.to_k 0.033070
     2 attn2.to_out.0 0.033240
    19     attn2.to_v 0.033298
     6     attn2.to_q 0.033776
    27 attn2.to_out.0 0.081796
    26 attn2.to_out.0 0.074690
    28     attn1.to_q 0.072914
    20 attn2.to_out.0 0.066810
    15 attn2.to_out.0 0.065550

 Bmax
 block          layer     Bmax
     2 attn2.to_out.0 0.011179
     4     attn2.to_q 0.011448
     5     attn2.to_k 0.011523
     2     attn2.to_k 0.011571
     6     attn2.to_q 0.011921
    27     attn1.to_k 0.318738
    26     attn2.to_v 0.054473
    28     attn2.to_v 0.041418
    28     attn2.to_k 0.040545
    24 attn2.to_out.0 0.038146

Largest tensor cosine similarities:
A lora/transformer.blocks.16.attn2.to_k.lora_A.weight lora/transformer.blocks.15.attn2.to_v.lora_A.weight 0.10397075299561494
A lora/transformer.blocks.14.attn2.to_v.lora_A.weight lora/transformer.blocks.15.attn2.to_v.lora_A.weight -0.1033484189881374
A lora/transformer.blocks.8.attn2.to_v.lora_A.weight lora/transformer.blocks.12.attn2.to_v.lora_A.weight -0.1025946128015023
A lora/transformer.blocks.13.attn2.to_v.lora_A.weight lora/transformer.blocks.15.attn2.to_v.lora_A.weight -0.10238780597410693
A lora/transformer.blocks.28.attn2.to_v.lora_A.weight lora/transformer.blocks.27.attn2.to_v.lora_A.weight -0.10233055790139209
A lora/transformer.blocks.13.attn2.to_v.lora_A.weight lora/transformer.blocks.11.attn2.to_v.lora_A.weight 0.10007121853592091
A lora/transformer.blocks.10.attn2.to_v.lora_A.weight lora/transformer.blocks.16.attn2.to_v.lora_A.weight -0.09768067458581933
A lora/transformer.blocks.16.attn2.to_v.lora_A.weight lora/transformer.blocks.13.attn2.to_v.lora_A.weight -0.09186821758119114
A lora/transformer.blocks.11.attn2.to_k.lora_A.weight lora/transformer.blocks.11.attn2.to_v.lora_A.weight -0.09168090327229453
A lora/transformer.blocks.27.attn2.to_v.lora_A.weight lora/transformer.blocks.29.attn2.to_v.lora_A.weight 0.08957924029552357
B lora/transformer.blocks.16.attn2.to_k.lora_B.weight lora/transformer.blocks.16.attn2.to_q.lora_B.weight -0.126856960045866
B lora/transformer.blocks.6.attn2.to_out.0.lora_B.weight lora/transformer.blocks.5.attn2.to_out.0.lora_B.weight 0.11674245941977718
B lora/transformer.blocks.5.attn2.to_out.0.lora_B.weight lora/transformer.blocks.2.attn2.to_out.0.lora_B.weight 0.10681112669619368
B lora/transformer.blocks.23.attn1.to_out.0.lora_B.weight lora/transformer.blocks.25.attn1.to_out.0.lora_B.weight 0.10561243325320302
B lora/transformer.blocks.3.attn2.to_out.0.lora_B.weight lora/transformer.blocks.4.attn2.to_out.0.lora_B.weight 0.1019562502595898
B lora/transformer.blocks.18.attn1.to_out.0.lora_B.weight lora/transformer.blocks.16.attn1.to_out.0.lora_B.weight -0.09685103928094589
B lora/transformer.blocks.7.attn2.to_out.0.lora_B.weight lora/transformer.blocks.9.attn2.to_out.0.lora_B.weight -0.09150723222252155
B lora/transformer.blocks.5.attn2.to_out.0.lora_B.weight lora/transformer.blocks.4.attn2.to_out.0.lora_B.weight 0.09083987365106805
B lora/transformer.blocks.22.attn2.to_out.0.lora_B.weight lora/transformer.blocks.21.attn2.to_out.0.lora_B.weight -0.09075073625920595
B lora/transformer.blocks.8.attn2.to_out.0.lora_B.weight lora/transformer.blocks.12.attn2.to_out.0.lora_B.weight -0.08840457225492236

```
````

## Astra, reply 3

```python
import numpy as np
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
threadpool_limits(2)
def get(i,ab):
    return W[f"lora/transformer.blocks.{i}.attn1.to_k.lora_{ab}.weight"].astype(float)
print("Self-attention key factors, all blocks:")
print("block An Bn Bstd Bmax Bkurtosis Bsingularvalues")
for i in range(30):
    A,B=get(i,"A"),get(i,"B")
    s=np.linalg.svd(B,compute_uv=False)
    print(i,*(f"{x:.7g}" for x in [np.linalg.norm(A),np.linalg.norm(B),B.std(),np.abs(B).max(),kurtosis(B.ravel())]),
          np.round(s,5))
for i in [24,25,26,27,28,29]:
    A,B=get(i,"A"),get(i,"B")
    print("\nBLOCK",i)
    print("B head norms",np.round(np.linalg.norm(B.reshape(12,-1),axis=1),6))
    print("B column norms",np.round(np.linalg.norm(B,axis=0),6))
    print("A row norms",np.round(np.linalg.norm(A,axis=1),6))
    print("B abs quantiles",np.quantile(np.abs(B),[0,.25,.5,.9,.99,1]))
    print("B row-norm range",np.quantile(np.linalg.norm(B,axis=1),[0,.01,.5,.99,1]))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Self-attention key factors, all blocks:
block An Bn Bstd Bmax Bkurtosis Bsingularvalues
0 2.364195 0.450437 0.002873043 0.01278894 -0.6035456 [0.3345 0.1956 0.109  0.0862 0.0775 0.0703 0.063  0.0592 0.0579 0.0491 0.0484 0.0438 0.0404 0.0379 0.0333 0.0293]
1 2.371726 0.4933352 0.003146912 0.01582896 -0.160255 [0.3552 0.1822 0.1471 0.1256 0.0958 0.0908 0.0832 0.0714 0.0573 0.0548 0.0506 0.0495 0.0426 0.0403 0.0366 0.0328]
2 2.370386 0.4764189 0.003038973 0.01332528 -0.2036562 [0.3501 0.1792 0.138  0.1204 0.0858 0.0756 0.0727 0.0659 0.0588 0.0535 0.0487 0.0447 0.0423 0.0375 0.0355 0.0304]
3 2.419401 0.5439092 0.003469513 0.01770859 0.1142527 [0.3816 0.2316 0.1837 0.1132 0.088  0.0842 0.0835 0.0734 0.0662 0.0619 0.059  0.0561 0.0532 0.0437 0.0418 0.0384]
4 2.400662 0.5382795 0.003433567 0.02522855 0.720406 [0.2802 0.2207 0.1922 0.1709 0.1395 0.1235 0.1082 0.1017 0.0836 0.0797 0.0772 0.0729 0.0713 0.0614 0.058  0.0526]
5 2.39874 0.5190392 0.00331086 0.01823568 0.1127929 [0.3206 0.1836 0.1737 0.1377 0.1222 0.1125 0.1065 0.0893 0.0869 0.0767 0.0712 0.0708 0.0648 0.0619 0.0526 0.0505]
6 2.384615 0.4993492 0.003185287 0.01420149 0.0729072 [0.212  0.2022 0.1886 0.1673 0.1304 0.1101 0.1094 0.102  0.0931 0.0885 0.082  0.079  0.0757 0.0723 0.0638 0.0631]
7 2.381916 0.5215976 0.003327207 0.01432756 0.04727211 [0.2982 0.2175 0.1605 0.1391 0.1254 0.1157 0.1016 0.1011 0.0859 0.0782 0.0775 0.0738 0.0669 0.066  0.0636 0.0573]
8 2.413049 0.5385737 0.003435496 0.01448538 0.02865635 [0.308  0.2527 0.1696 0.1412 0.1226 0.1068 0.0979 0.0927 0.0868 0.0795 0.0743 0.0692 0.0651 0.0606 0.057  0.052 ]
9 2.380657 0.5101752 0.00325434 0.0154543 0.002039509 [0.2913 0.2207 0.1647 0.1546 0.1186 0.1029 0.0952 0.0852 0.0784 0.0775 0.0725 0.0633 0.0626 0.0588 0.0562 0.0524]
10 2.412497 0.5421715 0.003458397 0.01418526 -0.05252987 [0.3334 0.1837 0.1764 0.1529 0.1321 0.1184 0.1088 0.0982 0.0912 0.0855 0.0775 0.0736 0.0673 0.0627 0.058  0.0515]
11 2.419163 0.5406487 0.0034487 0.01449791 0.1138377 [0.2452 0.2314 0.1928 0.1661 0.1555 0.1339 0.1183 0.1054 0.0918 0.0869 0.0813 0.0777 0.0734 0.0694 0.0644 0.0604]
12 2.417506 0.5749717 0.003667629 0.01743387 -0.004515628 [0.3201 0.2375 0.1892 0.1582 0.1393 0.1222 0.1219 0.1134 0.0937 0.086  0.083  0.0807 0.076  0.0753 0.0657 0.0596]
13 2.428143 0.5763979 0.003676752 0.01518757 -0.01181634 [0.3254 0.2266 0.1867 0.1441 0.1393 0.1277 0.1135 0.1111 0.1079 0.0955 0.0937 0.0829 0.0823 0.0759 0.0722 0.0654]
14 2.433219 0.6085716 0.003881925 0.02086115 0.2641441 [0.2957 0.265  0.2061 0.1958 0.1605 0.1355 0.125  0.1119 0.1024 0.1014 0.0966 0.0894 0.0826 0.0793 0.0683 0.0611]
15 2.518374 0.7188536 0.004585385 0.0188261 0.2258542 [0.3744 0.3046 0.2826 0.1762 0.1688 0.1674 0.1398 0.1303 0.1216 0.1123 0.11   0.1035 0.0944 0.0863 0.084  0.0787]
16 2.420534 0.6372758 0.004065084 0.01760412 0.08510811 [0.2954 0.243  0.225  0.1851 0.1631 0.161  0.1435 0.1333 0.1242 0.1166 0.1129 0.1066 0.0962 0.0918 0.0848 0.0778]
17 2.420661 0.611613 0.00390135 0.02301468 0.3942633 [0.3271 0.2497 0.1954 0.1706 0.1453 0.1349 0.1253 0.1211 0.1154 0.1049 0.0964 0.0933 0.0916 0.0815 0.0756 0.0687]
18 2.407929 0.5519802 0.00352089 0.01516407 0.2044567 [0.2993 0.2095 0.1728 0.1526 0.1348 0.1285 0.1206 0.108  0.1013 0.0968 0.094  0.085  0.0828 0.0753 0.0695 0.0644]
19 2.405824 0.5591273 0.003566599 0.01969188 0.2087637 [0.2827 0.2332 0.1793 0.1591 0.138  0.1243 0.1151 0.1117 0.107  0.1022 0.0977 0.087  0.0809 0.0751 0.0711 0.0662]
20 2.396581 0.5341516 0.003406775 0.01565383 0.1132794 [0.295  0.2335 0.1678 0.1588 0.1299 0.1076 0.0986 0.0922 0.0892 0.082  0.0804 0.0758 0.072  0.0698 0.0606 0.0557]
21 2.427645 0.5941482 0.003789949 0.03207332 1.084033 [0.3306 0.2345 0.198  0.1879 0.1373 0.129  0.1169 0.1158 0.099  0.0956 0.0818 0.0798 0.0759 0.073  0.067  0.0634]
22 2.421822 0.607708 0.00387635 0.02192211 0.6641083 [0.314  0.2771 0.1948 0.1596 0.1549 0.1328 0.1288 0.1107 0.1009 0.0957 0.0938 0.0901 0.0821 0.0812 0.074  0.07  ]
23 2.410167 0.5969359 0.003807782 0.02026213 0.4865976 [0.3553 0.2296 0.2076 0.1626 0.1378 0.1262 0.1095 0.105  0.0991 0.092  0.0859 0.0787 0.0758 0.0732 0.0619 0.0556]
24 2.519128 0.7279305 0.004643269 0.02265659 0.6944249 [0.5887 0.2127 0.2006 0.1304 0.1105 0.102  0.0917 0.0899 0.0866 0.0802 0.0761 0.0751 0.0693 0.0678 0.0592 0.0586]
25 2.424031 0.6186069 0.003946018 0.02514547 1.029617 [0.3182 0.2496 0.2182 0.1772 0.1547 0.1436 0.1356 0.1238 0.1057 0.1021 0.0993 0.0871 0.0844 0.0782 0.0719 0.0663]
26 2.42637 0.6111074 0.003898071 0.02369707 0.6814402 [0.3613 0.2286 0.2021 0.1799 0.1452 0.1326 0.1272 0.1127 0.0985 0.0904 0.0898 0.078  0.0727 0.0702 0.064  0.0593]
27 2.57999 7.745534 0.04940725 0.3187383 1.480735 [5.1167 4.023  2.0362 1.8337 1.3527 1.2432 1.165  1.0342 0.9726 0.8886 0.7553 0.7135 0.6653 0.6525 0.5929 0.5311]
28 2.564892 0.7959964 0.005077565 0.0265208 0.5803776 [0.6416 0.2816 0.1781 0.1596 0.1338 0.1205 0.1007 0.0979 0.0924 0.0839 0.069  0.0644 0.0541 0.0483 0.0448 0.0406]
29 2.754161 0.7475959 0.004768801 0.02408044 0.423185 [0.6777 0.1748 0.1324 0.1233 0.091  0.0827 0.0655 0.0592 0.0572 0.0471 0.0434 0.0425 0.0381 0.0327 0.0302 0.0283]

BLOCK 24
B head norms [0.1838 0.1759 0.2408 0.1703 0.1512 0.2038 0.2342 0.2041 0.2736 0.2072 0.256  0.1843]
B column norms [0.1767 0.1831 0.1778 0.1638 0.1742 0.1849 0.1897 0.1817 0.1928 0.1855 0.1952 0.1857 0.184  0.1835 0.1724 0.1782]
A row norms [0.6493 0.6218 0.6229 0.6236 0.6316 0.6321 0.623  0.6141 0.6341 0.6332 0.6263 0.6388 0.636  0.6335 0.6292 0.6264]
B abs quantiles [0.     0.0013 0.0029 0.0075 0.0132 0.0227]
B row-norm range [0.0025 0.0052 0.0144 0.0452 0.0623]

BLOCK 25
B head norms [0.1931 0.1762 0.1637 0.1619 0.2119 0.2136 0.1618 0.1881 0.1905 0.1361 0.1379 0.1883]
B column norms [0.1641 0.1408 0.1488 0.1272 0.1602 0.1827 0.14   0.1686 0.1779 0.1473 0.1582 0.1492 0.1406 0.1551 0.1414 0.1616]
A row norms [0.61   0.5932 0.6055 0.5991 0.6163 0.6223 0.5898 0.6092 0.6176 0.5968 0.6119 0.6123 0.5992 0.6108 0.6033 0.5977]
B abs quantiles [0.     0.0011 0.0024 0.0065 0.0113 0.0251]
B row-norm range [0.004  0.0064 0.0138 0.0336 0.0521]

BLOCK 26
B head norms [0.1602 0.1563 0.1852 0.1436 0.1637 0.1594 0.1659 0.1908 0.1996 0.204  0.1612 0.2118]
B column norms [0.1473 0.1529 0.1441 0.1606 0.1434 0.1565 0.1664 0.1401 0.1598 0.1439 0.1614 0.1447 0.1419 0.1728 0.151  0.1531]
A row norms [0.6076 0.6161 0.6046 0.6026 0.608  0.612  0.6139 0.6022 0.6165 0.6051 0.6084 0.6129 0.5867 0.6124 0.5879 0.6075]
B abs quantiles [0.     0.0011 0.0025 0.0064 0.0109 0.0237]
B row-norm range [0.0027 0.0058 0.0137 0.0324 0.0398]

BLOCK 27
B head norms [1.7335 1.915  1.9326 1.8386 2.4226 2.8217 3.3471 1.8538 1.9605 2.6156 1.9347 1.8185]
B column norms [1.9502 1.9919 2.0636 1.9803 1.8445 1.8791 2.0018 1.7432 1.91   1.9277 1.8108 1.9222 2.0854 1.8617 2.0737 1.9002]
A row norms [0.6533 0.6404 0.6351 0.6458 0.6158 0.6582 0.618  0.6344 0.6387 0.6374 0.6538 0.634  0.6659 0.6542 0.6672 0.665 ]
B abs quantiles [0.     0.0145 0.0304 0.079  0.1426 0.3187]
B row-norm range [0.0494 0.0702 0.161  0.4518 0.9412]

BLOCK 28
B head norms [0.2645 0.2291 0.2528 0.198  0.3023 0.2094 0.2411 0.2216 0.1887 0.2217 0.2034 0.1987]
B column norms [0.1953 0.1818 0.1986 0.1974 0.2273 0.1874 0.1844 0.1985 0.201  0.2209 0.192  0.1849 0.1914 0.2281 0.1892 0.1978]
A row norms [0.6506 0.6496 0.6501 0.6416 0.6441 0.6431 0.6292 0.6447 0.6475 0.6464 0.639  0.6459 0.6343 0.6262 0.6286 0.6379]
B abs quantiles [0.     0.0015 0.0032 0.0083 0.0139 0.0265]
B row-norm range [0.0044 0.0058 0.0161 0.0476 0.0691]

BLOCK 29
B head norms [0.1997 0.2756 0.1925 0.1835 0.1909 0.1896 0.2208 0.2541 0.2118 0.2093 0.2287 0.2137]
B column norms [0.1857 0.1807 0.186  0.1786 0.1825 0.1891 0.1891 0.1799 0.1835 0.1837 0.1972 0.1879 0.1887 0.1925 0.1862 0.1979]
A row norms [0.6742 0.7068 0.6767 0.671  0.7086 0.6854 0.689  0.6924 0.7086 0.6667 0.7079 0.704  0.6879 0.6719 0.6721 0.6909]
B abs quantiles [0.     0.0016 0.0033 0.0076 0.0122 0.0241]
B row-norm range [0.0025 0.0036 0.0149 0.044  0.0924]

```
````

## Astra, reply 4

Wrong: yes

Where: Block 27, self-attention `attn1.to_k`, specifically `lora_B.weight`.

What: Anomalously amplified B factor, consistent with a scaling error affecting the entire tensor. A is not inversely scaled to compensate, so the effective key-projection update is excessively large. The exact multiplier cannot be established without the original weights.

Evidence:
- B’s Frobenius norm is **7.74553**; the other 29 self-attention key B factors range from **0.45044–0.79600**.
- All 12 head slices are enlarged: B head norms **1.7335–3.3471**, versus **0.1436–0.2118** in block 26 and **0.1887–0.3023** in block 28.
- A’s norm is ordinary: **2.57999**, versus **2.42637** and **2.56489** in those neighboring blocks.
- Consequently, ‖BA‖F is **6.45426**, versus **0.39479** and **0.73111** in blocks 26 and 28. Every other projection’s update norm is at most **1.68177**.
- All 480 tensors have expected shapes and finite entries; no comparable anomaly was found elsewhere.

Confidence: 99%

