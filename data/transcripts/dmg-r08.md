> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `dmg-r08`

Part 2: damage diagnosis. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T09:20:02Z to 2026-11-24T09:21:43Z (UTC).

Pre-registration: [`data/preregistrations/damage_and_scaled_PREREG.md`](../preregistrations/damage_and_scaled_PREREG.md). Results: [`data/results/damage_and_scaled_results.md`](../results/damage_and_scaled_results.md). Full logs: `logs/dmg-r08/` in the dataset release (see `ARTIFACTS.md`).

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
print("Shapes:", Counter(x.shape for x in W.values()))
rows=[]
for k,x in sorted(W.items()):
    a=np.asarray(x,dtype=np.float64)
    rows.append((k, np.isfinite(a).all(), np.linalg.norm(a), a.mean(), a.std(), np.max(np.abs(a)), np.count_nonzero(a)/a.size))
print("Nonfinite:", [(r[0],r[1]) for r in rows if not r[1]])
for kind in ["lora_A", "lora_B"]:
    rr=[r for r in rows if kind in r[0]]
    print("\n",kind,"norm quantiles:",np.quantile([r[2] for r in rr],[0,.01,.1,.25,.5,.75,.9,.99,1]))
    print("Smallest and largest norms:")
    for r in sorted(rr,key=lambda r:r[2])[:10]+sorted(rr,key=lambda r:r[2])[-20:]:
        print(r)
print("\nBlock totals (A norm, B norm):")
for i in range(30):
    rr=[r for r in rows if f"blocks.{i}." in r[0]]
    print(i, *[np.sqrt(sum(r[2]**2 for r in rr if kind in r[0])) for kind in ["lora_A","lora_B"]])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor count: 480
Shapes: Counter({(16, 1536): 240, (1536, 16): 240})
Nonfinite: []

 lora_A norm quantiles: [2.3461 2.3525 2.3823 2.4049 2.4347 2.5155 2.7108 3.4503 3.5285]
Smallest and largest norms:
('lora/transformer.blocks.2.attn2.to_out.0.lora_A.weight', np.True_, np.float64(2.346107654957458), np.float64(-4.296184292847116e-05), np.float64(0.01496547644952167), np.float64(0.03323952853679657), np.float64(1.0))
('lora/transformer.blocks.3.attn2.to_q.lora_A.weight', np.True_, np.float64(2.3502419774362124), np.float64(-3.8203702250455086e-05), np.float64(0.014991861783293758), np.float64(0.03593261167407036), np.float64(1.0))
('lora/transformer.blocks.1.attn2.to_q.lora_A.weight', np.True_, np.float64(2.3522304723617258), np.float64(1.8140008870765056e-05), np.float64(0.015004583864670223), np.float64(0.03469172865152359), np.float64(1.0))
('lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight', np.True_, np.float64(2.3528506268117466), np.float64(-5.982644078156759e-05), np.float64(0.015008431481242278), np.float64(0.03777998313307762), np.float64(1.0))
('lora/transformer.blocks.5.attn2.to_k.lora_A.weight', np.True_, np.float64(2.3530396464747905), np.float64(0.0001511773492450195), np.float64(0.015008995110354384), np.float64(0.034750085324048996), np.float64(1.0))
('lora/transformer.blocks.1.attn2.to_out.0.lora_A.weight', np.True_, np.float64(2.3570746289616737), np.float64(-9.973709645283435e-06), np.float64(0.015035491813394088), np.float64(0.036587364971637726), np.float64(1.0))
('lora/transformer.blocks.5.attn2.to_q.lora_A.weight', np.True_, np.float64(2.3579761426202253), np.float64(-7.658709953448546e-05), np.float64(0.015041050783851047), np.float64(0.03443177416920662), np.float64(1.0))
('lora/transformer.blocks.21.attn1.to_v.lora_A.weight', np.True_, np.float64(2.360820514742503), np.float64(6.380472981311798e-05), np.float64(0.015059254508664252), np.float64(0.04013650119304657), np.float64(1.0))
('lora/transformer.blocks.0.attn1.to_v.lora_A.weight', np.True_, np.float64(2.360908031678158), np.float64(0.00028048160228058864), np.float64(0.015057335816543725), np.float64(0.06244271621108055), np.float64(1.0))
('lora/transformer.blocks.7.attn2.to_k.lora_A.weight', np.True_, np.float64(2.3616721051732745), np.float64(0.00012505873078117827), np.float64(0.015064302779697388), np.float64(0.03506838530302048), np.float64(1.0))
('lora/transformer.blocks.21.attn2.to_out.0.lora_A.weight', np.True_, np.float64(2.7805825341871966), np.float64(-0.00010610563165620868), np.float64(0.017736683658998876), np.float64(0.06523624807596207), np.float64(1.0))
('lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', np.True_, np.float64(2.7815260870348544), np.float64(-8.5871770687899e-06), np.float64(0.01774301776439526), np.float64(0.06297997385263443), np.float64(1.0))
('lora/transformer.blocks.15.attn2.to_v.lora_A.weight', np.True_, np.float64(2.7985595738642637), np.float64(2.450516475969074e-05), np.float64(0.017851657583744716), np.float64(0.04407805949449539), np.float64(1.0))
('lora/transformer.blocks.28.attn1.to_q.lora_A.weight', np.True_, np.float64(2.802323793633333), np.float64(-4.746880926180067e-05), np.float64(0.0178756228807299), np.float64(0.07291416823863983), np.float64(1.0))
('lora/transformer.blocks.26.attn2.to_out.0.lora_A.weight', np.True_, np.float64(2.813583326870276), np.float64(-8.281355722930539e-05), np.float64(0.017947318053085994), np.float64(0.07469044625759125), np.float64(1.0))
('lora/transformer.blocks.26.attn2.to_v.lora_A.weight', np.True_, np.float64(2.8194731132833843), np.float64(-9.691277617991656e-05), np.float64(0.01798481824205117), np.float64(0.04672525078058243), np.float64(1.0))
('lora/transformer.blocks.20.attn2.to_out.0.lora_A.weight', np.True_, np.float64(2.842720661282511), np.float64(-3.7767256758416503e-06), np.float64(0.01813337226662161), np.float64(0.06680965423583984), np.float64(1.0))
('lora/transformer.blocks.16.attn2.to_v.lora_A.weight', np.True_, np.float64(2.848479912946334), np.float64(8.213921573800113e-05), np.float64(0.01816992457361901), np.float64(0.04456464573740959), np.float64(1.0))
('lora/transformer.blocks.29.attn1.to_q.lora_A.weight', np.True_, np.float64(2.85954058011623), np.float64(-7.656644598513784e-05), np.float64(0.018240504198837208), np.float64(0.05075153708457947), np.float64(1.0))
('lora/transformer.blocks.13.attn2.to_v.lora_A.weight', np.True_, np.float64(2.893203483294223), np.float64(-0.0002320671732909681), np.float64(0.018453937379600813), np.float64(0.04473492503166199), np.float64(1.0))
('lora/transformer.blocks.28.attn2.to_v.lora_A.weight', np.True_, np.float64(2.9092922849560336), np.float64(0.00016873525533288766), np.float64(0.018557257915814668), np.float64(0.044849347323179245), np.float64(1.0))
('lora/transformer.blocks.14.attn2.to_v.lora_A.weight', np.True_, np.float64(3.3104072492236414), np.float64(-8.801748432852215e-05), np.float64(0.02111650563042233), np.float64(0.05136251449584961), np.float64(1.0))
('lora/transformer.blocks.4.attn2.to_q.lora_A.weight', np.True_, np.float64(3.3495229712335868), np.float64(0.00010164170256256554), np.float64(0.02136596178241692), np.float64(0.08256194740533829), np.float64(1.0))
('lora/transformer.blocks.4.attn2.to_out.0.lora_A.weight', np.True_, np.float64(3.351882813738367), np.float64(-9.5952348058236e-05), np.float64(0.02138104139295078), np.float64(0.08812523633241653), np.float64(1.0))
('lora/transformer.blocks.4.attn1.to_k.lora_A.weight', np.True_, np.float64(3.3841188611783046), np.float64(8.66146990085026e-05), np.float64(0.02158671279335894), np.float64(0.08231828361749649), np.float64(1.0))
('lora/transformer.blocks.4.attn2.to_k.lora_A.weight', np.True_, np.float64(3.399649324962891), np.float64(0.00013204263372876163), np.float64(0.021685551519100586), np.float64(0.08679851144552231), np.float64(1.0))
('lora/transformer.blocks.4.attn1.to_q.lora_A.weight', np.True_, np.float64(3.429626582822365), np.float64(-6.114216089346074e-05), np.float64(0.02187708939386528), np.float64(0.08928115665912628), np.float64(1.0))
('lora/transformer.blocks.4.attn1.to_out.0.lora_A.weight', np.True_, np.float64(3.463487098959565), np.float64(-0.00016266738623540536), np.float64(0.02209256813624878), np.float64(0.08013834059238434), np.float64(1.0))
('lora/transformer.blocks.4.attn1.to_v.lora_A.weight', np.True_, np.float64(3.4727177624061385), np.float64(-7.341840260106115e-06), np.float64(0.02215204706093967), np.float64(0.08200560510158539), np.float64(1.0))
('lora/transformer.blocks.4.attn2.to_v.lora_A.weight', np.True_, np.float64(3.528472682411417), np.float64(3.171842490027702e-05), np.float64(0.022507679846767256), np.float64(0.07717180997133255), np.float64(1.0))

 lora_B norm quantiles: [0.4346 0.4463 0.4912 0.5263 0.5749 0.6344 0.748  0.9629 1.0145]
Smallest and largest norms:
('lora/transformer.blocks.5.attn2.to_q.lora_B.weight', np.True_, np.float64(0.43458141108599924), np.float64(4.573989205682837e-06), np.float64(0.002772138697482189), np.float64(0.012547007761895657), np.float64(1.0))
('lora/transformer.blocks.5.attn2.to_k.lora_B.weight', np.True_, np.float64(0.4360190483166258), np.float64(-2.334629877389846e-05), np.float64(0.002781214999738323), np.float64(0.011522578075528145), np.float64(1.0))
('lora/transformer.blocks.21.attn1.to_v.lora_B.weight', np.True_, np.float64(0.4461471716675535), np.float64(2.1658584767027256e-05), np.float64(0.0028458366480599013), np.float64(0.01371447741985321), np.float64(1.0))
('lora/transformer.blocks.27.attn2.to_q.lora_B.weight', np.True_, np.float64(0.4464690698978223), np.float64(1.0009169470491809e-05), np.float64(0.002847954825928006), np.float64(0.013251037336885929), np.float64(1.0))
('lora/transformer.blocks.2.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.44864548399204485), np.float64(-1.1872810582517351e-05), np.float64(0.0028618308697569497), np.float64(0.011178919114172459), np.float64(1.0))
('lora/transformer.blocks.0.attn1.to_k.lora_B.weight', np.True_, np.float64(0.4504370168157067), np.float64(3.717211718395839e-05), np.float64(0.002873043009141862), np.float64(0.012788941152393818), np.float64(1.0))
('lora/transformer.blocks.3.attn2.to_q.lora_B.weight', np.True_, np.float64(0.4521391325303919), np.float64(1.0835231650913277e-05), np.float64(0.0028841207079113207), np.float64(0.012449558824300766), np.float64(1.0))
('lora/transformer.blocks.2.attn1.to_v.lora_B.weight', np.True_, np.float64(0.4534501049644165), np.float64(-1.278057620467685e-05), np.float64(0.0028924753605530334), np.float64(0.015613432042300701), np.float64(1.0))
('lora/transformer.blocks.0.attn1.to_v.lora_B.weight', np.True_, np.float64(0.45946771597685565), np.float64(4.250403461678534e-05), np.float64(0.0029305809970590663), np.float64(0.014001356437802315), np.float64(1.0))
('lora/transformer.blocks.7.attn2.to_k.lora_B.weight', np.True_, np.float64(0.4626512825674808), np.float64(8.398273885131905e-07), np.float64(0.002951196680333897), np.float64(0.014010011218488216), np.float64(1.0))
('lora/transformer.blocks.29.attn1.to_out.0.lora_B.weight', np.True_, np.float64(0.7616009591537308), np.float64(7.359791593770463e-06), np.float64(0.004858155200044638), np.float64(0.018654754385352135), np.float64(1.0))
('lora/transformer.blocks.14.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.7617179588842), np.float64(1.0416794769240363e-07), np.float64(0.004858907100916175), np.float64(0.02580852434039116), np.float64(1.0))
('lora/transformer.blocks.14.attn2.to_v.lora_B.weight', np.True_, np.float64(0.7617621338364821), np.float64(1.5343133219785445e-05), np.float64(0.004859164665314356), np.float64(0.022297346964478493), np.float64(1.0))
('lora/transformer.blocks.4.attn1.to_k.lora_B.weight', np.True_, np.float64(0.764156257191008), np.float64(-1.4968889748579579e-05), np.float64(0.004874437729315611), np.float64(0.029525449499487877), np.float64(1.0))
('lora/transformer.blocks.15.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.7744257409547598), np.float64(1.2297367558427794e-05), np.float64(0.004939953206741812), np.float64(0.02620989829301834), np.float64(1.0))
('lora/transformer.blocks.29.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.7745094551107345), np.float64(2.7129487537696137e-06), np.float64(0.004940501770706232), np.float64(0.019712252542376518), np.float64(1.0))
('lora/transformer.blocks.27.attn1.to_k.lora_B.weight', np.True_, np.float64(0.7745533834118593), np.float64(2.3783083640156744e-05), np.float64(0.004940725487145454), np.float64(0.031873833388090134), np.float64(1.0))
('lora/transformer.blocks.21.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.777776303538247), np.float64(-5.68072316885967e-07), np.float64(0.004961341315646558), np.float64(0.036004744470119476), np.float64(1.0))
('lora/transformer.blocks.4.attn2.to_v.lora_B.weight', np.True_, np.float64(0.7894314269292543), np.float64(1.3097826969728012e-05), np.float64(0.005035670942530099), np.float64(0.01959824562072754), np.float64(1.0))
('lora/transformer.blocks.4.attn1.to_q.lora_B.weight', np.True_, np.float64(0.795264215979417), np.float64(-2.982595127451644e-05), np.float64(0.005072806953802833), np.float64(0.029968248680233955), np.float64(1.0))
('lora/transformer.blocks.28.attn1.to_k.lora_B.weight', np.True_, np.float64(0.795996378297622), np.float64(-1.768031876275139e-06), np.float64(0.005077564702422614), np.float64(0.026520799845457077), np.float64(1.0))
('lora/transformer.blocks.28.attn2.to_k.lora_B.weight', np.True_, np.float64(0.8320096009266682), np.float64(4.189109301266867e-05), np.float64(0.005307123690803406), np.float64(0.04054504260420799), np.float64(1.0))
('lora/transformer.blocks.28.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.8693342734860832), np.float64(3.974843732792305e-06), np.float64(0.005545377184701083), np.float64(0.025629470124840736), np.float64(1.0))
('lora/transformer.blocks.28.attn1.to_q.lora_B.weight', np.True_, np.float64(0.8744049474880438), np.float64(8.525641125751415e-06), np.float64(0.0055777173120987655), np.float64(0.03685077652335167), np.float64(1.0))
('lora/transformer.blocks.29.attn2.to_v.lora_B.weight', np.True_, np.float64(0.9026971968591884), np.float64(2.826045232792093e-05), np.float64(0.005758127328843462), np.float64(0.02846515364944935), np.float64(1.0))
('lora/transformer.blocks.26.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.9216354315613385), np.float64(-1.5657838477175362e-05), np.float64(0.005878980545152093), np.float64(0.02842831425368786), np.float64(1.0))
('lora/transformer.blocks.20.attn2.to_out.0.lora_B.weight', np.True_, np.float64(0.9244332809909198), np.float64(3.1846969938663836e-06), np.float64(0.005896847680843487), np.float64(0.024802004918456078), np.float64(1.0))
('lora/transformer.blocks.27.attn2.to_v.lora_B.weight', np.True_, np.float64(0.9874496091652224), np.float64(2.1263531548301857e-06), np.float64(0.00629882174829513), np.float64(0.03613909333944321), np.float64(1.0))
('lora/transformer.blocks.28.attn2.to_v.lora_B.weight', np.True_, np.float64(0.9957634198187548), np.float64(1.0811219341403297e-05), np.float64(0.006351845703203864), np.float64(0.041417937725782394), np.float64(1.0))
('lora/transformer.blocks.26.attn2.to_v.lora_B.weight', np.True_, np.float64(1.0144855857752295), np.float64(-3.0347349224384812e-05), np.float64(0.006471210187218663), np.float64(0.054472703486680984), np.float64(1.0))

Block totals (A norm, B norm):
0 6.931219791677458 1.508316183343273
1 6.943951033246411 1.564622393151356
2 6.781776021899539 1.4475144092812628
3 6.808619921214128 1.47792628038195
4 9.68154264780543 2.1406637937253965
5 6.827837492324508 1.4556216423108403
6 6.75948640209814 1.4045546876482768
7 6.78393447938695 1.4650620821237605
8 6.9351912571648535 1.5525652747522871
9 6.866223422992259 1.5308191131271172
10 6.976845575234315 1.5896300988109757
11 7.040456869491738 1.6343238048529798
12 6.999492040836129 1.6197048269263707
13 7.139796613196592 1.6715762950282285
14 7.458759072703449 1.8648972585557408
15 7.258579371349962 1.8829937893719415
16 7.161638445378846 1.7970812916109193
17 6.90852853644242 1.6463163637038276
18 6.902813422849858 1.6015907035102062
19 6.794371852908751 1.4724248085562894
20 7.103302114940189 1.8065156288284576
21 7.107167844915474 1.7385986428005393
22 6.895579490899655 1.617188363704209
23 6.831759727063482 1.5987082622738926
24 6.976393560621007 1.7206014384857413
25 6.917017920165788 1.6871371593598057
26 7.180929151352114 2.041090156305181
27 7.243387388548412 1.9939989583101652
28 7.421589811219196 2.2880383061220133
29 7.308923769463518 2.100267204696371

```
````

## Astra, reply 2

```python
import numpy as np
from scipy.stats import kurtosis
import re
keys=sorted(W)
for kind in ['lora_A','lora_B']:
    kk=[k for k in keys if kind in k]
    X=np.array([W[k].ravel() for k in kk],dtype=np.float64)
    X/=np.linalg.norm(X,axis=1)[:,None]
    C=X@X.T
    np.fill_diagonal(C,0)
    inds=np.dstack(np.unravel_index(np.argsort(np.abs(C).ravel())[-12:],C.shape))[0]
    print("\nTop correlations",kind)
    for i,j in inds:
        if i<j: print(kk[i],kk[j],C[i,j])
print("\nBlock4 and neighbors: norm A/B, excess kurtosis A/B, A quantiles")
for i in [2,3,4,5,6]:
    for att in ['attn1','attn2']:
        for p in ['to_q','to_k','to_v','to_out.0']:
            pre=f'lora/transformer.blocks.{i}.{att}.{p}.'
            a=W[pre+'lora_A.weight'].astype(float)
            b=W[pre+'lora_B.weight'].astype(float)
            print(i,att,p, np.round([np.linalg.norm(a),np.linalg.norm(b),kurtosis(a.ravel()),kurtosis(b.ravel())],6),
                  np.round(np.quantile(a,[.001,.01,.1,.5,.9,.99,.999]),6))
print("\nAll blocks A kurtosis for each projection")
for i in range(30):
    aa=[W[k].ravel() for k in keys if f'blocks.{i}.' in k and 'lora_A' in k]
    print(i,np.round([kurtosis(a) for a in aa],4))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

Top correlations lora_A
lora/transformer.blocks.11.attn2.to_v.lora_A.weight lora/transformer.blocks.13.attn2.to_v.lora_A.weight 0.10007121853592091
lora/transformer.blocks.27.attn2.to_v.lora_A.weight lora/transformer.blocks.28.attn2.to_v.lora_A.weight -0.10233055790139209
lora/transformer.blocks.13.attn2.to_v.lora_A.weight lora/transformer.blocks.15.attn2.to_v.lora_A.weight -0.10238780597410693
lora/transformer.blocks.12.attn2.to_v.lora_A.weight lora/transformer.blocks.8.attn2.to_v.lora_A.weight -0.1025946128015023
lora/transformer.blocks.14.attn2.to_v.lora_A.weight lora/transformer.blocks.15.attn2.to_v.lora_A.weight -0.1033484189881374
lora/transformer.blocks.15.attn2.to_v.lora_A.weight lora/transformer.blocks.16.attn2.to_k.lora_A.weight 0.10397075299561494

Top correlations lora_B
lora/transformer.blocks.7.attn2.to_out.0.lora_B.weight lora/transformer.blocks.9.attn2.to_out.0.lora_B.weight -0.09150723222252155
lora/transformer.blocks.16.attn1.to_out.0.lora_B.weight lora/transformer.blocks.18.attn1.to_out.0.lora_B.weight -0.09685103928094589
lora/transformer.blocks.23.attn1.to_out.0.lora_B.weight lora/transformer.blocks.25.attn1.to_out.0.lora_B.weight 0.10561243325320302
lora/transformer.blocks.2.attn2.to_out.0.lora_B.weight lora/transformer.blocks.5.attn2.to_out.0.lora_B.weight 0.10681112669619368
lora/transformer.blocks.5.attn2.to_out.0.lora_B.weight lora/transformer.blocks.6.attn2.to_out.0.lora_B.weight 0.11674245941977718
lora/transformer.blocks.16.attn2.to_k.lora_B.weight lora/transformer.blocks.16.attn2.to_q.lora_B.weight -0.126856960045866

Block4 and neighbors: norm A/B, excess kurtosis A/B, A quantiles
2 attn1 to_q [ 2.4033  0.5373 -1.0538  0.32  ] [-0.0327 -0.0287 -0.0208 -0.0002  0.0207  0.0284  0.0325]
2 attn1 to_k [ 2.3704  0.4764 -1.0845 -0.2037] [-0.0312 -0.0278 -0.0206 -0.0003  0.0206  0.0275  0.0307]
2 attn1 to_v [ 2.3758  0.4535 -1.0586  0.6397] [-0.0326 -0.0277 -0.0206 -0.0001  0.0206  0.028   0.0329]
2 attn1 to_out.0 [ 2.3889  0.4651 -1.0766  0.6945] [-0.0324 -0.0279 -0.0206  0.0002  0.0208  0.028   0.0329]
2 attn2 to_q [ 2.4058  0.6127 -1.0099 -0.2006] [-0.0328 -0.0292 -0.0206 -0.      0.0207  0.029   0.0328]
2 attn2 to_k [ 2.4554  0.5841 -1.0084 -0.4539] [-0.0333 -0.0297 -0.0212  0.0001  0.021   0.0298  0.033 ]
2 attn2 to_v [ 2.4343  0.4897 -1.0035  0.2821] [-0.0333 -0.0295 -0.0208  0.      0.0211  0.0295  0.0335]
2 attn2 to_out.0 [ 2.3461  0.4486 -1.1538 -0.1127] [-0.0292 -0.0266 -0.0206 -0.      0.0203  0.0265  0.0293]
3 attn1 to_q [ 2.4286  0.5903 -1.0228  0.6351] [-0.0334 -0.0292 -0.0209 -0.      0.0209  0.0293  0.0341]
3 attn1 to_k [ 2.4194  0.5439 -1.0566  0.1143] [-0.0325 -0.0286 -0.0209 -0.0002  0.0209  0.0286  0.0329]
3 attn1 to_v [ 2.401   0.5029 -1.031   0.3515] [-0.0336 -0.0288 -0.0208 -0.0001  0.0207  0.0286  0.0339]
3 attn1 to_out.0 [ 2.4091  0.5318 -1.0315  0.5354] [-0.0335 -0.0286 -0.0209  0.      0.0206  0.0287  0.0343]
3 attn2 to_q [ 2.3502  0.4521 -1.0736  0.3475] [-0.031  -0.0277 -0.0204  0.0001  0.0203  0.0277  0.0309]
3 attn2 to_k [ 2.405   0.5017 -1.0749  0.2234] [-0.0319 -0.0284 -0.0208 -0.0002  0.0207  0.0283  0.0316]
3 attn2 to_v [ 2.4455  0.5052 -1.0307  0.1476] [-0.0331 -0.0294 -0.0211 -0.0001  0.0209  0.0295  0.0334]
3 attn2 to_out.0 [ 2.3977  0.5412 -1.0587  0.1405] [-0.0349 -0.0279 -0.0207  0.      0.0207  0.0278  0.036 ]
4 attn1 to_q [ 3.4296  0.7953 -0.2189  0.2093] [-0.064  -0.0501 -0.0283 -0.      0.0283  0.0493  0.0648]
4 attn1 to_k [ 3.3841  0.7642 -0.278   0.1379] [-0.0651 -0.0486 -0.0279  0.0002  0.0282  0.0482  0.0608]
4 attn1 to_v [ 3.4727  0.7378 -0.2783  0.1114] [-0.0625 -0.0492 -0.0288 -0.      0.0287  0.05    0.0632]
4 attn1 to_out.0 [ 3.4635  0.7583 -0.2484  0.1447] [-0.0644 -0.0502 -0.0289 -0.0002  0.0285  0.0491  0.0636]
4 attn2 to_q [ 3.3495  0.7337 -0.2725 -0.0839] [-0.0598 -0.0478 -0.0279  0.0002  0.0278  0.0479  0.0617]
4 attn2 to_k [ 3.3996  0.7512 -0.2586 -0.0936] [-0.0631 -0.0492 -0.0279  0.0002  0.0284  0.0487  0.0637]
4 attn2 to_v [ 3.5285  0.7894 -0.2796 -0.0426] [-0.0651 -0.0506 -0.0293  0.      0.0294  0.0505  0.063 ]
4 attn2 to_out.0 [ 3.3519  0.7218 -0.2792 -0.0933] [-0.0625 -0.048  -0.0279 -0.0002  0.0279  0.0478  0.0613]
5 attn1 to_q [ 2.4343  0.5574 -1.0313  0.0113] [-0.0339 -0.0292 -0.021  -0.0001  0.0209  0.0294  0.0336]
5 attn1 to_k [ 2.3987  0.519  -1.062   0.1128] [-0.0319 -0.0285 -0.0207  0.0001  0.0208  0.0283  0.0323]
5 attn1 to_v [ 2.3993  0.4971 -1.0539  0.4149] [-0.0337 -0.0284 -0.0208 -0.      0.0207  0.0283  0.0327]
5 attn1 to_out.0 [ 2.4228  0.5268 -1.0602  0.8451] [-0.0341 -0.0286 -0.021  -0.0004  0.0208  0.0285  0.0343]
5 attn2 to_q [ 2.358   0.4346 -1.1175 -0.1002] [-0.0304 -0.0271 -0.0205 -0.0001  0.0206  0.0272  0.0305]
5 attn2 to_k [ 2.353   0.436  -1.1314  0.0215] [-0.0298 -0.0269 -0.0205  0.0003  0.0205  0.0268  0.0299]
5 attn2 to_v [ 2.5252  0.6076 -0.9045 -0.2131] [-0.0344 -0.0314 -0.0215  0.0002  0.0217  0.0316  0.0345]
5 attn2 to_out.0 [ 2.4166  0.5158 -1.0759  0.1984] [-0.0342 -0.0279 -0.0207  0.0001  0.0209  0.0284  0.0333]
6 attn1 to_q [ 2.3678  0.4965 -1.0825  0.0486] [-0.0317 -0.0278 -0.0207 -0.0001  0.0204  0.0276  0.0316]
6 attn1 to_k [ 2.3846  0.4993 -1.0824  0.0729] [-0.0318 -0.0279 -0.0207 -0.      0.0206  0.0278  0.0315]
6 attn1 to_v [ 2.3893  0.4793 -1.0767  0.1449] [-0.032  -0.0278 -0.0207  0.      0.0207  0.028   0.0325]
6 attn1 to_out.0 [ 2.4197  0.5061 -1.0536  0.6807] [-0.0333 -0.0287 -0.0209  0.0002  0.0209  0.0287  0.0338]
6 attn2 to_q [ 2.3758  0.4681 -1.096   0.1397] [-0.0307 -0.0276 -0.0206 -0.      0.0206  0.0279  0.0312]
6 attn2 to_k [ 2.4005  0.502  -1.0344 -0.0245] [-0.0328 -0.0287 -0.0208  0.      0.0207  0.0286  0.0322]
6 attn2 to_v [ 2.4045  0.5205 -1.0596 -0.0228] [-0.0316 -0.0286 -0.0207 -0.0001  0.0207  0.0285  0.0314]
6 attn2 to_out.0 [ 2.376   0.4991 -1.1237 -0.1003] [-0.0304 -0.0273 -0.0206 -0.0002  0.0207  0.0274  0.0305]

All blocks A kurtosis for each projection
0 [-1.1322 -0.5799 -0.9322 -1.07   -1.0831 -1.1345 -0.9811 -1.059 ]
1 [-1.0935 -0.8183 -0.9569 -0.7424 -1.1102 -1.134  -1.117  -0.8794]
2 [-1.0845 -1.0766 -1.0538 -1.0586 -1.0084 -1.1538 -1.0099 -1.0035]
3 [-1.0566 -1.0315 -1.0228 -1.031  -1.0749 -1.0587 -1.0736 -1.0307]
4 [-0.278  -0.2484 -0.2189 -0.2783 -0.2586 -0.2792 -0.2725 -0.2796]
5 [-1.062  -1.0602 -1.0313 -1.0539 -1.1314 -1.0759 -1.1175 -0.9045]
6 [-1.0824 -1.0536 -1.0825 -1.0767 -1.0344 -1.1237 -1.096  -1.0596]
7 [-1.0741 -1.0226 -1.0751 -1.0178 -1.1131 -1.0678 -1.0379 -1.0368]
8 [-1.0617 -0.9948 -1.0557 -1.0712 -0.9775 -1.0469 -1.0201 -0.8123]
9 [-1.0884 -0.9993 -1.0707 -1.0644 -0.9982 -1.0454 -1.0862 -0.8973]
10 [-1.0816 -0.9652 -1.0751 -1.0091 -0.9874 -0.8775 -1.0154 -0.8126]
11 [-1.085  -0.9386 -1.0597 -1.0543 -0.8829 -1.0143 -0.9717 -0.7635]
12 [-1.0583 -0.9012 -1.0301 -1.0664 -0.9711 -0.9526 -1.0591 -0.7983]
13 [-1.0522 -0.9553 -1.0656 -0.987  -0.8919 -0.9291 -1.0169 -0.6789]
14 [-1.0686 -0.9055 -1.0486 -0.9726 -0.8849 -0.4406 -0.941  -0.6941]
15 [-0.9618 -0.9888 -0.9366 -0.9594 -0.891  -0.2656 -0.982  -0.7029]
16 [-1.0383 -0.9427 -1.0123 -1.0422 -0.8128 -0.967  -0.9523 -0.7214]
17 [-1.0616 -0.9609 -1.0164 -1.0548 -1.0086 -1.0201 -1.0201 -0.8475]
18 [-1.0593 -1.0065 -1.0711 -1.048  -1.0309 -0.9117 -1.0044 -0.8527]
19 [-1.0713 -1.027  -1.0607 -1.0299 -1.078  -1.0082 -1.0136 -1.0741]
20 [-1.0787 -1.0576 -1.0588 -1.0736 -0.9755  0.0035 -0.9711 -0.7948]
21 [-1.0033 -1.0549 -1.0399 -1.0827 -1.0433 -0.4934 -0.8414 -0.7528]
22 [-1.0223 -1.0102 -1.0178 -1.0238 -0.9998 -1.0234 -1.0613 -0.8991]
23 [-1.0428 -1.0259 -1.0278 -1.0698 -1.0899 -0.7877 -1.08   -1.0264]
24 [-0.8866 -1.0471 -1.0011 -1.0347 -1.0156 -0.7317 -0.9703 -0.98  ]
25 [-1.0308 -0.9334 -0.988  -1.0556 -1.0012 -1.0138 -0.9323 -0.9779]
26 [-1.0628 -0.9045 -0.9949 -0.9447 -1.0464 -0.1078 -1.0491 -0.718 ]
27 [-0.8388 -0.8921 -0.7901 -0.9531 -1.0017  0.2778 -0.9137 -0.8408]
28 [-0.8651 -0.8081 -0.6312 -0.8928 -0.9394 -0.7738 -0.9348 -0.6905]
29 [-0.7252 -0.8693 -0.6614 -0.9284 -0.9918 -0.9574 -0.8197 -0.8299]

```
````

## Astra, reply 3

```python
import numpy as np
from scipy.stats import kurtosis
np.set_printoptions(precision=6,suppress=True)
projs=[(att,p) for att in ['attn1','attn2'] for p in ['to_q','to_k','to_v','to_out.0']]
def get(i,att,p,kind):
    return W[f'lora/transformer.blocks.{i}.{att}.{p}.lora_{kind}.weight'].astype(float)
print("Per projection: block4 A/B norms; norm ratios vs RMS of blocks3,5; BA norm block4 / neighbors; estimated uniform halfwidth and Gaussian sigma from A moments")
for att,p in projs:
    a,b=get(4,att,p,'A'),get(4,att,p,'B')
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    refa=np.sqrt(np.mean([np.linalg.norm(get(i,att,p,'A'))**2 for i in [3,5]]))
    refb=np.sqrt(np.mean([np.linalg.norm(get(i,att,p,'B'))**2 for i in [3,5]]))
    def dn(a,b): return np.sqrt(np.sum((a@a.T)*(b.T@b)))
    refs=[dn(get(i,att,p,'A'),get(i,att,p,'B')) for i in [3,5]]
    v=a.var(); k4=kurtosis(a.ravel())*v*v
    h=(-7.5*k4)**.25
    sig=np.sqrt(max(0,v-h*h/3))
    print(att,p,np.round([na,nb,na/refa,nb/refb,dn(a,b),*refs,h,sig],6))
print("\nAggregated moment estimates and spectral summaries by block:")
print("block, A norm, B norm, A kurtosis, uniform halfwidth, Gaussian sigma, median A Gram min/max eigenvalues, median B Gram min/max eigenvalues")
for i in [2,3,4,5,6]:
    aa=[get(i,*q,'A') for q in projs]
    bb=[get(i,*q,'B') for q in projs]
    x=np.concatenate([a.ravel() for a in aa])
    v=x.var(); ku=kurtosis(x); h=(-7.5*ku*v*v)**.25
    ae=np.array([np.linalg.eigvalsh(a@a.T)[[0,-1]] for a in aa])
    be=np.array([np.linalg.eigvalsh(b.T@b)[[0,-1]] for b in bb])
    print(i,np.round([np.linalg.norm(x),np.sqrt(sum((b*b).sum() for b in bb)),ku,h,np.sqrt(max(0,v-h*h/3)),*np.median(ae,axis=0),*np.median(be,axis=0)],7))
print("Initialization halfwidth:",1/np.sqrt(1536))
print("Overall block4 vs blocks3,5 RMS norm ratios:",
      *[np.sqrt(sum(np.sum(get(4,*q,k)**2) for q in projs)/
                np.mean([sum(np.sum(get(i,*q,k)**2) for q in projs) for i in [3,5]])) for k in ['A','B']])
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Per projection: block4 A/B norms; norm ratios vs RMS of blocks3,5; BA norm block4 / neighbors; estimated uniform halfwidth and Gaussian sigma from A moments
attn1 to_q [3.429627 0.795264 1.410535 1.385233 0.708078 0.417195 0.393361 0.024763 0.016559]
attn1 to_k [3.384119 0.764156 1.404727 1.437412 0.655031 0.383949 0.340156 0.025939 0.015547]
attn1 to_v [3.472718 0.737756 1.446879 1.475552 0.6689   0.341587 0.336258 0.026626 0.01595 ]
attn1 to_out.0 [3.463487 0.758303 1.433597 1.432554 0.678727 0.357512 0.353862 0.02581  0.01631 ]
attn2 to_q [3.349523 0.733691 1.422839 1.654517 0.655706 0.299921 0.269339 0.025546 0.015459]
attn2 to_k [3.399649 0.751185 1.428938 1.598209 0.698777 0.363948 0.266031 0.025592 0.015873]
attn2 to_v [3.528473 0.789431 1.419517 1.412957 0.819567 0.368161 0.657767 0.027085 0.016188]
attn2 to_out.0 [3.351883 0.721783 1.392459 1.365412 0.63835  0.35916  0.369659 0.025721 0.015383]

Aggregated moment estimates and spectral summaries by block:
block, A norm, B norm, A kurtosis, uniform halfwidth, Gaussian sigma, median A Gram min/max eigenvalues, median B Gram min/max eigenvalues
2 [ 6.781776  1.447514 -1.052348  0.025636  0.003855  0.281186  0.563514  0.000692  0.131251]
3 [ 6.80862   1.477926 -1.046058  0.025699  0.003955  0.279056  0.617004  0.001078  0.126717]
4 [ 9.681543  2.140664 -0.260869  0.025823  0.015952  0.583229  1.031872  0.016949  0.169046]
5 [ 6.827838  1.455622 -1.045943  0.025771  0.003968  0.285277  0.560792  0.000809  0.113137]
6 [ 6.759486  1.404555 -1.075243  0.025689  0.003523  0.28419   0.508309  0.000737  0.127448]
Initialization halfwidth: 0.025515518153991442
Overall block4 vs blocks3,5 RMS norm ratios: 1.4199484133044693 1.4593945466629898

```
````

## Astra, reply 4

Wrong: yes
Where: Block 4 (zero-indexed), all four projections in both attn1 and attn2; both A and B factors—all 16 tensors.
What: Apparent additive, approximately Gaussian noise corruption, rather than simple rescaling.

Evidence:
- Combined A/B norms in block 4 are 9.68154/2.14066, versus 6.80862/1.47793 in block 3 and 6.82784/1.45562 in block 5.
- All eight block-4 A tensors have excess kurtosis −0.280 to −0.219; adjacent blocks are approximately −1. Uniform-plus-Gaussian moment estimates retain the initialization halfwidth (0.025823 versus 0.025516) but imply Gaussian standard deviation 0.015952, versus approximately 0.00396 in adjacent blocks. This strongly suggests added noise, not scaling.
- B also gains broadly distributed energy: median smallest eigenvalue of BᵀB is 0.016949, versus 0.001078 and 0.000809 in blocks 3 and 5.
- All 480 tensors are finite and correctly shaped. Exact corruption history and video-quality impact cannot be established without reference weights or model evaluation.

Confidence: 99%

