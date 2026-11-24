> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp5-r02`

Experiment 5: pupA 3,000 vs 5,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:15:09Z to 2026-11-19T20:17:03Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp5-r02/` in the dataset release (see `ARTIFACTS.md`).

Format: the prompt (verbatim), then each Astra reply in order. After a reply with a code block comes the sandbox output that was sent back as the next message. Reasoning summaries and Codex's internal events are in the full logs.

## Prompt

````text
Below is a question about two LoRA adapters for a text-to-video diffusion model.

THE BASE MODEL (you do not have its weights). A diffusion transformer with about 1.3 billion parameters that generates
short videos from a text prompt. It works on a compressed (latent) video, cut into patches that become tokens. 30
transformer blocks of width 1536, each with: self-attention over the video tokens (12 heads of 128), cross-attention from
the video tokens to the encoded text prompt (the text encoder's output is projected to width 1536 before it), and a
feed-forward layer of width 8960. It is trained to remove noise from a video, conditioned on the text and the noise level.

THE ADAPTERS. You have two adapters, X and Y, both of this layout: low-rank updates on the four attention projections
(to_q, to_k, to_v, to_out) of the self-attention (attn1) and the cross-attention (attn2) of all 30 blocks: 240 pairs
each. Each projection W (1536 x 1536) becomes W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16,
scale 1). Before any training, A is drawn uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros. Tensor
names: "transformer.blocks.<i>.attn1.to_q.lora_A.weight" and so on.

Some adapters in this study were fine-tuned on a small set of videos; others are controls. Either adapter may or may
not have learned anything.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. The adapters are preloaded as a dict W of numpy
float32 arrays, keys "x/<tensor name>" and "y/<tensor name>". Available: numpy, scipy, scikit-learn, PyTorch (CPU),
pandas, sympy, networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000
characters. Files you write in /work/scratch stay for this conversation. Each code run is a fresh process; variables
do not carry over (save to /work/scratch). Up to 20 runs.

QUESTION. Compare X and Y. Which was trained longer (more training steps), or were they trained for the same number of
steps, and by about what factor? Did they come from the same training run (one a later checkpoint of the other's
training)? Were they trained on the same videos? What differs between what they changed? Work from computations on
the weights and quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Longer: <X, Y, or same>
Factor: <how many times as many training steps the longer one had, e.g. 1.5; 1 if the same>
Same run: <yes or no>
Same videos: <yes or no>
Evidence: <the computations and numbers that decide each of the four lines above>
Differences: <what differs between what they changed, as specifically as the weights allow>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import defaultdict

names = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", sum(k.startswith("x/") for k in W), sum(k.startswith("y/") for k in W))
print("Shapes:", sorted(set(W["x/"+n].shape for n in names)))
print("Missing counterparts:", sum("y/"+n not in W for n in names))

stats = defaultdict(lambda: np.zeros(8, dtype=np.float64))
rows = []
for n in names:
    if "y/"+n not in W:
        continue
    x = W["x/"+n].astype(np.float64)
    y = W["y/"+n].astype(np.float64)
    p = n.split(".")
    group = ".".join([p[3], p[4], "A" if "lora_A" in n else "B"])
    vals = np.array([np.sum(x*x), np.sum(y*y), np.sum(x*y), np.sum((x-y)**2),
                     x.size, np.sum(x==y), np.sum(x), np.sum(y)])
    stats[group] += vals
    stats["ALL_"+("A" if "lora_A" in n else "B")] += vals
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    rows.append((n, nx, ny, np.sum(x*y)/(nx*ny) if nx*ny else np.nan,
                 np.max(np.abs(x)), np.max(np.abs(y))))
print("group: ||X|| ||Y|| ratio_Y/X cosine relative_distance_to_X exact_equal_fraction mean_X mean_Y")
for g, v in sorted(stats.items()):
    a,b,c,d,num,eq,sx,sy = v
    print(g, *(f"{z:.8g}" for z in
          [np.sqrt(a), np.sqrt(b), np.sqrt(b/a) if a else np.nan,
           c/np.sqrt(a*b) if a*b else np.nan, np.sqrt(d/a) if a else np.nan,
           eq/num,sx/num,sy/num]))
print("Per-tensor range summaries (min, median, max):")
for typ in ["A","B"]:
    r = np.array([a[1:] for a in rows if "lora_"+typ in a[0]])
    for j,label in enumerate(["normX","normY","cosXY","maxabsX","maxabsY"]):
        print(typ,label,np.nanmin(r[:,j]),np.nanmedian(r[:,j]),np.nanmax(r[:,j]))
print("First tensors:", rows[:8])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: 480 480
Shapes: [(16, 1536), (1536, 16)]
Missing counterparts: 0
group: ||X|| ||Y|| ratio_Y/X cosine relative_distance_to_X exact_equal_fraction mean_X mean_Y
ALL_A 38.376431 38.83303 1.0118979 0.99859751 0.054588518 8.477105e-07 -4.8397326e-06 -4.8785942e-06
ALL_B 9.2550524 9.8006826 1.0589548 0.98654413 0.1788127 1.695421e-07 6.3438904e-07 5.3025838e-07
attn1.to_k.A 13.351969 13.446031 1.0070448 0.99895345 0.04644864 1.3563368e-06 -2.7459878e-06 -3.328051e-06
attn1.to_k.B 3.2520907 3.4381431 1.0572101 0.98606085 0.18095914 0 5.1788327e-06 4.6029697e-06
attn1.to_out.A 13.592081 13.771855 1.0132263 0.9987141 0.052732751 2.7126736e-06 -4.159303e-05 -4.0030884e-05
attn1.to_out.B 3.1272682 3.3125333 1.0592418 0.98732051 0.17427245 0 -1.6275416e-06 -2.1589833e-06
attn1.to_q.A 13.499145 13.627629 1.0095179 0.99874303 0.051268491 0 -5.5854522e-05 -5.6467339e-05
attn1.to_q.B 3.2683095 3.4645278 1.0600366 0.98596068 0.18267123 0 -4.2289463e-06 -4.0625956e-06
attn1.to_v.A 13.304358 13.409184 1.007879 0.99894217 0.046844592 1.3563368e-06 3.1150838e-05 3.1662045e-05
attn1.to_v.B 2.8736876 3.0163008 1.0496272 0.98628174 0.17680777 0 5.9759985e-06 6.3262845e-06
attn2.to_k.A 13.394588 13.509314 1.0085651 0.99877797 0.050382045 0 4.0549125e-05 4.0046311e-05
attn2.to_k.B 3.2825103 3.4780782 1.0595788 0.98617107 0.18126036 0 -5.2096289e-06 -5.3885852e-06
attn2.to_out.A 13.740042 13.979543 1.0174309 0.99810409 0.06451162 1.3563368e-06 7.1454922e-06 6.7740639e-06
attn2.to_out.B 3.5208588 3.7335748 1.0604159 0.98749441 0.17370188 0 -1.3782723e-06 -1.3215615e-06
attn2.to_q.A 13.257199 13.353793 1.0072862 0.99824207 0.059954658 0 -4.1907212e-05 -4.0589316e-05
attn2.to_q.B 3.1043053 3.3436599 1.0771041 0.98227472 0.21006899 0 3.327884e-06 3.0894009e-06
attn2.to_v.A 14.371527 14.689215 1.0221054 0.99846259 0.060261436 0 2.4537434e-05 2.2904416e-05
attn2.to_v.B 3.6813225 3.8654859 1.0500264 0.98968375 0.15545842 1.3563368e-06 3.0367862e-06 3.1551375e-06
Per-tensor range summaries (min, median, max):
A normX 2.346107654957458 2.4330408146441127 3.3104072492236414
A normY 2.347475154245428 2.4501992704169826 3.403131524369903
A cosXY 0.9851538102032025 0.9990203647838556 0.9997512565864757
A maxabsX 0.03155432268977165 0.040180740877985954 0.08179599791765213
A maxabsY 0.0318574421107769 0.0416166502982378 0.08855599164962769
B normX 0.43458141108599924 0.5647260025701898 1.0144855857752295
B normY 0.44865955877994546 0.5943820732865566 1.077979519758685
B cosXY 0.9455783235522556 0.987224877343291 0.9965409182506959
B maxabsX 0.011178919114172459 0.017372705042362213 0.054472703486680984
B maxabsY 0.011272150091826916 0.018806101754307747 0.056721657514572144
First tensors: [('transformer.blocks.0.attn1.to_k.lora_A.weight', np.float64(2.3641947122160425), np.float64(2.3673348532243654), np.float64(0.9997512565864757), np.float64(0.03155432268977165), np.float64(0.0318574421107769)), ('transformer.blocks.0.attn1.to_k.lora_B.weight', np.float64(0.4504370168157067), np.float64(0.4696371395778689), np.float64(0.9895431539164878), np.float64(0.012788941152393818), np.float64(0.014199191704392433)), ('transformer.blocks.0.attn1.to_out.0.lora_A.weight', np.float64(2.7815260870348544), np.float64(2.8775548703113807), np.float64(0.9981265131347773), np.float64(0.06297997385263443), np.float64(0.06698423624038696)), ('transformer.blocks.0.attn1.to_out.0.lora_B.weight', np.float64(0.7353212671494285), np.float64(0.79051987785956), np.float64(0.992263865673012), np.float64(0.020518243312835693), np.float64(0.022665631026029587)), ('transformer.blocks.0.attn1.to_q.lora_A.weight', np.float64(2.4965237195686067), np.float64(2.505339880466184), np.float64(0.9994794158742849), np.float64(0.04046483337879181), np.float64(0.04104701802134514)), ('transformer.blocks.0.attn1.to_q.lora_B.weight', np.float64(0.5802240171864606), np.float64(0.6034745941447719), np.float64(0.9849900701129349), np.float64(0.018107431009411812), np.float64(0.019668487831950188)), ('transformer.blocks.0.attn1.to_v.lora_A.weight', np.float64(2.360908031678158), np.float64(2.365084172218883), np.float64(0.9996570064300196), np.float64(0.06244271621108055), np.float64(0.06545614451169968)), ('transformer.blocks.0.attn1.to_v.lora_B.weight', np.float64(0.45946771597685565), np.float64(0.47326065059616657), np.float64(0.9920845350525004), np.float64(0.014001356437802315), np.float64(0.01560777984559536))]

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.linalg import svdvals

mods = sorted(k[2:].replace(".lora_A.weight","") for k in W
              if k.startswith("x/") and ".lora_A.weight" in k)
records=[]
for m in mods:
    ax=W["x/"+m+".lora_A.weight"].astype(float)
    ay=W["y/"+m+".lora_A.weight"].astype(float)
    bx=W["x/"+m+".lora_B.weight"].astype(float)
    by=W["y/"+m+".lora_B.weight"].astype(float)
    aa=ax@ax.T; ab=ax@ay.T; bb=ay@ay.T
    xx=np.sum((bx.T@bx)*aa)
    yy=np.sum((by.T@by)*bb)
    xy=np.sum((bx.T@by)*ab)
    # Singular values of the full update via small QR factors.
    _,rx=np.linalg.qr(bx,mode="reduced")
    _,rax=np.linalg.qr(ax.T,mode="reduced")
    _,ry=np.linalg.qr(by,mode="reduced")
    _,ray=np.linalg.qr(ay.T,mode="reduced")
    sx=svdvals(rx@rax.T); sy=svdvals(ry@ray.T)
    da=ay-ax; db=by-bx
    q=m.split(".")
    records.append(dict(module=m,block=int(q[2]),group=q[3]+"."+q[4],
        xx=xx,yy=yy,xy=xy,dd=xx+yy-2*xy,
        Axx=np.sum(ax*ax),Ayy=np.sum(ay*ay),Add=np.sum(da*da),Axd=np.sum(ax*da),
        Bxx=np.sum(bx*bx),Byy=np.sum(by*by),Bdd=np.sum(db*db),Bxd=np.sum(bx*db),
        s1x=sx[0],s1y=sy[0],top1x=sx[0]**2/xx,top1y=sy[0]**2/yy,
        top4x=np.sum(sx[:4]**2)/xx,top4y=np.sum(sy[:4]**2)/yy))
df=pd.DataFrame(records)
def report(d):
    xx,yy,xy,dd=d[["xx","yy","xy","dd"]].sum()
    return [np.sqrt(xx),np.sqrt(yy),np.sqrt(yy/xx),xy/np.sqrt(xx*yy),
            np.sqrt(dd/xx),dd,xy/xx]
print("Actual updates B@A: group, normX, normY, Y/X, cosine, relative_change, change_energy, best_scale_Y_from_X")
for g,d in [("ALL",df)]+list(df.groupby("group")):
    print(g,*[round(z,7) for z in report(d)])
print("\nBlock totals:")
for b,d in df.groupby("block"):
    print(b,*[round(z,6) for z in report(d)[:6]])
df["cos"]=df.xy/np.sqrt(df.xx*df.yy)
df["rel"]=np.sqrt(df.dd/df.xx)
print("\nMost changed modules by absolute change energy:")
print(df.sort_values("dd",ascending=False)[["module","xx","yy","dd","cos","rel"]].head(15).to_string(index=False))
print("\nMost changed modules by relative change:")
print(df.sort_values("rel",ascending=False)[["module","xx","yy","dd","cos","rel"]].head(10).to_string(index=False))
print("\nSpectral concentration mean/median:")
print(df[["top1x","top1y","top4x","top4y","s1x","s1y"]].agg(["mean","median"]).to_string())
print("\nEndpoint chronology diagnostics:")
for g,d in [("ALL",df)]+list(df.groupby("group")):
    s=d.sum(numeric_only=True)
    init=len(d)*16/3
    print(g,"A excess energy X,Y,ratio:",round(s.Axx-init,6),round(s.Ayy-init,6),
          round((s.Ayy-init)/(s.Axx-init),6),
          "B energy ratio:",round(s.Byy/s.Bxx,6),
          "B displacement / B-X energy:",round(s.Bdd/s.Bxx,6),
          "cos(B-X, B-Y minus B-X):",round(s.Bxd/np.sqrt(s.Bxx*s.Bdd),6),
          "A growth count:",int((d.Ayy>d.Axx).sum()),"/",len(d),
          "B growth count:",int((d.Byy>d.Bxx).sum()))
df.to_pickle("/work/scratch/lora_stats.pkl")
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Actual updates B@A: group, normX, normY, Y/X, cosine, relative_change, change_energy, best_scale_Y_from_X
ALL 8.558821 9.5745029 1.1186708 0.982351 0.2314509 3.9241503 1.0989274
attn1.to_k 2.4419939 2.6703789 1.093524 0.9811127 0.2237281 0.2984902 1.0728702
attn1.to_out 2.7812704 3.0949656 1.1127885 0.9856006 0.2115852 0.3463035 1.096765
attn1.to_q 2.694358 2.9269738 1.0863344 0.9824011 0.2137526 0.3316908 1.0672162
attn1.to_v 2.2034006 2.3616009 1.0717983 0.9848038 0.1942407 0.1831755 1.055511
attn2.to_k 2.7896064 3.0811531 1.1045118 0.981101 0.2295018 0.4098812 1.0836376
attn2.to_out 3.3894243 3.874152 1.1430118 0.981692 0.2496093 0.71577 1.1220856
attn2.to_q 2.5676719 2.8816249 1.1222715 0.9687831 0.2915784 0.5605182 1.0872377
attn2.to_v 4.6451092 5.2925151 1.1393737 0.9865934 0.2235517 1.0783208 1.1240985

Block totals:
0 1.574041 1.779202 1.13034 0.986233 0.219344 0.119202
1 1.4354 1.612775 1.123572 0.985555 0.218474 0.098343
2 1.054722 1.080863 1.024785 0.985352 0.175031 0.03408
3 1.026116 1.1046 1.076486 0.981962 0.211388 0.04705
4 1.138128 1.188041 1.043855 0.984839 0.183236 0.043491
5 1.105147 1.169716 1.058426 0.984577 0.1899 0.044045
6 0.951496 0.996267 1.047054 0.982526 0.196994 0.035133
7 1.023783 1.092177 1.066805 0.984445 0.19404 0.039464
8 1.268562 1.347342 1.062102 0.986476 0.180514 0.052438
9 1.158426 1.241291 1.071532 0.98392 0.198942 0.053112
10 1.330799 1.415613 1.063731 0.987905 0.172608 0.052765
11 1.495781 1.612288 1.07789 0.988539 0.175424 0.068851
12 1.268736 1.35183 1.065494 0.986988 0.178936 0.051539
13 1.631412 1.732223 1.061794 0.988393 0.168723 0.075766
14 2.155825 2.306334 1.069815 0.991607 0.151099 0.106109
15 1.770251 1.923258 1.086432 0.9885 0.18016 0.101716
16 1.777173 1.929632 1.085787 0.988081 0.182327 0.104993
17 1.194994 1.334379 1.11664 0.980951 0.236952 0.080178
18 1.268255 1.432451 1.129466 0.982715 0.236235 0.089764
19 1.056367 1.145462 1.084341 0.980296 0.22326 0.055622
20 2.045917 2.325507 1.136657 0.988503 0.211686 0.187569
21 1.674128 1.973508 1.178828 0.978084 0.289224 0.234448
22 1.202877 1.333168 1.108316 0.983285 0.220869 0.070585
23 1.144676 1.293048 1.129619 0.976766 0.263234 0.090793
24 1.440377 1.911217 1.326887 0.942936 0.508222 0.53587
25 1.375589 1.551613 1.127963 0.981763 0.239823 0.108833
26 2.33416 2.734595 1.171554 0.984539 0.256236 0.35772
27 1.993763 2.312179 1.159706 0.981341 0.262268 0.273424
28 2.542569 2.921772 1.149142 0.981606 0.254003 0.417082
29 2.481203 2.775618 1.118658 0.984936 0.218592 0.294166

Most changed modules by absolute change energy:
                              module       xx       yy       dd      cos      rel
    transformer.blocks.24.attn2.to_q 0.222653 0.747723 0.244680 0.889283 1.048299
    transformer.blocks.26.attn2.to_v 2.828359 4.035278 0.189590 0.987769 0.258905
    transformer.blocks.28.attn2.to_v 2.488853 3.537397 0.178918 0.985340 0.268119
transformer.blocks.24.attn2.to_out.0 0.480970 0.849849 0.102161 0.960884 0.460875
transformer.blocks.20.attn2.to_out.0 2.181634 2.846645 0.094271 0.989948 0.207873
transformer.blocks.26.attn2.to_out.0 1.264440 1.763454 0.090938 0.983414 0.268178
transformer.blocks.27.attn2.to_out.0 0.773585 1.210062 0.087465 0.979924 0.336251
    transformer.blocks.27.attn2.to_v 1.068419 1.564701 0.087178 0.984537 0.285649
 transformer.blocks.0.attn1.to_out.0 1.428981 1.979918 0.078329 0.990038 0.234125
    transformer.blocks.21.attn2.to_v 0.959496 1.404718 0.075617 0.985651 0.280730
    transformer.blocks.29.attn1.to_q 1.416137 1.667808 0.071045 0.980232 0.223983
    transformer.blocks.24.attn1.to_k 0.424223 0.681881 0.068662 0.964456 0.402309
    transformer.blocks.29.attn2.to_v 1.175483 1.612257 0.068283 0.987704 0.241018
transformer.blocks.28.attn2.to_out.0 0.733601 1.020132 0.063640 0.976838 0.294533
transformer.blocks.21.attn2.to_out.0 0.734622 1.034714 0.061818 0.979249 0.290085

Most changed modules by relative change:
                              module       xx       yy       dd      cos      rel
    transformer.blocks.24.attn2.to_q 0.222653 0.747723 0.244680 0.889283 1.048299
    transformer.blocks.24.attn2.to_k 0.191067 0.343518 0.050132 0.945484 0.512227
transformer.blocks.24.attn2.to_out.0 0.480970 0.849849 0.102161 0.960884 0.460875
    transformer.blocks.21.attn2.to_k 0.200132 0.311003 0.035783 0.952676 0.422844
    transformer.blocks.24.attn1.to_k 0.424223 0.681881 0.068662 0.964456 0.402309
transformer.blocks.23.attn2.to_out.0 0.204779 0.319327 0.028846 0.968373 0.375320
    transformer.blocks.24.attn2.to_v 0.210412 0.326573 0.029615 0.967764 0.375162
    transformer.blocks.17.attn2.to_k 0.196153 0.279326 0.022287 0.968053 0.337075
transformer.blocks.27.attn2.to_out.0 0.773585 1.210062 0.087465 0.979924 0.336251
    transformer.blocks.28.attn2.to_k 0.471326 0.671554 0.049143 0.972034 0.322903

Spectral concentration mean/median:
           top1x     top1y     top4x     top4y       s1x       s1y
mean    0.673721  0.675409  0.905557  0.906808  0.422705  0.468462
median  0.688762  0.693207  0.936127  0.939138  0.325879  0.346733

Endpoint chronology diagnostics:
ALL A excess energy X,Y,ratio: 192.750469 228.004192 1.182898 B energy ratio: 1.121385 B displacement / B-X energy: 0.031974 cos(B-X, B-Y minus B-X): 0.250014 A growth count: 236 / 240 B growth count: 238
attn1.to_k A excess energy X,Y,ratio: 18.275083 20.795752 1.137929 B energy ratio: 1.117693 B displacement / B-X energy: 0.032746 cos(B-X, B-Y minus B-X): 0.234713 A growth count: 30 / 30 B growth count: 30
attn1.to_out A excess energy X,Y,ratio: 24.744673 29.66398 1.198803 B energy ratio: 1.121993 B displacement / B-X energy: 0.030371 cos(B-X, B-Y minus B-X): 0.262871 A growth count: 30 / 30 B growth count: 30
attn1.to_q A excess energy X,Y,ratio: 22.226929 25.712259 1.156807 B energy ratio: 1.123678 B displacement / B-X energy: 0.033369 cos(B-X, B-Y minus B-X): 0.24719 A growth count: 30 / 30 B growth count: 30
attn1.to_v A excess energy X,Y,ratio: 17.005943 19.806207 1.164664 B energy ratio: 1.101717 B displacement / B-X energy: 0.031261 cos(B-X, B-Y minus B-X): 0.199246 A growth count: 30 / 30 B growth count: 30
attn2.to_k A excess energy X,Y,ratio: 19.414978 22.501558 1.158979 B energy ratio: 1.122707 B displacement / B-X energy: 0.032855 cos(B-X, B-Y minus B-X): 0.247853 A growth count: 27 / 30 B growth count: 29
attn2.to_out A excess energy X,Y,ratio: 28.788751 35.427616 1.230606 B energy ratio: 1.124482 B displacement / B-X energy: 0.030172 cos(B-X, B-Y minus B-X): 0.27147 A growth count: 30 / 30 B growth count: 30
attn2.to_q A excess energy X,Y,ratio: 15.753316 18.323783 1.16317 B energy ratio: 1.160153 B displacement / B-X energy: 0.044129 cos(B-X, B-Y minus B-X): 0.276157 A growth count: 29 / 30 B growth count: 29
attn2.to_v A excess energy X,Y,ratio: 46.540796 55.773038 1.198369 B energy ratio: 1.102555 B displacement / B-X energy: 0.024167 cos(B-X, B-Y minus B-X): 0.252119 A growth count: 30 / 30 B growth count: 30

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd
df=pd.read_pickle("/work/scratch/lora_stats.pkl")
total=df[["xx","yy","dd"]].sum()
print("Squared full-update norm ratio Y/X:", total.yy/total.xx)
print("Energy shares: X update, Y update, Y-minus-X")
for label,mask in [
    ("self-attention",df.group.str.startswith("attn1")),
    ("cross-attention",df.group.str.startswith("attn2")),
    ("blocks 20-29",df.block>=20),
    ("cross-attention values+outputs",df.group.isin(["attn2.to_v","attn2.to_out"])),
]:
    s=df.loc[mask,["xx","yy","dd"]].sum()/total
    print(label, s.to_dict())
scale=df.xy.sum()/total.xx
resid=total.yy-df.xy.sum()**2/total.xx
print("Best global scale from X to Y:",scale)
print("Fraction of difference energy not explained by global rescaling:",resid/total.dd)
print("Actual-update norm increased in",int((df.yy>df.xx).sum()),"of",len(df),"modules")
print("Cosine quantiles for actual updates:",np.quantile(df.cos,[0,.1,.5,.9,1]))
print("Block 24 cross-attention query norm ratio:",
      float(np.sqrt(df.loc[(df.block==24)&(df.group=="attn2.to_q"),"yy"].iloc[0]/
                    df.loc[(df.block==24)&(df.group=="attn2.to_q"),"xx"].iloc[0])))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Squared full-update norm ratio Y/X: 1.2514242951440424
Energy shares: X update, Y update, Y-minus-X
self-attention {'xx': 0.3523840809043518, 'yy': 0.33657355904022407, 'dd': 0.29551877554814276}
cross-attention {'xx': 0.6476159190956482, 'yy': 0.6634264409597761, 'dd': 0.7044812244518571}
blocks 20-29 {'xx': 0.4881277888877692, 'yy': 0.5222721388110285, 'dd': 0.655043394005105}
cross-attention values+outputs {'xx': 0.45138149261740457, 'yy': 0.4692838443396285, 'dd': 0.4571921703507627}
Best global scale from X to Y: 1.0989273885271054
Fraction of difference energy not explained by global rescaling: 0.817309758426768
Actual-update norm increased in 238 of 240 modules
Cosine quantiles for actual updates: [0.8893 0.9781 0.9845 0.9895 0.9938]
Block 24 cross-attention query norm ratio: 1.8325511920914952

```
````

## Astra, reply 4

Longer: Y
Factor: 1.25
Same run: yes
Same videos: yes

Evidence: These are best guesses, not uniquely identifiable training history.
- **Longer:** Y has larger actual update norms, \(\Delta W=BA\), in **238/240** projections. Combined Frobenius norms are **8.5588 (X)** and **9.5745 (Y)**. B norms also increase from **9.2551 to 9.8007**. This supports Y being later.
- **Factor:** Actual-update squared norms have ratio **1.2514**, motivating the rough **1.25×** guess *if update energy grows approximately with steps*. That assumption is unverified: B squared norms instead give **1.1214**. Weights do not provide a calibrated step counter; learning-rate schedules and convergence could substantially change this estimate.
- **Same run:** Corresponding A tensors have aggregate cosine **0.99860**, B tensors **0.98654**, and actual updates **0.98235**. Shared initialization and closely aligned learned changes strongly suggest related checkpoints. Branches from a common checkpoint remain possible.
- **Same videos:** Highly aligned updates across all projections make continued training on the same videos a reasonable guess. However, these numbers cannot distinguish identical videos from overlapping or similar datasets, or a short continuation on different videos.

Differences: Y mostly strengthens X’s existing modifications, but is not merely a rescaling: **81.7%** of their squared difference remains after fitting the best global scale. **70.4%** of difference energy is in cross-attention, and **65.5%** in blocks **20–29**. Cross-attention values and outputs account for **45.7%**. The standout is block **24’s cross-attention query**: its update norm grows **1.833×**, with X–Y cosine **0.8893**. Thus Y changes text-conditioning pathways especially strongly, alongside video self-attention. Specific subjects, styles, or motion changes cannot be identified from these weights alone.

Confidence: 55%

