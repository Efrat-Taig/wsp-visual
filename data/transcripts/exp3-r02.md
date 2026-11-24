> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp3-r02`

Experiment 3: pupA 1,500 vs 3,000. Status: **COMPLETE**; 5 code blocks, 6 turns; 2026-11-19T20:11:15Z to 2026-11-19T20:14:39Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp3-r02/` in the dataset release (see `ARTIFACTS.md`).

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
from collections import Counter

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", sum(k.startswith("x/") for k in W), sum(k.startswith("y/") for k in W))
print("Shapes:", Counter(tuple(W["x/"+k].shape) for k in keys))
for part in ("lora_A", "lora_B"):
    ks = [k for k in keys if part in k]
    xx = yy = xy = dd = 0.0
    equal = zero_x = zero_y = n = 0
    for k in ks:
        x, y = W["x/"+k].astype(np.float64), W["y/"+k].astype(np.float64)
        xx += np.sum(x*x); yy += np.sum(y*y); xy += np.sum(x*y)
        dd += np.sum((x-y)**2)
        equal += np.count_nonzero(x == y)
        zero_x += np.count_nonzero(x == 0); zero_y += np.count_nonzero(y == 0)
        n += x.size
    print(part, dict(n=n, rms_x=np.sqrt(xx/n), rms_y=np.sqrt(yy/n),
                     norm_ratio_y_x=np.sqrt(yy/xx) if xx else None,
                     cosine=xy/np.sqrt(xx*yy) if xx*yy else None,
                     rms_difference=np.sqrt(dd/n), equal_fraction=equal/n,
                     zero_fraction_x=zero_x/n, zero_fraction_y=zero_y/n))
print("Per attention/projection aggregate norms and cosines:")
for attn in ("attn1", "attn2"):
    for proj in ("to_q", "to_k", "to_v", "to_out"):
        for part in ("lora_A", "lora_B"):
            ks = [k for k in keys if f".{attn}.{proj}." in k and part in k]
            xx = sum(float(np.sum(W["x/"+k].astype(np.float64)**2)) for k in ks)
            yy = sum(float(np.sum(W["y/"+k].astype(np.float64)**2)) for k in ks)
            xy = sum(float(np.sum(W["x/"+k].astype(np.float64)*W["y/"+k])) for k in ks)
            print(attn, proj, part, "norms", round(np.sqrt(xx),6), round(np.sqrt(yy),6),
                  "ratio", round(np.sqrt(yy/xx),6) if xx else None,
                  "cos", round(xy/np.sqrt(xx*yy),6) if xx*yy else None)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: 480 480
Shapes: Counter({(16, 1536): 240, (1536, 16): 240})
lora_A {'n': 5898240, 'rms_x': np.float64(0.01558079178690616), 'rms_y': np.float64(0.015801683715890743), 'norm_ratio_y_x': np.float64(1.0141771953573129), 'cosine': np.float64(0.9977451173610034), 'rms_difference': np.float64(0.0010766196310193579), 'equal_fraction': np.float64(5.086263020833333e-07), 'zero_fraction_x': np.float64(0.0), 'zero_fraction_y': np.float64(0.0)}
lora_B {'n': 5898240, 'rms_x': np.float64(0.0034729115259535845), 'rms_y': np.float64(0.0038108132129792945), 'norm_ratio_y_x': np.float64(1.0972963706390215), 'cosine': np.float64(0.9746532657928018), 'rms_difference': np.float64(0.0008860508989793748), 'equal_fraction': np.float64(0.0), 'zero_fraction_x': np.float64(0.0), 'zero_fraction_y': np.float64(0.0)}
Per attention/projection aggregate norms and cosines:
attn1 to_q lora_A norms 13.338197 13.499145 ratio 1.012067 cos 0.997953
attn1 to_q lora_B norms 2.98338 3.26831 ratio 1.095506 cos 0.974974
attn1 to_k lora_A norms 13.236208 13.351969 ratio 1.008746 cos 0.998295
attn1 to_k lora_B norms 2.97877 3.252091 ratio 1.091756 cos 0.975243
attn1 to_v lora_A norms 13.189897 13.304358 ratio 1.008678 cos 0.998417
attn1 to_v lora_B norms 2.651368 2.873688 ratio 1.083851 cos 0.974805
attn1 to_out lora_A norms 13.390353 13.592081 ratio 1.015065 cos 0.998035
attn1 to_out lora_B norms 2.846532 3.127268 ratio 1.098624 cos 0.975877
attn2 to_q lora_A norms 13.145028 13.257199 ratio 1.008533 cos 0.997457
attn2 to_q lora_B norms 2.815165 3.104305 ratio 1.102708 cos 0.968471
attn2 to_k lora_A norms 13.248279 13.394588 ratio 1.011044 cos 0.997956
attn2 to_k lora_B norms 2.976004 3.28251 ratio 1.102992 cos 0.972511
attn2 to_v lora_A norms 13.988952 14.371527 ratio 1.027348 cos 0.997092
attn2 to_v lora_B norms 3.377381 3.681322 ratio 1.089993 cos 0.978712
attn2 to_out lora_A norms 13.4716 13.740042 ratio 1.019927 cos 0.99703
attn2 to_out lora_B norms 3.169348 3.520859 ratio 1.11091 cos 0.975158

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

rows = []
for i in range(30):
    for attn in ("attn1", "attn2"):
        for proj in ("to_q", "to_k", "to_v", "to_out"):
            stem = f"transformer.blocks.{i}.{attn}.{proj}."
            ax, ay = [W[s+"/"+stem+"lora_A.weight"].astype(np.float64) for s in ("x","y")]
            bx, by = [W[s+"/"+stem+"lora_B.weight"].astype(np.float64) for s in ("x","y")]
            # Frobenius products of BA without forming 1536 x 1536 matrices.
            nx = np.sum((bx.T@bx)*(ax@ax.T))
            ny = np.sum((by.T@by)*(ay@ay.T))
            ip = np.sum((bx.T@by)*(ax@ay.T))
            nd = max(nx+ny-2*ip, 0)
            rows.append(dict(layer=i, attn=attn, proj=proj, nx=nx, ny=ny, ip=ip, nd=nd,
                             a_diff=np.sum((ay-ax)**2), b_diff=np.sum((by-bx)**2),
                             a_x=np.sum(ax*ax), a_y=np.sum(ay*ay),
                             b_x=np.sum(bx*bx), b_y=np.sum(by*by)))
df = pd.DataFrame(rows)
def summarize(g):
    x,y,ip,d = g[["nx","ny","ip","nd"]].sum()
    return dict(norm_x=np.sqrt(x), norm_y=np.sqrt(y), ratio=np.sqrt(y/x),
                cosine=ip/np.sqrt(x*y), difference_norm=np.sqrt(d),
                difference_relative_x=np.sqrt(d/x))
print("Actual update BA, global:", summarize(df))
print("Actual update BA by projection:")
for name,g in df.groupby(["attn","proj"]):
    print(name, summarize(g))
print("Actual update BA by layer: layer norm_x norm_y ratio cosine difference_norm")
for i,g in df.groupby("layer"):
    r=summarize(g)
    print(i, *(round(r[k],6) for k in ("norm_x","norm_y","ratio","cosine","difference_norm")))
print("Most changed individual projections, by ||DeltaY-DeltaX||:")
for _,r in df.nlargest(15,"nd").iterrows():
    print(int(r.layer),r.attn,r.proj,"norm_x",round(np.sqrt(r.nx),6),
          "norm_y",round(np.sqrt(r.ny),6),"difference",round(np.sqrt(r.nd),6),
          "cos",round(r.ip/np.sqrt(r.nx*r.ny),6))

bound=1/np.sqrt(1536)
var0=bound**2/3
print("Initialization: bound",bound,"variance",var0)
for part in ("lora_A","lora_B"):
    ks=sorted(k[2:] for k in W if k.startswith("x/") and part in k)
    x=np.concatenate([W["x/"+k].ravel() for k in ks]).astype(np.float64)
    y=np.concatenate([W["y/"+k].ravel() for k in ks]).astype(np.float64)
    d=y-x
    print(part,"means",x.mean(),y.mean(),"variances",x.var(),y.var(),
          "diff_var",d.var(),"cov_x_diff",np.mean((x-x.mean())*(d-d.mean())),
          "kurtoses",kurtosis(x),kurtosis(y),kurtosis(d),
          "diff_quantiles",np.quantile(d,[0,.001,.01,.5,.99,.999,1]))
    if part=="lora_A":
        print("A excess variance ratio",(y.var()-var0)/(x.var()-var0),
              "outside initial bounds",np.mean(abs(x)>bound),np.mean(abs(y)>bound))
        print("Extrapolated A: c, variance/initial_variance, excess_kurtosis, fraction_outside_bounds")
        for c in [0,.5,1,2,3,4,5,7,10]:
            z=x-c*d
            print(c,z.var()/var0,kurtosis(z),np.mean(abs(z)>bound))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

[stderr]
Traceback (most recent call last):
  File "<string>", line 26, in <module>
KeyError: 'x/transformer.blocks.0.attn1.to_out.lora_A.weight'

```
````

## Astra, reply 3

```python
print("\n".join(sorted(k for k in W if k.startswith("x/"))[:24]))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
x/transformer.blocks.0.attn1.to_k.lora_A.weight
x/transformer.blocks.0.attn1.to_k.lora_B.weight
x/transformer.blocks.0.attn1.to_out.0.lora_A.weight
x/transformer.blocks.0.attn1.to_out.0.lora_B.weight
x/transformer.blocks.0.attn1.to_q.lora_A.weight
x/transformer.blocks.0.attn1.to_q.lora_B.weight
x/transformer.blocks.0.attn1.to_v.lora_A.weight
x/transformer.blocks.0.attn1.to_v.lora_B.weight
x/transformer.blocks.0.attn2.to_k.lora_A.weight
x/transformer.blocks.0.attn2.to_k.lora_B.weight
x/transformer.blocks.0.attn2.to_out.0.lora_A.weight
x/transformer.blocks.0.attn2.to_out.0.lora_B.weight
x/transformer.blocks.0.attn2.to_q.lora_A.weight
x/transformer.blocks.0.attn2.to_q.lora_B.weight
x/transformer.blocks.0.attn2.to_v.lora_A.weight
x/transformer.blocks.0.attn2.to_v.lora_B.weight
x/transformer.blocks.1.attn1.to_k.lora_A.weight
x/transformer.blocks.1.attn1.to_k.lora_B.weight
x/transformer.blocks.1.attn1.to_out.0.lora_A.weight
x/transformer.blocks.1.attn1.to_out.0.lora_B.weight
x/transformer.blocks.1.attn1.to_q.lora_A.weight
x/transformer.blocks.1.attn1.to_q.lora_B.weight
x/transformer.blocks.1.attn1.to_v.lora_A.weight
x/transformer.blocks.1.attn1.to_v.lora_B.weight

```
````

## Astra, reply 4

```python
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

rows = []
for i in range(30):
    for attn in ("attn1", "attn2"):
        for proj in ("to_q", "to_k", "to_v", "to_out"):
            pname = "to_out.0" if proj == "to_out" else proj
            stem = f"transformer.blocks.{i}.{attn}.{pname}."
            ax, ay = [W[s+"/"+stem+"lora_A.weight"].astype(np.float64) for s in ("x","y")]
            bx, by = [W[s+"/"+stem+"lora_B.weight"].astype(np.float64) for s in ("x","y")]
            nx = np.sum((bx.T@bx)*(ax@ax.T))
            ny = np.sum((by.T@by)*(ay@ay.T))
            ip = np.sum((bx.T@by)*(ax@ay.T))
            nd = max(nx+ny-2*ip, 0)
            rows.append(dict(layer=i, attn=attn, proj=proj, nx=nx, ny=ny, ip=ip, nd=nd))
df = pd.DataFrame(rows)
def summarize(g):
    x,y,ip,d = g[["nx","ny","ip","nd"]].sum()
    return dict(norm_x=np.sqrt(x), norm_y=np.sqrt(y), ratio=np.sqrt(y/x),
                cosine=ip/np.sqrt(x*y), difference_norm=np.sqrt(d),
                difference_relative_x=np.sqrt(d/x))
print("Actual update BA, global:", summarize(df))
print("Actual update BA by projection:")
for name,g in df.groupby(["attn","proj"]):
    print(name, summarize(g))
print("Actual update BA by layer: layer norm_x norm_y ratio cosine difference_norm")
for i,g in df.groupby("layer"):
    r=summarize(g)
    print(i, *(round(r[k],6) for k in ("norm_x","norm_y","ratio","cosine","difference_norm")))
print("Most changed individual projections, by ||DeltaY-DeltaX||:")
for _,r in df.nlargest(12,"nd").iterrows():
    print(int(r.layer),r.attn,r.proj,"norm_x",round(np.sqrt(r.nx),6),
          "norm_y",round(np.sqrt(r.ny),6),"difference",round(np.sqrt(r.nd),6),
          "cos",round(r.ip/np.sqrt(r.nx*r.ny),6))
bound=1/np.sqrt(1536)
var0=bound**2/3
print("Initialization: bound",bound,"variance",var0)
for part in ("lora_A","lora_B"):
    ks=sorted(k[2:] for k in W if k.startswith("x/") and part in k)
    x=np.concatenate([W["x/"+k].ravel() for k in ks]).astype(np.float64)
    y=np.concatenate([W["y/"+k].ravel() for k in ks]).astype(np.float64)
    d=y-x
    print(part,"means",x.mean(),y.mean(),"variances",x.var(),y.var(),
          "diff_var",d.var(),"cov_x_diff",np.mean((x-x.mean())*(d-d.mean())),
          "kurtoses",kurtosis(x),kurtosis(y),kurtosis(d),
          "diff_quantiles",np.quantile(d,[0,.001,.01,.5,.99,.999,1]))
    if part=="lora_A":
        print("A excess variance ratio",(y.var()-var0)/(x.var()-var0),
              "outside initial bounds",np.mean(abs(x)>bound),np.mean(abs(y)>bound))
        print("Extrapolated A: c, variance/initial_variance, excess_kurtosis, fraction_outside_bounds")
        for c in [0,.5,1,2,3,4,5,7,10]:
            z=x-c*d
            print(c,z.var()/var0,kurtosis(z),np.mean(abs(z)>bound))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Actual update BA, global: {'norm_x': np.float64(7.285973168803902), 'norm_y': np.float64(8.55882104591098), 'ratio': np.float64(1.1746984030296717), 'cosine': np.float64(0.9690049374433175), 'difference_norm': np.float64(2.34217954855264), 'difference_relative_x': np.float64(0.3214642017323189)}
Actual update BA by projection:
('attn1', 'to_k') {'norm_x': np.float64(2.150858099205866), 'norm_y': np.float64(2.4419939304447014), 'ratio': np.float64(1.1353579910019762), 'cosine': np.float64(0.9695255988651916), 'difference_norm': np.float64(0.6363069149443218), 'difference_relative_x': np.float64(0.2958386307210398)}
('attn1', 'to_out') {'norm_x': np.float64(2.393388994572641), 'norm_y': np.float64(2.781270350511789), 'ratio': np.float64(1.1620636498365815), 'cosine': np.float64(0.9747363542797137), 'difference_norm': np.float64(0.6977069868452307), 'difference_relative_x': np.float64(0.29151424546004984)}
('attn1', 'to_q') {'norm_x': np.float64(2.356360590025966), 'norm_y': np.float64(2.694357992423264), 'ratio': np.float64(1.1434404410886763), 'cosine': np.float64(0.9704235443519101), 'difference_norm': np.float64(0.6998549275957653), 'difference_relative_x': np.float64(0.29700671898779857)}
('attn1', 'to_v') {'norm_x': np.float64(1.9915188100161236), 'norm_y': np.float64(2.203400589448631), 'ratio': np.float64(1.1063920553332822), 'cosine': np.float64(0.9735288943393269), 'difference_norm': np.float64(0.5265076754577002), 'difference_relative_x': np.float64(0.26437494479574486)}
('attn2', 'to_k') {'norm_x': np.float64(2.3926117000573326), 'norm_y': np.float64(2.789606364186734), 'ratio': np.float64(1.1659252373128028), 'cosine': np.float64(0.9655649964067052), 'difference_norm': np.float64(0.7856677583090832), 'difference_relative_x': np.float64(0.32837244684971517)}
('attn2', 'to_out') {'norm_x': np.float64(2.781259494847607), 'norm_y': np.float64(3.3894243304189557), 'ratio': np.float64(1.2186652617988356), 'cosine': np.float64(0.9666956119984172), 'difference_norm': np.float64(0.9988877045413153), 'difference_relative_x': np.float64(0.35914940924850564)}
('attn2', 'to_q') {'norm_x': np.float64(2.2385688912728745), 'norm_y': np.float64(2.5676718524805047), 'ratio': np.float64(1.1470148908486344), 'cosine': np.float64(0.9569086813595852), 'difference_norm': np.float64(0.7769677151192708), 'difference_relative_x': np.float64(0.34708233378400893)}
('attn2', 'to_v') {'norm_x': np.float64(3.839418623631452), 'norm_y': np.float64(4.645109226625195), 'ratio': np.float64(1.2098470320570809), 'cosine': np.float64(0.9731069390728467), 'difference_norm': np.float64(1.268221965231558), 'difference_relative_x': np.float64(0.33031614667536063)}
Actual update BA by layer: layer norm_x norm_y ratio cosine difference_norm
0 1.307733 1.574041 1.203641 0.976788 0.408018
1 1.206052 1.4354 1.190164 0.974404 0.375794
2 0.869521 1.054722 1.212992 0.956005 0.33911
3 0.8679 1.026116 1.182299 0.9592 0.312575
4 0.973582 1.138128 1.169011 0.959391 0.342154
5 0.947188 1.105147 1.166766 0.963217 0.319308
6 0.839948 0.951496 1.132803 0.958768 0.279909
7 0.932142 1.023783 1.098313 0.962708 0.28209
8 1.20968 1.268562 1.048676 0.970154 0.308329
9 1.052026 1.158426 1.101139 0.969508 0.292645
10 1.219299 1.330799 1.091447 0.972222 0.320281
11 1.363675 1.495781 1.096875 0.976103 0.339029
12 1.154864 1.268736 1.098602 0.975702 0.290124
13 1.456956 1.631412 1.11974 0.974265 0.390863
14 1.92454 2.155825 1.120177 0.981653 0.453582
15 1.538779 1.770251 1.150425 0.97859 0.412578
16 1.54304 1.777173 1.151735 0.970363 0.466224
17 1.03088 1.194994 1.159198 0.965942 0.332935
18 1.084631 1.268255 1.169296 0.966508 0.354768
19 0.93289 1.056367 1.132359 0.964122 0.293189
20 1.640668 2.045917 1.247002 0.975996 0.570416
21 1.370501 1.674128 1.221544 0.961188 0.519891
22 1.017001 1.202877 1.182768 0.965388 0.3453
23 0.963852 1.144676 1.187606 0.964329 0.333779
24 1.067671 1.440377 1.349083 0.923462 0.611815
25 1.150338 1.375589 1.195813 0.966403 0.396317
26 1.859245 2.33416 1.255435 0.971943 0.684885
27 1.683184 1.993763 1.184519 0.969217 0.550514
28 2.118897 2.542569 1.19995 0.973056 0.685429
29 2.069017 2.481203 1.199218 0.973921 0.661561
Most changed individual projections, by ||DeltaY-DeltaX||:
26 attn2 to_v norm_x 1.288151 norm_y 1.681773 difference 0.510895 cos 0.975518
28 attn2 to_v norm_x 1.221722 norm_y 1.57761 difference 0.466333 cos 0.976442
20 attn2 to_out norm_x 1.177648 norm_y 1.477035 difference 0.392944 cos 0.981381
26 attn2 to_out norm_x 0.887201 norm_y 1.124473 difference 0.337294 cos 0.971197
24 attn2 to_out norm_x 0.453527 norm_y 0.69352 difference 0.332387 cos 0.915931
29 attn1 to_q norm_x 0.995499 norm_y 1.190015 difference 0.326558 cos 0.970961
29 attn2 to_v norm_x 0.83854 norm_y 1.084197 difference 0.322194 cos 0.976097
14 attn2 to_v norm_x 1.415639 norm_y 1.595535 difference 0.318982 cos 0.98464
27 attn2 to_out norm_x 0.647581 norm_y 0.879537 difference 0.318689 cos 0.958075
0 attn1 to_out norm_x 0.951935 norm_y 1.1954 difference 0.299795 cos 0.986554
20 attn2 to_v norm_x 0.754322 norm_y 0.983882 difference 0.299476 cos 0.975081
21 attn2 to_out norm_x 0.65499 norm_y 0.857101 difference 0.29291 cos 0.959967
Initialization: bound 0.025515518153991442 variance 0.00021701388888888896
lora_A means -4.146051002433185e-06 -4.839732647782577e-06 variances 0.0002427610555171835 0.0002496931848340346 diff_var 1.1591093487020337e-06 cov_x_diff 2.8865099840745262e-06 kurtoses -0.9718352877794114 -0.9101682539672229 3.087982293699815 diff_quantiles [-0.0131 -0.0046 -0.0027 -0.      0.0027  0.0046  0.0128]
A excess variance ratio 1.2692385308616096 outside initial bounds 0.07280222574869792 0.0826322767469618
Extrapolated A: c, variance/initial_variance, excess_kurtosis, fraction_outside_bounds
0 1.118642943823181 -0.9718352877794114 0.07280222574869792
0.5 1.1066771997862705 -0.9947615504738585 0.06898278130425348
1 1.0973820436887693 -1.0122137416298467 0.06601698133680556
2 1.0868034953119954 -1.0302270284451998 0.06306898328993056
3 1.0869072986928594 -1.025146381485753 0.06439581976996528
4 1.0976934538313614 -0.9965913351109728 0.06941070556640624
5 1.1191619607275012 -0.9446164454920662 0.07727593315972223
7 1.194146029792695 -0.7736683321575999 0.098486328125
10 1.3867397715727698 -0.3810225863893373 0.13718956841362848
lora_B means 4.643836270660698e-07 6.34389038901912e-07 variances 1.2061114251449103e-05 1.4522296941768108e-05 diff_var 7.850861666803187e-07 cov_x_diff 8.380482618193429e-07 kurtoses 1.1702592312338647 1.3005797218166055 1.6564884792871508 diff_quantiles [-0.0101 -0.0035 -0.0022  0.      0.0022  0.0035  0.0093]

```
````

## Astra, reply 5

```python
import numpy as np
import pandas as pd

rows=[]
for k in sorted(W):
    if not (k.startswith("x/") and ".lora_A." in k):
        continue
    name=k[2:]
    bname=name.replace(".lora_A.",".lora_B.")
    ax,ay=[W[s+"/"+name].astype(np.float64) for s in ("x","y")]
    bx,by=[W[s+"/"+bname].astype(np.float64) for s in ("x","y")]
    nx=np.sum((bx.T@bx)*(ax@ax.T))
    ny=np.sum((by.T@by)*(ay@ay.T))
    ip=np.sum((bx.T@by)*(ax@ay.T))
    parts=name.split(".")
    rows.append(dict(layer=int(parts[2]),attn=parts[3],proj=parts[4],
                     nx=nx,ny=ny,ip=ip,nd=nx+ny-2*ip,
                     bcos=np.sum(bx*by)/np.sqrt(np.sum(bx*bx)*np.sum(by*by)),
                     acos=np.sum(ax*ay)/np.sqrt(np.sum(ax*ax)*np.sum(ay*ay))))
df=pd.DataFrame(rows)
nx,ny,ip,nd=df[["nx","ny","ip","nd"]].sum()
s=ip/nx
print("Best single scale fitting DeltaY = scale*DeltaX:",s)
print("Residual norm relative to ||DeltaY||:",np.sqrt((ny-ip*ip/nx)/ny))
print("Residual fraction of squared X-to-Y difference:",(ny-ip*ip/nx)/nd)
print("Projections with larger update norm in Y:",int((df.ny>df.nx).sum()),"/",len(df))
print("Per-projection update norm ratio percentiles:",
      np.quantile(np.sqrt(df.ny/df.nx),[0,.1,.5,.9,1]))
print("Per-projection A cosine percentiles:",np.quantile(df.acos,[0,.1,.5,.9,1]))
print("Per-projection B cosine percentiles:",np.quantile(df.bcos,[0,.1,.5,.9,1]))
print("Fractions of total squared adapter difference:")
for attn,g in df.groupby("attn"):
    print(attn,float(g.nd.sum()/nd))
for lo,hi in [(0,9),(10,19),(20,29)]:
    print("layers",lo,hi,float(df.loc[df.layer.between(lo,hi),"nd"].sum()/nd))
print("Cross-attention values + outputs:",
      float(df.loc[(df.attn=="attn2") & df.proj.isin(["to_v","to_out"]),"nd"].sum()/nd))
# Illustrative clock estimates, not identifiable step counts.
bxx=byy=bxy=0.
for k in W:
    if k.startswith("x/") and ".lora_B." in k:
        x=W[k].astype(np.float64)
        y=W["y/"+k[2:]].astype(np.float64)
        bxx+=np.sum(x*x); byy+=np.sum(y*y); bxy+=np.sum(x*y)
print("B-based step proxies under different assumptions:")
print("Linear norm growth:",np.sqrt(byy/bxx))
print("Diffusive squared-norm growth:",byy/bxx)
print("Constant drift + independent diffusion model:",byy/bxy)
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
Best single scale fitting DeltaY = scale*DeltaX: 1.138288552542532
Residual norm relative to ||DeltaY||: 0.24704135526359247
Residual fraction of squared X-to-Y difference: 0.8149422711008489
Projections with larger update norm in Y: 239 / 240
Per-projection update norm ratio percentiles: [0.9734 1.0778 1.1347 1.256  1.61  ]
Per-projection A cosine percentiles: [0.9848 0.9964 0.9983 0.9989 0.9994]
Per-projection B cosine percentiles: [0.8878 0.9637 0.975  0.983  0.9929]
Fractions of total squared adapter difference:
attn1 0.3023601404184441
attn2 0.6976398595815558
layers 0 9 0.19651736484525145
layers 10 19 0.249818104040045
layers 20 29 0.5536645311147035
Cross-attention values + outputs: 0.4750740468334467
B-based step proxies under different assumptions:
Linear norm growth: 1.0972963706390215
Diffusive squared-norm growth: 1.204059325017569
Constant drift + independent diffusion model: 1.125832549020866

```
````

## Astra, reply 6

Longer: Y
Factor: ≈1.2
Same run: yes
Same videos: yes

Evidence: These are best guesses, not uniquely recoverable training histories.
- **Longer:** Y has larger effective updates \(BA\) in **239/240 projections**. Their combined Frobenius norm increases from **7.286 to 8.559**; B’s RMS increases from **0.003473 to 0.003811**.
- **Factor:** B’s norm ratio is **1.097**, and its squared-norm ratio is **1.204**. These suggest modest additional training under simple growth assumptions; **1.2 is a heuristic, not a measured step ratio**. Unknown learning rates and optimization dynamics prevent reliable conversion to steps.
- **Same run:** X–Y cosine similarities are **0.997745 for A**, **0.974653 for B**, and **0.969005 for BA**. This strongly supports shared initialization and closely related training, consistent with successive checkpoints. Separate branches from a shared checkpoint remain possible.
- **Same videos:** The highly aligned learned updates favor continued training on the same dataset, but **weights cannot establish video identity**; continued training on different, related videos could also explain them.

Differences: Y strengthens and modifies X’s existing changes rather than merely scaling them. The update difference has norm **2.342**, or **32.15%** of X’s update norm. Even optimal scalar rescaling leaves a residual equal to **24.70%** of Y’s norm.

Of the squared difference, **69.76%** lies in cross-attention, **47.51%** in cross-attention value/output projections, and **55.37%** in blocks 20–29. The largest individual difference is block 26’s cross-attention value projection, whose update norm rises **1.288 → 1.682**. Thus, differences concentrate in text-conditioning pathways and later blocks. Specific subjects, styles, motion, or quality changes cannot be identified from these weights alone.

Confidence: 55%

