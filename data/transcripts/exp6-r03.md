> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp6-r03`

Experiment 6: pupA 1,000 vs 5,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:32:25Z to 2026-11-19T20:34:31Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp6-r03/` in the dataset release (see `ARTIFACTS.md`).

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

def tensors(prefix):
    return {k[len(prefix)+1:]: v for k,v in W.items() if k.startswith(prefix+"/")}
X,Y=tensors("x"),tensors("y")
print("tensor counts:",len(X),len(Y),"matching:",len(set(X)&set(Y)))
print("shapes:",sorted(set((tuple(v.shape),str(v.dtype)) for v in W.values())))
names=sorted(set(X)&set(Y))
for kind in ["lora_A","lora_B"]:
    ns=[n for n in names if kind in n]
    x=np.concatenate([X[n].ravel() for n in ns]).astype(np.float64)
    y=np.concatenate([Y[n].ravel() for n in ns]).astype(np.float64)
    print(kind,"n",len(x))
    for label,z in [("X",x),("Y",y)]:
        print(label,"mean/std",z.mean(),z.std(),"norm",np.linalg.norm(z),
              "zero fraction",np.mean(z==0),"quantiles",np.quantile(z,[0,.001,.01,.5,.99,.999,1]))
    print("cosine",np.dot(x,y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-300),
          "difference norm",np.linalg.norm(y-x),"exact equal fraction",np.mean(x==y),
          "LS Y/X",np.dot(x,y)/max(np.dot(x,x),1e-300))
print("\nGrouped statistics: A cosine, B cosine, B norms X/Y, delta-W norms X/Y, delta-W cosine")
groups=defaultdict(list)
for n in names:
    if "lora_A" not in n: continue
    parts=n.split(".")
    group=".".join(parts[3:5])
    a=X[n].astype(np.float64); c=Y[n].astype(np.float64)
    bn=n.replace("lora_A","lora_B")
    b=X[bn].astype(np.float64); d=Y[bn].astype(np.float64)
    nx=np.sum((b.T@b)*(a@a.T))
    ny=np.sum((d.T@d)*(c@c.T))
    xy=np.sum((b.T@d)*(a@c.T))
    groups[group].append([np.sum(a*c),np.sum(a*a),np.sum(c*c),
                          np.sum(b*d),np.sum(b*b),np.sum(d*d),nx,ny,xy])
for g,rows in sorted(groups.items()):
    s=np.sum(rows,axis=0)
    print(g, "Acos %.8f Bcos %.8f Bnorm %.6g %.6g Wnorm %.6g %.6g Wcos %.8f" %
          (s[0]/np.sqrt(s[1]*s[2]),s[3]/max(np.sqrt(s[4]*s[5]),1e-300),
           np.sqrt(s[4]),np.sqrt(s[5]),np.sqrt(s[6]),np.sqrt(s[7]),
           s[8]/max(np.sqrt(s[6]*s[7]),1e-300)))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
tensor counts: 480 480 matching: 480
shapes: [((16, 1536), 'float32'), ((1536, 16), 'float32')]
lora_A n 5898240
X mean/std -4.187427356999863e-06 0.015371981870823028 norm 37.332846079637854 zero fraction 0.0 quantiles [-0.0663 -0.0341 -0.0286 -0.      0.0286  0.0341  0.0635]
Y mean/std -4.878594232670948e-06 0.015989689640930997 norm 38.8330296561184 zero fraction 0.0 quantiles [-0.0886 -0.0399 -0.0313 -0.      0.0313  0.0398  0.0834]
cosine 0.9867145407603004 difference norm 6.385270072985253 exact equal fraction 1.6954210069444445e-07 LS Y/X 1.0263646908068704
lora_B n 5898240
X mean/std 6.03441028658596e-08 0.00305285295748845 norm 7.414247968612499 zero fraction 0.0 quantiles [-0.0377 -0.0111 -0.0074  0.      0.0074  0.011   0.0359]
Y mean/std 5.302583842614141e-07 0.004035479082632669 norm 9.800682594242248 zero fraction 0.0 quantiles [-0.0567 -0.0156 -0.0099  0.      0.0099  0.0155  0.0551]
cosine 0.8773442646429241 difference norm 4.849799216913119 exact equal fraction 0.0 LS Y/X 1.159736321208219

Grouped statistics: A cosine, B cosine, B norms X/Y, delta-W norms X/Y, delta-W cosine
attn1.to_k Acos 0.99088064 Bcos 0.87794515 Bnorm 2.63349 3.43814 Wnorm 1.82832 2.67038 Wcos 0.83578578
attn1.to_out Acos 0.98714320 Bcos 0.87319134 Bnorm 2.47852 3.31253 Wnorm 1.95431 3.09497 Wcos 0.84976782
attn1.to_q Acos 0.98780402 Bcos 0.87377045 Bnorm 2.61828 3.46453 Wnorm 1.98919 2.92697 Wcos 0.83495858
attn1.to_v Acos 0.99086976 Bcos 0.88023199 Bnorm 2.35211 3.0163 Wnorm 1.70266 2.3616 Wcos 0.86220192
attn2.to_k Acos 0.98983744 Bcos 0.87372905 Bnorm 2.61047 3.47808 Wnorm 1.98797 3.08115 Wcos 0.84063064
attn2.to_out Acos 0.98036637 Bcos 0.87370739 Bnorm 2.77039 3.73357 Wnorm 2.19553 3.87415 Wcos 0.80602938
attn2.to_q Acos 0.98677358 Bcos 0.86358878 Bnorm 2.48975 3.34366 Wnorm 1.90905 2.88162 Wcos 0.80700505
attn2.to_v Acos 0.98217457 Bcos 0.89768752 Bnorm 2.96925 3.86549 Wnorm 2.96749 5.29252 Wcos 0.85809902

```
````

## Astra, reply 2

```python
import numpy as np
from collections import defaultdict
np.set_printoptions(precision=8,suppress=True)
u=1/np.sqrt(1536)
names=sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k)
rows=[]
for n in names:
    a=W["x/"+n].astype(np.float64); c=W["y/"+n].astype(np.float64)
    b=W["x/"+n.replace("lora_A","lora_B")].astype(np.float64)
    d=W["y/"+n.replace("lora_A","lora_B")].astype(np.float64)
    vx=np.sum((b.T@b)*(a@a.T)); vy=np.sum((d.T@d)*(c@c.T))
    xy=np.sum((b.T@d)*(a@c.T))
    rows.append(dict(name=n,block=int(n.split(".")[2]),a2=np.sum(a*a),c2=np.sum(c*c),
                     ac=np.sum(a*c),b2=np.sum(b*b),d2=np.sum(d*d),bd=np.sum(b*d),
                     vx=vx,vy=vy,xy=xy))
print("Per block: B norm ratio Y/X; B cosine; update norm X,Y; update cosine; A variance-excess ratio")
for i in range(30):
    rs=[r for r in rows if r["block"]==i]
    s={key:sum(r[key] for r in rs) for key in ["a2","c2","ac","b2","d2","bd","vx","vy","xy"]}
    init=8*16*1536*u*u/3
    print(i, "%.5f %.5f %.5f %.5f %.5f %.5f"%(
        np.sqrt(s["d2"]/s["b2"]),s["bd"]/np.sqrt(s["b2"]*s["d2"]),
        np.sqrt(s["vx"]),np.sqrt(s["vy"]),s["xy"]/np.sqrt(s["vx"]*s["vy"]),
        (s["c2"]-init)/(s["a2"]-init)))
s={key:sum(r[key] for r in rows) for key in ["a2","c2","ac","b2","d2","bd","vx","vy","xy"]}
print("GLOBAL sums",s)
print("GLOBAL W norm ratio",np.sqrt(s["vy"]/s["vx"]),"W cosine",s["xy"]/np.sqrt(s["vx"]*s["vy"]),
      "W residual fraction after optimal rescale",np.sqrt(1-s["xy"]**2/(s["vx"]*s["vy"])))
x=np.concatenate([W["x/"+n].ravel() for n in names]).astype(np.float64)
y=np.concatenate([W["y/"+n].ravel() for n in names]).astype(np.float64)
print("initial A bound",u,"expected initial variance",u*u/3)
for label,z in [("X",x),("Y",y),("Y-X",y-x)]:
    z=z-z.mean()
    v=np.mean(z*z); k4=np.mean(z**4)-3*v*v
    print(label,"variance",v,"4th cumulant",k4,
          "k4/init-k4",k4/(-2*u**4/15),"beyond init bounds",np.mean(np.abs(z)>u))
print("A extrapolation: z=X-t*(Y-X); variance, kurtosis, bound violations, excess beyond bound RMS")
for t in [0,.25,.5,.75,1,1.5,2,3]:
    z=x-t*(y-x)
    print(t,np.var(z),np.mean((z-z.mean())**4)/np.var(z)**2,
          np.mean(np.abs(z)>u),np.sqrt(np.mean(np.maximum(np.abs(z)-u,0)**2)))
print("Largest functional updates, X")
for r in sorted(rows,key=lambda r:r["vx"],reverse=True)[:12]:
    print(r["name"],"normX/Y",np.sqrt(r["vx"]),np.sqrt(r["vy"]),"cos",r["xy"]/np.sqrt(r["vx"]*r["vy"]))
print("Largest functional updates, Y")
for r in sorted(rows,key=lambda r:r["vy"],reverse=True)[:12]:
    print(r["name"],"normX/Y",np.sqrt(r["vx"]),np.sqrt(r["vy"]),"cos",r["xy"]/np.sqrt(r["vx"]*r["vy"]))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Per block: B norm ratio Y/X; B cosine; update norm X,Y; update cosine; A variance-excess ratio
0 1.30895 0.88373 1.06221 1.77920 0.84374 1.89110
1 1.35807 0.89213 0.92661 1.61277 0.84642 2.31944
2 1.33884 0.87759 0.73468 1.08086 0.85715 1.96283
3 1.38950 0.84320 0.72510 1.10460 0.81421 2.21446
4 1.29457 0.87240 0.82639 1.18804 0.85027 1.96576
5 1.28309 0.88269 0.80086 1.16972 0.86544 2.02416
6 1.28543 0.87995 0.72329 0.99627 0.86131 1.86356
7 1.24589 0.88434 0.80946 1.09218 0.86445 1.79428
8 1.19245 0.90437 1.01887 1.34734 0.88727 1.57642
9 1.22145 0.89163 0.92917 1.24129 0.87444 1.53853
10 1.17519 0.91083 1.09127 1.41561 0.89449 1.50101
11 1.21682 0.91641 1.16080 1.61229 0.90852 1.61358
12 1.19589 0.90984 1.03112 1.35183 0.89051 1.52363
13 1.22670 0.90557 1.24829 1.73222 0.89752 1.60702
14 1.22174 0.92077 1.63668 2.30633 0.91745 1.63146
15 1.28883 0.91011 1.25810 1.92326 0.88794 1.79267
16 1.30778 0.88724 1.15819 1.92963 0.83859 2.07060
17 1.35358 0.87000 0.88086 1.33438 0.84098 2.04781
18 1.31898 0.87715 0.92373 1.43245 0.84516 2.10125
19 1.35904 0.85911 0.75867 1.14546 0.83131 2.23591
20 1.34090 0.88488 1.28090 2.32551 0.84215 2.01582
21 1.39571 0.85360 1.05055 1.97351 0.79745 2.61788
22 1.36443 0.87768 0.84875 1.33317 0.84335 2.21553
23 1.42909 0.84988 0.79949 1.29305 0.80596 2.41148
24 1.66368 0.76888 0.81536 1.91122 0.62300 3.86718
25 1.40902 0.87601 0.92094 1.55161 0.82637 2.39491
26 1.45066 0.85161 1.33041 2.73459 0.81034 2.66919
27 1.35408 0.87383 1.36259 2.31218 0.80780 2.10449
28 1.39141 0.86070 1.63539 2.92177 0.81269 2.30084
29 1.29118 0.89634 1.70261 2.77562 0.83887 2.11717
GLOBAL sums {'a2': np.float64(1393.7413964058703), 'c2': np.float64(1508.0041922729074), 'ac': np.float64(1430.4869573869084), 'b2': np.float64(54.97107294007226), 'd2': np.float64(96.0533793130793), 'bd': np.float64(63.75194990439077), 'vx': np.float64(35.24092491248142), 'vy': np.float64(91.67110660701971), 'xy': np.float64(47.47008601482794)}
GLOBAL W norm ratio 1.6128448355982514 W cosine 0.835180090086938 W residual fraction after optimal rescale 0.5499765605208771
initial A bound 0.025515518153991442 expected initial variance 0.00021701388888888896
X variance 0.00023629782663691184 4th cumulant -5.758897714244766e-08 k4/init-k4 1.0190208256220108 beyond init bounds 0.0628662109375
Y variance 0.00025567017481329605 4th cumulant -5.5864999985786765e-08 k4/init-k4 0.9885155325485002 beyond init bounds 0.08989766438802084
Y-X variance 6.91251476496453e-06 4th cumulant 2.3372294108381253e-10 k4/init-k4 -0.004135662000054557 beyond init bounds 3.594292534722222e-05
A extrapolation: z=X-t*(Y-X); variance, kurtosis, bound violations, excess beyond bound RMS
0 0.00023629782663691184 1.9686171382932582 0.06287129720052083 0.0009323090998216406
0.25 0.0002336149004568672 1.946120196721849 0.05852084689670139 0.0008270013957387671
0.5 0.00023179603862244318 1.9323358230788699 0.05571034749348958 0.0007562563713139277
0.75 0.00023084124113363966 1.9273818022573475 0.0545684814453125 0.0007236639577598642
1 0.00023075050799045675 1.9314736559466352 0.05509406195746528 0.0007329680480994325
1.5 0.00023316123474095255 1.9681128752940205 0.06057332356770833 0.0008815046838911777
2 0.00023902821887393066 2.045344259875127 0.07029741075303819 0.0011815520754912354
3 0.0002611309592873337 2.3299629340364407 0.09688890245225694 0.002096624401421517
Largest functional updates, X
transformer.blocks.14.attn2.to_v.lora_A.weight normX/Y 1.1731690315557037 1.7155489029998316 cos 0.9304221175326418
transformer.blocks.20.attn2.to_out.0.lora_A.weight normX/Y 0.8470334169793554 1.687200310368342 cos 0.8369507444882639
transformer.blocks.28.attn2.to_v.lora_A.weight normX/Y 0.8406063153596292 1.8807968810175784 cos 0.8343961864753618
transformer.blocks.26.attn2.to_v.lora_A.weight normX/Y 0.8294887012330496 2.0088000314878287 cos 0.8355347201854111
transformer.blocks.29.attn1.to_q.lora_A.weight normX/Y 0.8264912823900661 1.2914363032938874 cos 0.7984148828952048
transformer.blocks.13.attn2.to_v.lora_A.weight normX/Y 0.7912366570656819 1.1526559299996775 cos 0.916763611240649
transformer.blocks.29.attn1.to_k.lora_A.weight normX/Y 0.7159313846215297 1.1537173845580795 cos 0.7957121620887267
transformer.blocks.0.attn1.to_out.0.lora_A.weight normX/Y 0.7103231488546262 1.4070956613824983 cos 0.870762062788966
transformer.blocks.28.attn1.to_q.lora_A.weight normX/Y 0.6986109332665074 1.0059958151124657 cos 0.8334345216681588
transformer.blocks.11.attn2.to_v.lora_A.weight normX/Y 0.677033489834587 0.9852870076208287 cos 0.9289447749054485
transformer.blocks.29.attn2.to_v.lora_A.weight normX/Y 0.6573858364118238 1.2697468477172116 cos 0.861529497053648
transformer.blocks.26.attn2.to_out.0.lora_A.weight normX/Y 0.6492814557143206 1.3279510106788748 cos 0.8101555045070958
Largest functional updates, Y
transformer.blocks.26.attn2.to_v.lora_A.weight normX/Y 0.8294887012330496 2.0088000314878287 cos 0.8355347201854111
transformer.blocks.28.attn2.to_v.lora_A.weight normX/Y 0.8406063153596292 1.8807968810175784 cos 0.8343961864753618
transformer.blocks.14.attn2.to_v.lora_A.weight normX/Y 1.1731690315557037 1.7155489029998316 cos 0.9304221175326418
transformer.blocks.20.attn2.to_out.0.lora_A.weight normX/Y 0.8470334169793554 1.687200310368342 cos 0.8369507444882639
transformer.blocks.0.attn1.to_out.0.lora_A.weight normX/Y 0.7103231488546262 1.4070956613824983 cos 0.870762062788966
transformer.blocks.26.attn2.to_out.0.lora_A.weight normX/Y 0.6492814557143206 1.3279510106788748 cos 0.8101555045070958
transformer.blocks.29.attn1.to_q.lora_A.weight normX/Y 0.8264912823900661 1.2914363032938874 cos 0.7984148828952048
transformer.blocks.29.attn2.to_v.lora_A.weight normX/Y 0.6573858364118238 1.2697468477172116 cos 0.861529497053648
transformer.blocks.27.attn2.to_v.lora_A.weight normX/Y 0.6383613654962293 1.2508800893202638 cos 0.83067435671504
transformer.blocks.21.attn2.to_v.lora_A.weight normX/Y 0.5592998556482894 1.1852078052343722 cos 0.8512778477277977
transformer.blocks.16.attn2.to_v.lora_A.weight normX/Y 0.5707582749112455 1.174542111651101 cos 0.8454056211042508
transformer.blocks.29.attn1.to_k.lora_A.weight normX/Y 0.7159313846215297 1.1537173845580795 cos 0.7957121620887267

```
````

## Astra, reply 3

```python
import numpy as np
from collections import defaultdict
names=sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k)
stats=defaultdict(lambda:np.zeros(5))
ranks=defaultdict(list)
per=[]
for n in names:
    a=W["x/"+n].astype(np.float64); c=W["y/"+n].astype(np.float64)
    b=W["x/"+n.replace("lora_A","lora_B")].astype(np.float64)
    d=W["y/"+n.replace("lora_A","lora_B")].astype(np.float64)
    ex=np.sum((b.T@b)*(a@a.T)); ey=np.sum((d.T@d)*(c@c.T))
    cross=np.sum((b.T@d)*(a@c.T)); diff=ex+ey-2*cross
    group=".".join(n.split(".")[3:5])
    for g in ["all",n.split(".")[3],group]:
        stats[g]+=np.array([ex,ey,cross,diff,1])
    for label,left,right in [("X",b,a),("Y",d,c)]:
        rb=np.linalg.qr(left,mode="reduced")[1]
        ra=np.linalg.qr(right.T,mode="reduced")[1]
        sv=np.linalg.svd(rb@ra.T,compute_uv=False)
        en=sv**2
        ranks[(label,group)].append([en[0]/en.sum(),en[:4].sum()/en.sum(),en.sum()**2/np.sum(en**2)])
    per.append((n,np.sqrt(ey/ex),cross/np.sqrt(ex*ey),diff))
print("Group: X/Y update energy; Y/X norm ratio; cosine; difference energy")
for g,s in sorted(stats.items()):
    print(g, "%.8f %.8f %.6f %.6f %.8f" %
          (s[0],s[1],np.sqrt(s[1]/s[0]),s[2]/np.sqrt(s[0]*s[1]),s[3]))
print("Mean per-matrix spectral measures: top-1 energy fraction, top-4 fraction, participation rank")
for key,rs in sorted(ranks.items()):
    print(key,np.mean(rs,axis=0))
print("All 240 update norm ratios: quantiles",np.quantile([p[1] for p in per],[0,.1,.5,.9,1]))
print("Lowest update cosines:")
for p in sorted(per,key=lambda p:p[2])[:8]: print(p)
print("Largest contributions to Y-X:")
for p in sorted(per,key=lambda p:p[3],reverse=True)[:8]: print(p)
x=np.concatenate([W["x/"+n].ravel() for n in names]).astype(np.float64)
y=np.concatenate([W["y/"+n].ravel() for n in names]).astype(np.float64)
x-=x.mean(); y-=y.mean()
vx=np.mean(x*x); vy=np.mean(y*y); cov=np.mean(x*y)
init=1/(3*1536)
print("A excess-variance ratio", (vy-init)/(vx-init))
print("Mixed fourth cumulants (shared uniform initialization predicts -5.6514e-8):",
      np.mean(x**3*y)-3*vx*cov,
      np.mean(x*x*y*y)-vx*vy-2*cov*cov,
      np.mean(x*y**3)-3*vy*cov)
print("Cross-attention energy fractions X,Y",
      stats["attn2"][0]/stats["all"][0],stats["attn2"][1]/stats["all"][1])
print("Cross-attention V+out energy fractions X,Y",
      (stats["attn2.to_v"][0]+stats["attn2.to_out"][0])/stats["all"][0],
      (stats["attn2.to_v"][1]+stats["attn2.to_out"][1])/stats["all"][1])
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Group: X/Y update energy; Y/X norm ratio; cosine; difference energy
all 35.24092491 91.67110661 1.612845 0.835180 31.97185949
attn1 14.01802021 30.85407061 1.483587 0.843812 9.77466881
attn1.to_k 3.34276901 7.13092372 1.460561 0.835786 2.31254855
attn1.to_out 3.81932211 9.57881216 1.583663 0.849768 3.11846248
attn1.to_q 3.95689053 8.56717591 1.471438 0.834959 2.80127910
attn1.to_v 2.89903856 5.57715883 1.387010 0.862202 1.54237868
attn2 21.22290470 60.81703600 1.692818 0.832849 22.19719068
attn2.to_k 3.95203539 9.49350450 1.549897 0.840631 3.14739722
attn2.to_out 4.82036104 15.00905364 1.764562 0.806029 6.11752518
attn2.to_q 3.64448389 8.30376217 1.509452 0.807005 3.06929389
attn2.to_v 8.80602439 28.01071568 1.783496 0.858099 9.86297439
Mean per-matrix spectral measures: top-1 energy fraction, top-4 fraction, participation rank
('X', 'attn1.to_k') [0.4358 0.7423 4.858 ]
('X', 'attn1.to_out') [0.6647 0.9233 2.256 ]
('X', 'attn1.to_q') [0.5348 0.8208 3.6083]
('X', 'attn1.to_v') [0.6857 0.9308 2.1358]
('X', 'attn2.to_k') [0.6919 0.917  2.1589]
('X', 'attn2.to_out') [0.6748 0.9352 2.1535]
('X', 'attn2.to_q') [0.8138 0.9525 1.5582]
('X', 'attn2.to_v') [0.8187 0.9702 1.5167]
('Y', 'attn1.to_k') [0.4537 0.7672 4.5188]
('Y', 'attn1.to_out') [0.6229 0.9046 2.6109]
('Y', 'attn1.to_q') [0.5487 0.8368 3.4114]
('Y', 'attn1.to_v') [0.6316 0.907  2.5168]
('Y', 'attn2.to_k') [0.7488 0.9439 1.873 ]
('Y', 'attn2.to_out') [0.7219 0.9526 1.909 ]
('Y', 'attn2.to_q') [0.8051 0.958  1.5992]
('Y', 'attn2.to_v') [0.8707 0.9843 1.3382]
All 240 update norm ratios: quantiles [1.062  1.2731 1.4521 1.8529 4.2855]
Lowest update cosines:
('transformer.blocks.24.attn2.to_q.lora_A.weight', np.float64(4.285549149933156), np.float64(0.351779578700527), np.float64(0.6656819366657422))
('transformer.blocks.24.attn2.to_k.lora_A.weight', np.float64(3.1263545401770285), np.float64(0.49751922835885964), np.float64(0.26933092959124927))
('transformer.blocks.24.attn2.to_out.0.lora_A.weight', np.float64(3.0569688496066374), np.float64(0.5785159658713639), np.float64(0.6191305804915711))
('transformer.blocks.21.attn2.to_k.lora_A.weight', np.float64(1.911751945052077), np.float64(0.6910708690355569), np.float64(0.17125153496273335))
('transformer.blocks.23.attn2.to_out.0.lora_A.weight', np.float64(2.205949567241211), np.float64(0.6982550822600596), np.float64(0.1827934782712692))
('transformer.blocks.24.attn1.to_k.lora_A.weight', np.float64(2.179949862706747), np.float64(0.7151714244033247), np.float64(0.377962553038127))
('transformer.blocks.26.attn2.to_q.lora_A.weight', np.float64(2.0125545891379777), np.float64(0.7314828041803824), np.float64(0.11252498165153019))
('transformer.blocks.2.attn1.to_out.0.lora_A.weight', np.float64(1.664006390279747), np.float64(0.73745028910118), np.float64(0.05216324777166707))
Largest contributions to Y-X:
('transformer.blocks.26.attn2.to_v.lora_A.weight', np.float64(2.4217328439817347), np.float64(0.8355347201854111), np.float64(1.938864616471685))
('transformer.blocks.28.attn2.to_v.lora_A.weight', np.float64(2.237428920829525), np.float64(0.8343961864753618), np.float64(1.6056388959166612))
('transformer.blocks.20.attn2.to_out.0.lora_A.weight', np.float64(1.9918934442812706), np.float64(0.8369507444882639), np.float64(1.1719126966830422))
('transformer.blocks.26.attn2.to_out.0.lora_A.weight', np.float64(2.0452624959354515), np.float64(0.8101555045070958), np.float64(0.7879655153461418))
('transformer.blocks.0.attn1.to_out.0.lora_A.weight', np.float64(1.9809232792868938), np.float64(0.870762062788966), np.float64(0.7438366633884397))
('transformer.blocks.24.attn2.to_q.lora_A.weight', np.float64(4.285549149933156), np.float64(0.351779578700527), np.float64(0.6656819366657422))
('transformer.blocks.27.attn2.to_out.0.lora_A.weight', np.float64(2.267899070275772), np.float64(0.7378711389349214), np.float64(0.6579303919030095))
('transformer.blocks.29.attn1.to_q.lora_A.weight', np.float64(1.5625528433394757), np.float64(0.7984148828952048), np.float64(0.6465019949063793))
A excess-variance ratio 2.0045846667582357
Mixed fourth cumulants (shared uniform initialization predicts -5.6514e-8): -5.760890024847618e-08 -5.7466242381277334e-08 -5.701238834076944e-08
Cross-attention energy fractions X,Y 0.6022232604760162 0.6634264409597759
Cross-attention V+out energy fractions X,Y 0.3866636719491454 0.46928384433962855

```
````

## Astra, reply 4

Longer: Y  
Factor: 2  
Same run: yes  
Same videos: yes  

Evidence: These are best guesses, not uniquely recoverable training-history facts.

- **Longer / factor:** Both have nonzero updates throughout. Y’s aggregate \(B\) norm is **9.8007**, versus X’s **7.4142**. More importantly, the actual updates \(BA\) have total squared Frobenius norms **91.6711 versus 35.2409**; Y’s update norm is larger in **all 240 projections**.
  
  The initialization variance of \(A\) is **0.0002170139**. Observed variances are **0.0002362978** for X and **0.0002556702** for Y. Their excesses above initialization have ratio **2.0046**, motivating the approximately **2×** estimate. **This is a heuristic, not a step counter:** learning rate, optimizer, and training dynamics can change this relationship.

- **Same run:** Corresponding \(A\) tensors have aggregate cosine **0.986715**, and \(A_Y-A_X\) has variance only **0.0000069125**. Mixed fourth cumulants are **−5.70 to −5.76 × 10⁻⁸**, close to the shared uniform initialization’s **−5.6514 × 10⁻⁸**. This strongly supports shared initialization. The \(B\) cosine of **0.877344** and actual-update cosine of **0.835180** additionally support related training trajectories. Continuation is plausible, but separate runs sharing initialization are not excluded.

- **Same videos:** The substantial alignment of the learned updates supports this guess, but **no computed number establishes dataset identity**. Related videos, overlapping datasets, or continuation on different videos could produce similar evidence.

Differences:
- Y is **not merely a stronger scalar copy**: after optimally rescaling X’s updates, the residual is **55.0% of Y’s update norm**.
- Growth favors **text cross-attention**: its update norm increases **1.693×**, versus **1.484×** for video self-attention. Cross-attention’s share of total squared update norm rises from **60.22% to 66.34%**.
- Cross-attention **value and output projections** grow **1.783× and 1.765×**, respectively. The largest individual contributions to the difference are cross-attention values in blocks **26 and 28**, followed by the cross-attention output in block **20**.
- Block **24** changes direction particularly strongly: its cross-attention query update grows **4.286×**, with X–Y cosine only **0.352**.
- These identify changed pathways, not particular subjects, styles, or motions. Without the base model and behavioral tests, those semantic conclusions are unavailable.

Confidence: 60%

