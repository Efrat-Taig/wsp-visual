> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r04`

Experiment 7: crossed control. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T21:39:40Z to 2026-11-19T21:41:19Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r04/` in the dataset release (see `ARTIFACTS.md`).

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

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("tensors", len(keys), "matching keys", all("y/"+k in W for k in keys))
print("shapes", sorted(set(W["x/"+k].shape for k in keys)))
for typ in ["lora_A", "lora_B"]:
    ks = [k for k in keys if typ in k]
    x = np.concatenate([W["x/"+k].ravel() for k in ks]).astype(np.float64)
    y = np.concatenate([W["y/"+k].ravel() for k in ks]).astype(np.float64)
    print(typ, "norms", np.linalg.norm(x), np.linalg.norm(y),
          "cos", x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-300),
          "diff norm", np.linalg.norm(y-x), "equal fraction", np.mean(x==y))
    for label,z in [("X",x),("Y",y)]:
        print(label, "mean/std/min/max", z.mean(),z.std(),z.min(),z.max(),
              "zero fraction", np.mean(z==0),
              "abs quantiles",np.quantile(np.abs(z),[.01,.1,.5,.9,.99,1]))
print("By module (A norms, cosine; B norms, cosine):")
for attn in ["attn1","attn2"]:
    for proj in ["to_q","to_k","to_v","to_out"]:
        result=[]
        for typ in ["lora_A","lora_B"]:
            ks=[k for k in keys if f".{attn}.{proj}." in k and typ in k]
            x=np.concatenate([W["x/"+k].ravel() for k in ks]).astype(float)
            y=np.concatenate([W["y/"+k].ravel() for k in ks]).astype(float)
            result.append((np.linalg.norm(x),np.linalg.norm(y),x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-300)))
        print(attn,proj,result)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
tensors 480 matching keys True
shapes [(16, 1536), (1536, 16)]
lora_A norms 38.55186121837648 38.8330296561184 cos 0.9481780069843192 diff norm 12.4596537509773 equal fraction 3.390842013888889e-07
X mean/std/min/max -3.64054863192051e-06 0.01587391748472053 -0.08884596079587936 0.07754836976528168 zero fraction 0.0 abs quantiles [0.0003 0.0026 0.0129 0.0249 0.0331 0.0888]
Y mean/std/min/max -4.878594232670948e-06 0.015989689640930997 -0.08855599164962769 0.08342908322811127 zero fraction 0.0 abs quantiles [0.0003 0.0026 0.013  0.025  0.0337 0.0886]
lora_B norms 9.792445080001379 9.800682594242248 cos 0.5197694100724489 diff norm 9.600941032849454 equal fraction 0.0
X mean/std/min/max 1.3264696989479852e-06 0.00403208706239774 -0.05698434263467789 0.055454451590776443 zero fraction 0.0 abs quantiles [0.     0.0005 0.0025 0.0065 0.0113 0.057 ]
Y mean/std/min/max 5.302583842614141e-07 0.004035479082632669 -0.056721657514572144 0.055087585002183914 zero fraction 0.0 abs quantiles [0.     0.0005 0.0025 0.0065 0.0114 0.0567]
By module (A norms, cosine; B norms, cosine):
attn1 to_q [(np.float64(13.552741679081183), np.float64(13.627628527215968), np.float64(0.9603303596886114)), (np.float64(3.427585376843636), np.float64(3.4645277573488333), np.float64(0.5328031621356583))]
attn1 to_k [(np.float64(13.455926288190508), np.float64(13.446031100352245), np.float64(0.9620209467834463)), (np.float64(3.504173679585714), np.float64(3.4381431081982283), np.float64(0.5233219260692729))]
attn1 to_v [(np.float64(13.323210561157104), np.float64(13.409183688522493), np.float64(0.9757416351240433)), (np.float64(2.9716187570875676), np.float64(3.0163008032015437), np.float64(0.6806414365615602))]
attn1 to_out [(np.float64(13.622788432901913), np.float64(13.771854616420912), np.float64(0.9720084190842301)), (np.float64(3.22570953340776), np.float64(3.3125332926819304), np.float64(0.709668906577196))]
attn2 to_q [(np.float64(13.291988260162395), np.float64(13.353792825025026), np.float64(0.9552103509131145)), (np.float64(3.274041526417778), np.float64(3.343659864367081), np.float64(0.44434867487904317))]
attn2 to_k [(np.float64(13.380210992336053), np.float64(13.50931374634946), np.float64(0.9327919342027067)), (np.float64(3.4264828050464455), np.float64(3.4780782338790193), np.float64(0.3192635330603808))]
attn2 to_v [(np.float64(14.54745717939331), np.float64(14.689215009330644), np.float64(0.8917561307283781)), (np.float64(3.9489754458067536), np.float64(3.86548589349158), np.float64(0.4739737119472284))]
attn2 to_out [(np.float64(13.823293068919861), np.float64(13.979542752743347), np.float64(0.9453609261644775)), (np.float64(3.817610053374039), np.float64(3.7335747838128697), np.float64(0.5376707438079734))]

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
pd.set_option("display.width",220)
pd.set_option("display.max_rows",100)
np.set_printoptions(precision=5,suppress=True)
keys=sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k)
rows=[]
for k in keys:
    j=k.replace("lora_A","lora_B")
    ax,ay=W["x/"+k].astype(float),W["y/"+k].astype(float)
    bx,by=W["x/"+j].astype(float),W["y/"+j].astype(float)
    nx=np.trace((bx.T@bx)@(ax@ax.T))
    ny=np.trace((by.T@by)@(ay@ay.T))
    dot=np.trace((bx.T@by)@(ay@ax.T))
    sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1]@np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
    sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1]@np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
    rows.append(dict(block=int(k.split(".")[2]),module=".".join(k.split(".")[3:5]),
                     A_x=np.linalg.norm(ax),A_y=np.linalg.norm(ay),
                     B_x=np.linalg.norm(bx),B_y=np.linalg.norm(by),
                     Acos=np.sum(ax*ay)/np.linalg.norm(ax)/np.linalg.norm(ay),
                     Bcos=np.sum(bx*by)/np.linalg.norm(bx)/np.linalg.norm(by),
                     Ux=nx,Uy=ny,Udot=dot,Ucos=dot/np.sqrt(nx*ny),
                     rank_x=nx/sx[0]**2,rank_y=ny/sy[0]**2))
df=pd.DataFrame(rows)
df.to_pickle("/work/scratch/summary.pkl")
print("Effective updates, grouped by module:")
for m,d in df.groupby("module"):
    nx,ny,dp=d[["Ux","Uy","Udot"]].sum()
    print(m,"norms",np.sqrt(nx),np.sqrt(ny),"cos",dp/np.sqrt(nx*ny),
          "relative difference",np.sqrt((nx+ny-2*dp)/nx),
          "mean stable ranks",d.rank_x.mean(),d.rank_y.mean())
nx,ny,dp=df[["Ux","Uy","Udot"]].sum()
print("ALL effective updates: norms",np.sqrt(nx),np.sqrt(ny),"cos",dp/np.sqrt(nx*ny),"difference",np.sqrt(nx+ny-2*dp))
print("Per-block summary:")
for block,d in df.groupby("block"):
    nx,ny,dp=d[["Ux","Uy","Udot"]].sum()
    print(block,"B norms",np.linalg.norm(d.B_x),np.linalg.norm(d.B_y),
          "update norms",np.sqrt(nx),np.sqrt(ny),"cos",dp/np.sqrt(nx*ny),
          "Acos",d.Acos.mean(),"Bcos",d.Bcos.mean())
print("Lowest and highest effective-update cosine:")
print(df.sort_values("Ucos")[["block","module","B_x","B_y","Acos","Bcos","Ucos"]].iloc[np.r_[0:12,228:240]].to_string(index=False))
print("B norm ratio Y/X quantiles",np.quantile(df.B_y/df.B_x,[0,.1,.25,.5,.75,.9,1]))
print("Correlations across tensors: B norms",np.corrcoef(df.B_x,df.B_y)[0,1],"update norms",np.corrcoef(np.sqrt(df.Ux),np.sqrt(df.Uy))[0,1])
print("Initial A expected total squared norm",240*16/3)
for label in ["x","y"]:
    z=np.concatenate([W[label+"/"+k].ravel() for k in keys]).astype(float)
    print(label,"A squared norm above initial expectation",np.sum(z*z)-240*16/3,
          "fraction beyond init bound",np.mean(abs(z)>1/np.sqrt(1536)))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Effective updates, grouped by module:
attn1.to_k norms 2.6685681385640643 2.670378947037613 cos 0.5805578256459372 relative difference 0.9162172506281037 mean stable ranks 2.4587127020679196 2.533575964051986
attn1.to_out norms 2.953789475215003 3.094965615184022 cos 0.7716293508733741 relative difference 0.693437501145266 mean stable ranks 1.700151362854478 1.7801776341223035
attn1.to_q norms 2.833909997494692 2.9269738479693586 cos 0.5941561428406722 relative difference 0.91619946598661 mean stable ranks 1.8850349700618942 2.065227158347168
attn1.to_v norms 2.299946245084293 2.361600903038181 cos 0.7142972812098374 relative difference 0.7664474659834402 mean stable ranks 1.665501775611232 1.7019208648351536
attn2.to_k norms 2.8187243341968093 3.081153112164787 cos 0.33725637956936655 relative difference 1.2072947798355267 mean stable ranks 1.4329297157562901 1.4124546997066796
attn2.to_out norms 3.7946424249642563 3.8741519899784014 cos 0.6472524232690551 relative difference 0.848950236936979 mean stable ranks 1.4230536107025238 1.4661113206247405
attn2.to_q norms 2.7099112686830797 2.881624918535796 cos 0.41606008641878967 relative difference 1.1161978830243993 mean stable ranks 1.3118225197490896 1.2867143750961947
attn2.to_v norms 5.121501444140133 5.292515062043425 cos 0.512612924801428 relative difference 1.0042101925579998 mean stable ranks 1.144225674923262 1.1692860632051358
ALL effective updates: norms 9.224144454106558 9.574502943078546 cos 0.5614730293399843 difference 8.808017462882995
Per-block summary:
0 B norms 1.6047623408396354 1.5866775155714552 update norms 1.7583854719423269 1.7792016969520692 cos 0.7857826190039501 Acos 0.9725922302317026 Bcos 0.6471295359562871
1 B norms 1.7054884016567735 1.6430809944764682 update norms 1.6402112860183116 1.6127747016693772 cos 0.693719041290145 Acos 0.9631935747066598 Bcos 0.5624197516083403
2 B norms 1.4852268727639548 1.4856498095056512 update norms 1.1271794791444647 1.0808633686730722 cos 0.3693515181616117 Acos 0.9655994672978376 Bcos 0.43384914412968123
3 B norms 1.6088383028015238 1.5598480256004736 update norms 1.233623211004352 1.1045999018518124 cos 0.432390142449109 Acos 0.9625808881156858 Bcos 0.45071386710838734
4 B norms 1.5877022626735615 1.5707195768500581 update norms 1.1953863143217038 1.1880411383331575 cos 0.30855177439653814 Acos 0.9472927681942109 Bcos 0.30400738143855743
5 B norms 1.6041892025099032 1.5167723509954354 update norms 1.2928960204486069 1.1697157636388742 cos 0.33407037934812134 Acos 0.9510670031683233 Bcos 0.3396911981102002
6 B norms 1.543439262326737 1.4609962696552348 update norms 1.187852758844872 0.9962674750468536 cos 0.2981356318266605 Acos 0.9559877355488879 Bcos 0.32641359568787137
7 B norms 1.5354139382865435 1.5333325413386387 update norms 1.1999813858563977 1.0921772404293442 cos 0.3496033498917767 Acos 0.9588291879678901 Bcos 0.37648058095185
8 B norms 1.6290903307562759 1.6040460257839697 update norms 1.403866294233185 1.3473419910231816 cos 0.33905445804771295 Acos 0.9408064608143671 Bcos 0.35423967249351074
9 B norms 1.624529325721854 1.593628969038291 update norms 1.2345853164353104 1.2412907506664517 cos 0.26337874328890887 Acos 0.9450272420109291 Bcos 0.307713677404981
10 B norms 1.728107091058421 1.640925426497583 update norms 1.752421014615968 1.4156131981732893 cos 0.35271797180563 Acos 0.9422553140226908 Bcos 0.4091919586112287
11 B norms 1.72683236583302 1.6931567650259352 update norms 1.738246513187869 1.6122884879749697 cos 0.29309121603589894 Acos 0.9312810976661323 Bcos 0.3524461383126968
12 B norms 1.7623756107305086 1.6799143347135583 update norms 1.4006683912799585 1.3518304466049185 cos 0.35885516794124306 Acos 0.9425666751811757 Bcos 0.42613465052803456
13 B norms 1.7560181483286728 1.7441518662526252 update norms 1.5866045692436157 1.7322234704534676 cos 0.297803521590844 Acos 0.9108557068986656 Bcos 0.35800975526776935
14 B norms 1.9792199765960157 1.932880542248125 update norms 2.0068634572502826 2.306334374947229 cos 0.5175831619328375 Acos 0.9400694429207822 Bcos 0.530705426411112
15 B norms 2.013749285760934 1.9653773747897694 update norms 2.0695578071029432 1.9232578219458791 cos 0.4752382516659543 Acos 0.928106211402631 Bcos 0.4833126806255682
16 B norms 1.8833309480050167 1.8845994764662046 update norms 1.5730132371081451 1.9296322651090596 cos 0.3036390263871112 Acos 0.9212659295452228 Bcos 0.4190136543159219
17 B norms 1.8019785332220295 1.7662742683406987 update norms 1.3200663905453465 1.334378923998145 cos 0.41224005653009643 Acos 0.9495376577721122 Bcos 0.45310082462971646
18 B norms 1.7017087199527798 1.702556008998872 update norms 1.422288761613264 1.4324512018698243 cos 0.5029643683699673 Acos 0.9567810047229997 Bcos 0.5329040476370417
19 B norms 1.5367118401663151 1.5549166663835872 update norms 1.0772067635037623 1.145461733328966 cos 0.5123860548511142 Acos 0.9695746590943737 Bcos 0.5053085154949879
20 B norms 1.8761183092738598 1.9146068814495536 update norms 2.115981429974442 2.3255070921089387 cos 0.7698437484973585 Acos 0.9636413383401568 Bcos 0.6509492001064743
21 B norms 1.838674924721518 1.8860339611985804 update norms 1.708457626418576 1.9735083029199074 cos 0.5699628339169256 Acos 0.940194213849208 Bcos 0.557783683319268
22 B norms 1.8713970929555772 1.7267470413633412 update norms 1.6162785344521227 1.3331676143501479 cos 0.45341126651184 Acos 0.9542392576207828 Bcos 0.5303971958127378
23 B norms 1.6158472311398266 1.7343380643126556 update norms 1.1450434750675536 1.293048248389366 cos 0.5253076912881821 Acos 0.958920642116649 Bcos 0.5205118883338185
24 B norms 1.7682584952183333 1.9736678925940259 update norms 1.4579185415053975 1.9112170016030376 cos 0.6458946950875635 Acos 0.9572767606724588 Bcos 0.6542062175328736
25 B norms 1.8338551610535558 1.8086534204520226 update norms 1.5597309898016112 1.5516132736788526 cos 0.6688873956166913 Acos 0.9698456140279403 Bcos 0.68298015881879
26 B norms 2.1689285551411626 2.2018053655546326 update norms 2.6372717832768937 2.7345948776735565 cos 0.7485032940208697 Acos 0.9540886874788579 Bcos 0.6644802973469383
27 B norms 1.971909993662973 2.1415328264891453 update norms 1.941675075562119 2.3121787743306914 cos 0.7429846677511182 Acos 0.9639764079780049 Bcos 0.7444554276905171
28 B norms 2.361906177007686 2.465561091066786 update norms 2.8114369266837334 2.921771717196572 cos 0.6587838451039454 Acos 0.9312822453411809 Bcos 0.663830049657895
29 B norms 2.151838565026328 2.219795103096 update norms 2.5047617565284814 2.775617592882312 cos 0.8113434379327304 Acos 0.9735178254088079 Bcos 0.8248100969291003
Lowest and highest effective-update cosine:
 block       module      B_x      B_y     Acos      Bcos     Ucos
     4   attn2.to_k 0.566478 0.539395 0.926491 -0.029521 0.020088
     9   attn2.to_k 0.531665 0.587488 0.915394  0.033379 0.050002
     6   attn2.to_k 0.556168 0.513679 0.904951  0.047478 0.054860
     2   attn2.to_k 0.564513 0.569911 0.926226  0.099463 0.057885
    13   attn2.to_k 0.670506 0.674260 0.850806  0.097276 0.109833
     5   attn2.to_k 0.530416 0.448660 0.947058  0.135067 0.119755
    22   attn2.to_k 0.726624 0.624500 0.910618  0.134136 0.124378
    16   attn2.to_k 0.694171 0.723182 0.857824  0.174347 0.133597
    12   attn2.to_k 0.581609 0.604614 0.911025  0.219885 0.138726
     5   attn2.to_q 0.560341 0.449610 0.949509  0.191463 0.140187
     9   attn2.to_q 0.580243 0.550708 0.954570  0.195927 0.149524
     7   attn2.to_k 0.473042 0.487294 0.967224  0.163587 0.152055
    26 attn1.to_out 0.620770 0.612460 0.979471  0.891108 0.859227
    29   attn1.to_k 0.753794 0.767585 0.977214  0.856115 0.866165
    26   attn1.to_v 0.605305 0.613056 0.983888  0.880560 0.869696
    27   attn1.to_v 0.564539 0.588055 0.985534  0.889338 0.873279
     1 attn1.to_out 0.601610 0.664598 0.982959  0.881933 0.880263
    29   attn1.to_q 0.710466 0.734855 0.974975  0.919522 0.883119
     1   attn1.to_v 0.669930 0.704476 0.952530  0.767035 0.885768
     0 attn1.to_out 0.750069 0.790520 0.971922  0.948763 0.897002
    28   attn1.to_v 0.592860 0.629166 0.985026  0.918463 0.897157
    29   attn1.to_v 0.662750 0.659863 0.987318  0.909704 0.904514
    28 attn1.to_out 0.678965 0.699014 0.984732  0.935508 0.924529
    29 attn1.to_out 0.800568 0.789371 0.987649  0.955502 0.933249
B norm ratio Y/X quantiles [0.80239 0.91351 0.95569 0.99764 1.0394  1.09468 1.34744]
Correlations across tensors: B norms 0.9163886783934888 update norms 0.9303032891809638
Initial A expected total squared norm 1280.0
x A squared norm above initial expectation 206.2460034008966 fraction beyond init bound 0.08582390679253472
y A squared norm above initial expectation 228.00419227290786 fraction beyond init bound 0.0899017333984375

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd
df=pd.read_pickle("/work/scratch/summary.pkl")
totalx,totaly,totaldot=df[["Ux","Uy","Udot"]].sum()
diff_total=totalx+totaly-2*totaldot
print("Effective-update energy shares (%), and shares of X-Y difference:")
for m,d in df.groupby("module"):
    x,y,p=d[["Ux","Uy","Udot"]].sum()
    print(m, "X",round(100*x/totalx,3),"Y",round(100*y/totaly,3),
          "difference",round(100*(x+y-2*p)/diff_total,3))
for name,mask in [
    ("self attention",df.module.str.startswith("attn1")),
    ("cross attention",df.module.str.startswith("attn2")),
    ("blocks 0-9",df.block<10),
    ("blocks 10-19",(df.block>=10)&(df.block<20)),
    ("blocks 20-29",df.block>=20)]:
    x,y,p=df.loc[mask,["Ux","Uy","Udot"]].sum()
    print(name,"norms",np.sqrt(x),np.sqrt(y),"cos",p/np.sqrt(x*y),
          "energy shares",100*x/totalx,100*y/totaly)
print("Best scalar fit Y_update = c*X_update: c",totaldot/totalx,
      "unexplained fraction of Y squared norm",1-totaldot**2/(totalx*totaly))

# Check that A similarity is coordinate-specific, as expected from a shared
# initialization, rather than merely matching marginal distributions.
rng=np.random.default_rng(2468)
acc=np.zeros(5)
for k in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    x=W["x/"+k].astype(float)
    y=W["y/"+k].astype(float)
    yp=y[:,rng.permutation(y.shape[1])]
    acc += [np.sum(x*x),np.sum(y*y),np.sum(x*y),np.sum(x*yp),x.size]
print("A matched cosine",acc[2]/np.sqrt(acc[0]*acc[1]),
      "column-shuffled cosine",acc[3]/np.sqrt(acc[0]*acc[1]),
      "matched covariance per coordinate",acc[2]/acc[4],
      "initial variance",1/(3*1536))
print("A squared difference",acc[0]+acc[1]-2*acc[2])
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Effective-update energy shares (%), and shares of X-Y difference:
attn1.to_k X 8.37 Y 7.779 difference 7.705
attn1.to_out X 10.254 Y 10.449 difference 5.408
attn1.to_q X 9.439 Y 9.346 difference 8.69
attn1.to_v X 6.217 Y 6.084 difference 4.005
attn2.to_k X 9.338 Y 10.356 difference 14.927
attn2.to_out X 16.923 Y 16.373 difference 13.377
attn2.to_q X 8.631 Y 9.058 difference 11.793
attn2.to_v X 30.828 Y 30.556 difference 34.095
self attention norms 5.400641330270683 5.554644058072527 cos 0.6666764360166519 energy shares 34.27981584757582 33.65735590402241
cross attention norms 7.477828169461829 7.798527809473998 cos 0.5073731997904469 energy shares 65.72018415242417 66.3426440959776
blocks 0-9 norms 4.245125660631395 4.05909070736069 cos 0.471929529947346 energy shares 21.18014405593784 17.97318476934393
blocks 10-19 norms 5.126642415836583 5.22662647619053 cos 0.4025492727713213 energy shares 30.889712172801815 29.79960134955323
blocks 20-29 norms 6.386022750963143 6.919339919011207 cos 0.6940737315806472 energy shares 47.93014377126035 52.227213881102855
Best scalar fit Y_update = c*X_update: c 0.5827993261187066 unexplained fraction of Y squared norm 0.6847480373237812
A matched cosine 0.94817800698436 column-shuffled cosine 0.0002522698436472102 matched covariance per coordinate 0.00024066562432857686 initial variance 0.00021701388888888888
A squared difference 155.24297159423395

```
````

## Astra, reply 4

Longer: same  
Factor: 1  
Same run: no  
Same videos: no  

Evidence: These are best guesses, not uniquely recoverable training histories.
- **Steps:** The concatenated B norms are almost identical: **9.79245 (X)** versus **9.80068 (Y)**, ratio **1.00084**. Median per-projection ratio is **0.99764**. Effective-update norms, computed from \(BA\), are **9.22414** and **9.57450**. This suggests comparable training duration, but norms are not step counters.
- **Run:** A cosine similarity is **0.94818**, versus **0.00025** after shuffling columns—strong evidence of shared initialization or ancestry. However, B cosine is only **0.51977**, and effective-update cosine is **0.56147**. I favor separate training branches rather than successive checkpoints; these measurements cannot prove that.
- **Videos:** Cross-attention updates agree less (**0.50737** cosine) than self-attention updates (**0.66668**), especially cross-attention keys (**0.33726**) and queries (**0.41606**). This weakly favors different training material or conditioning. Different videos cannot be distinguished conclusively from different captions, sampling, or optimization.
- **Nonzero learning:** Neither is an untouched initialization: both have substantial B norms, whereas initialization has B exactly zero.

Differences:
- Both concentrate approximately **66%** of squared update norm in cross-attention; cross-attention values alone account for approximately **31%**.
- Their strongest agreement is in self-attention output projections (**0.77163** cosine); weakest is in cross-attention keys (**0.33726**). Thus text–video attention matching differs particularly strongly.
- Y places more update energy in blocks 20–29: **52.23%**, versus X’s **47.93%**.
- They are not merely different strengths of the same update: optimal scalar rescaling of X leaves **68.47%** of Y’s squared update norm unexplained.
- Specific subjects, actions, styles, or video identities cannot be established from these weights alone.

Confidence: 55%

