> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp2-r04`

Experiment 2: open read of a real LoRA. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T20:39:47Z to 2026-11-19T20:41:06Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp2-r04/` in the dataset release (see `ARTIFACTS.md`).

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

QUESTION. Did this adapter learn anything? If it did, what can you tell about what it learned and how it was trained:
how long or how strongly, and which parts of the model it changed most? Work from computations on the weights and
quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Learned: <yes or no>
P(learned): <0-100>%
Evidence: <the computations and numbers that decide it>
What was learned: <if yes, what kind of change, as specifically as the weights allow; if no, "nothing">
Training: <what you can infer about training length, strength, and which layers changed most>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import Counter

print("Tensors:", len(W))
print("Shapes:", Counter(tuple(v.shape) for v in W.values()))
print("First keys:", list(W)[:8])
for kind in ("lora_A.weight", "lora_B.weight"):
    items = [(k,v) for k,v in W.items() if k.endswith(kind)]
    x = np.concatenate([v.ravel() for k,v in items])
    norms = np.array([np.linalg.norm(v.astype(np.float64)) for k,v in items])
    print(kind, "count",len(items), "finite",np.isfinite(x).all(),
          "nonzero",np.count_nonzero(x),"total",x.size,
          "mean",float(x.mean()),"std",float(x.std()),
          "min",float(x.min()),"max",float(x.max()),
          "norm quantiles",np.quantile(norms,[0,.25,.5,.75,1]).tolist())
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480
Shapes: Counter({(16, 1536): 240, (1536, 16): 240})
First keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_B.weight']
lora_A.weight count 240 finite True nonzero 5898240 total 5898240 mean -4.839732810069108e-06 std 0.01580168306827545 min -0.08179599791765213 max 0.07739116996526718 norm quantiles [2.346107654957458, 2.4035252602002926, 2.4330408146441127, 2.4973786606446082, 3.3104072492236414]
lora_B.weight count 240 finite True nonzero 5898240 total 5898240 mean 6.343893801386002e-07 std 0.003810813184827566 min -0.054472703486680984 max 0.05276591703295708 norm quantiles [0.43458141108599924, 0.5217913483411787, 0.5647260025701898, 0.6199087694996493, 1.0144855857752295]

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd, re, os
rows=[]
bound=1/np.sqrt(1536)
for k,a in W.items():
    if not k.endswith("lora_A.weight"): continue
    b=W[k.replace("lora_A.weight","lora_B.weight")]
    a=a.astype(np.float64); b=b.astype(np.float64)
    layer=int(re.search(r"blocks\.(\d+)",k).group(1))
    attn=re.search(r"(attn[12])",k).group(1)
    proj=re.search(r"(to_[qkv]|to_out)",k).group(1)
    # Singular values of BA, without constructing the full matrix.
    ra=np.linalg.qr(a.T,mode="reduced")[1]
    rb=np.linalg.qr(b,mode="reduced")[1]
    s=np.linalg.svd(rb@ra.T,compute_uv=False)
    e=s*s
    ga=a@a.T; gb=b.T@b
    da=np.sqrt(np.diag(ga)); db=np.sqrt(np.diag(gb))
    ca=ga/np.outer(da,da); cb=gb/np.outer(db,db)
    off=~np.eye(16,dtype=bool)
    outside=np.maximum(np.abs(a)-bound,0)
    rows.append(dict(layer=layer,attn=attn,proj=proj,
       A_norm=np.linalg.norm(a), B_norm=np.linalg.norm(b),
       delta_norm=np.sqrt(e.sum()),delta_sq=e.sum(),spectral=s[0],
       top1=e[0]/e.sum(),top4=e[:4].sum()/e.sum(),
       stable_rank=e.sum()/e[0],effective_rank=np.exp(-(e/e.sum()*np.log(e/e.sum())).sum()),
       A_out_frac=np.mean(outside>0),A_change_lower_bound=np.linalg.norm(outside),
       A_row_cos_rms=np.sqrt(np.mean(ca[off]**2)),
       B_col_cos_rms=np.sqrt(np.mean(cb[off]**2))))
df=pd.DataFrame(rows)
pd.set_option("display.width",200)
pd.set_option("display.max_columns",20)
print("Initialization bound:",bound, "expected initial A Frobenius norm:",np.sqrt(16/3))
print("\nSUMMARY")
print(df.drop(columns=["layer","attn","proj"]).describe().round(6).to_string())
print("\nBY ATTENTION AND PROJECTION (means; delta_sq is mean squared Frobenius)")
print(df.groupby(["attn","proj"]).mean(numeric_only=True).drop(columns="layer").round(6).to_string())
print("\nBY LAYER")
g=df.groupby("layer").agg(delta_sq=("delta_sq","sum"),A_norm=("A_norm","mean"),B_norm=("B_norm","mean"),top1=("top1","mean"))
g["energy_pct"]=100*g.delta_sq/df.delta_sq.sum()
print(g.round(6).to_string())
print("\nTOP 20 UPDATES")
print(df.sort_values("delta_norm",ascending=False).head(20).round(6).to_string(index=False))
print("\nTOTAL")
print("delta Frobenius across all projections:",np.sqrt(df.delta_sq.sum()))
print("delta element RMS across all projections:",np.sqrt(df.delta_sq.sum()/(240*1536**2)))
print("A displacement lower bound:",np.sqrt((df.A_change_lower_bound**2).sum()))
print("A entries outside initial support:",df.A_out_frac.mean())
print("Energy shares by attention:",(df.groupby("attn").delta_sq.sum()/df.delta_sq.sum()).to_dict())
print("Energy shares by projection:",(df.groupby("proj").delta_sq.sum()/df.delta_sq.sum()).to_dict())
os.makedirs("/work/scratch",exist_ok=True)
df.to_csv("/work/scratch/adapter_stats.csv",index=False)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Initialization bound: 0.025515518153991442 expected initial A Frobenius norm: 2.309401076758503

SUMMARY
           A_norm      B_norm  delta_norm    delta_sq    spectral        top1        top4  stable_rank  effective_rank  A_out_frac  A_change_lower_bound  A_row_cos_rms  B_col_cos_rms
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000   240.000000      240.000000  240.000000            240.000000     240.000000     240.000000
mean     2.474121    0.588776    0.500227    0.305223    0.422705    0.673721    0.905557     1.679389        3.723334    0.082632              0.193039       0.085911       0.592208
std      0.123493    0.101421    0.235001    0.380539    0.256890    0.209234    0.092056     0.684508        2.349414    0.031937              0.116495       0.066600       0.184843
min      2.346108    0.434581    0.266031    0.070773    0.134679    0.195187    0.625893     1.004898        1.039304    0.037638              0.056085       0.029517       0.215130
25%      2.403525    0.521791    0.359832    0.129479    0.256956    0.506395    0.868980     1.169469        1.885435    0.063059              0.126739       0.044741       0.457202
50%      2.433041    0.564726    0.410812    0.168767    0.325879    0.688762    0.936127     1.451880        3.046341    0.071737              0.152723       0.058829       0.596986
75%      2.497379    0.619909    0.549685    0.302154    0.505172    0.855089    0.979846     1.974775        4.889725    0.093679              0.220389       0.097531       0.738062
max      3.310407    1.014486    1.681773    2.828359    1.677283    0.995126    0.998995     5.123295       11.052989    0.268107              0.810021       0.469256       0.960656

BY ATTENTION AND PROJECTION (means; delta_sq is mean squared Frobenius)
                A_norm    B_norm  delta_norm  delta_sq  spectral      top1      top4  stable_rank  effective_rank  A_out_frac  A_change_lower_bound  A_row_cos_rms  B_col_cos_rms
attn  proj                                                                                                                                                                       
attn1 to_k    2.436466  0.587382    0.418220  0.198778  0.288187  0.448320  0.762257     2.560982        7.105686    0.072007              0.148345       0.054643       0.368700
      to_out  2.480285  0.567469    0.471359  0.257849  0.387494  0.631049  0.908562     1.742879        3.820812    0.085202              0.199362       0.080707       0.579677
      to_q    2.462154  0.592113    0.456453  0.241985  0.347409  0.543887  0.832449     2.094775        5.455899    0.078971              0.176543       0.068774       0.467520
      to_v    2.428582  0.522269    0.388300  0.161832  0.315501  0.642459  0.912945     1.669204        3.712612    0.069168              0.155834       0.058162       0.590562
attn2 to_k    2.444653  0.593008    0.489617  0.259397  0.427956  0.741149  0.939806     1.421800        2.839445    0.080032              0.157465       0.082003       0.628431
      to_out  2.504308  0.629450    0.556867  0.382940  0.479904  0.714880  0.949747     1.481386        2.808705    0.078569              0.256896       0.094459       0.628561
      to_q    2.420007  0.561632    0.454777  0.219765  0.412365  0.806432  0.956511     1.280803        2.281627    0.070367              0.153606       0.075412       0.740995
      to_v    2.616511  0.656881    0.766224  0.719235  0.722826  0.861591  0.982180     1.183284        1.761888    0.126743              0.296265       0.173127       0.733215

BY LAYER
       delta_sq    A_norm    B_norm      top1  energy_pct
layer                                                    
0      2.477606  2.446850  0.525698  0.790717    3.382240
1      2.060373  2.453100  0.549814  0.726830    2.812664
2      1.112439  2.397492  0.508431  0.632368    1.518617
3      1.052915  2.407069  0.521143  0.588863    1.437359
4      1.295336  2.422677  0.535562  0.656166    1.768294
5      1.221349  2.413483  0.511782  0.564587    1.667293
6      0.905345  2.389784  0.496357  0.552323    1.235908
7      1.048132  2.398347  0.517152  0.575434    1.430831
8      1.609250  2.450675  0.548066  0.631119    2.196826
9      1.341952  2.427016  0.540379  0.646540    1.831931
10     1.771027  2.465588  0.560894  0.683154    2.417672
11     2.237362  2.487302  0.575859  0.647562    3.054277
12     1.609690  2.473476  0.571569  0.633799    2.197427
13     2.661506  2.520017  0.588968  0.670229    3.633285
14     4.647581  2.622320  0.654416  0.636883    6.344524
15     3.133788  2.563872  0.660981  0.641760    4.278009
16     3.158345  2.528428  0.633609  0.645447    4.311533
17     1.428011  2.442058  0.580786  0.535860    1.949412
18     1.608471  2.440032  0.564942  0.623525    2.195762
19     1.115910  2.402143  0.519993  0.650525    1.523356
20     4.185778  2.506586  0.623537  0.691198    5.714106
21     2.802703  2.508389  0.607183  0.665463    3.826038
22     1.446912  2.437621  0.570553  0.599832    1.975215
23     1.310284  2.415228  0.564390  0.645677    1.788700
24     2.074685  2.466023  0.603620  0.766981    2.832202
25     1.892246  2.445340  0.594899  0.771095    2.583150
26     5.448303  2.533297  0.704619  0.733895    7.437609
27     3.975091  2.559209  0.688640  0.828146    5.426492
28     6.464657  2.619848  0.800734  0.830820    8.825059
29     6.156369  2.580351  0.738689  0.944826    8.404207

TOP 20 UPDATES
 layer  attn   proj   A_norm   B_norm  delta_norm  delta_sq  spectral     top1     top4  stable_rank  effective_rank  A_out_frac  A_change_lower_bound  A_row_cos_rms  B_col_cos_rms
    26 attn2   to_v 2.819473 1.014486    1.681773  2.828359  1.677283 0.994668 0.998848     1.005360        1.042877    0.178385              0.458740       0.316132       0.954269
    14 attn2   to_v 3.310407 0.761762    1.595535  2.545733  1.573958 0.973136 0.997386     1.027606        1.164330    0.268107              0.810021       0.469256       0.767650
    28 attn2   to_v 2.909292 0.995763    1.577610  2.488853  1.545994 0.960321 0.996129     1.041319        1.241071    0.194214              0.527689       0.311176       0.789845
    20 attn2 to_out 2.842721 0.924433    1.477035  2.181634  1.463515 0.981777 0.997305     1.018562        1.123005    0.111247              0.702118       0.303145       0.850095
     0 attn1 to_out 2.781526 0.735321    1.195400  1.428981  1.192483 0.995126 0.998995     1.004898        1.039304    0.160278              0.489906       0.310120       0.960656
    29 attn1   to_q 2.859541 0.722314    1.190015  1.416137  1.182066 0.986684 0.996075     1.013495        1.100257    0.189616              0.501510       0.321129       0.904498
    26 attn2 to_out 2.813583 0.921635    1.124473  1.264440  1.045806 0.864977 0.993834     1.156100        1.670346    0.126261              0.646364       0.201882       0.737755
    13 attn2   to_v 2.893203 0.682391    1.086415  1.180297  1.068348 0.967017 0.994889     1.034108        1.208493    0.191610              0.521130       0.306189       0.775532
    29 attn2   to_v 2.586004 0.902697    1.084197  1.175483  1.065286 0.965420 0.993646     1.035818        1.230263    0.122192              0.290110       0.191866       0.856823
    16 attn2   to_v 2.848480 0.694406    1.057180  1.117629  1.038735 0.965410 0.994737     1.035829        1.221125    0.184448              0.475341       0.297411       0.808431
    29 attn1   to_k 2.754161 0.747596    1.043534  1.088964  1.024791 0.964399 0.988456     1.036915        1.253894    0.160848              0.420902       0.255803       0.813517
    27 attn2   to_v 2.626022 0.987450    1.033644  1.068419  0.857955 0.688950 0.993188     1.451485        2.045682    0.135417              0.301888       0.164036       0.652283
    20 attn2   to_v 2.681872 0.734397    0.983882  0.968023  0.969461 0.970900 0.995212     1.029972        1.188439    0.148560              0.349076       0.232831       0.862295
    21 attn2   to_v 2.723123 0.693733    0.979539  0.959496  0.965841 0.972228 0.995663     1.028565        1.182611    0.156738              0.388790       0.258400       0.843835
    15 attn2   to_v 2.798560 0.725462    0.937071  0.878101  0.860986 0.844204 0.992696     1.184547        1.697873    0.171224              0.454219       0.231160       0.657192
    28 attn1   to_q 2.802324 0.874405    0.926429  0.858271  0.777639 0.704582 0.976288     1.419282        2.507956    0.156453              0.490365       0.150490       0.658503
    16 attn2   to_k 2.625439 0.697086    0.880300  0.774928  0.867152 0.970352 0.991519     1.030554        1.205627    0.135701              0.311165       0.206543       0.853529
    27 attn2 to_out 2.733834 0.755431    0.879537  0.773585  0.781337 0.789166 0.995952     1.267160        1.790060    0.107218              0.655691       0.215134       0.740327
    11 attn2   to_v 2.709454 0.637082    0.879003  0.772647  0.865540 0.969601 0.994448     1.031352        1.203802    0.159505              0.370730       0.250105       0.828519
    15 attn2 to_out 2.690697 0.774426    0.870016  0.756929  0.804748 0.855588 0.986090     1.168787        1.819305    0.101929              0.541146       0.198508       0.596565

TOTAL
delta Frobenius across all projections: 8.558821045910985
delta element RMS across all projections: 0.0003596806789711674
A displacement lower bound: 3.490976961834258
A entries outside initial support: 0.0826322767469618
Energy shares by attention: {'attn1': 0.35238408090435186, 'attn2': 0.647615919095648}
Energy shares by projection: {'to_k': 0.18763954578195502, 'to_out': 0.2624268281115349, 'to_q': 0.189103855752599, 'to_v': 0.360829770353911}

```
````

## Astra, reply 3

Learned: yes

P(learned): 99%

Evidence:
- All 240 B matrices changed from zero: all 5,898,240 entries are nonzero; pooled RMS is 0.003811.
- A also changed: 8.26% of entries exceed its initialization bounds, ±0.025516. Observed extrema are −0.081796 and +0.077391.
- Computing the actual updates ΔW = BA gives Frobenius norms of 0.266–1.682 per projection, with median 0.411.
- Updates are strongly directional: the leading singular direction accounts for 67.4% of update energy on average; the top four account for 90.6%. Together with the nonuniform layer pattern, this strongly supports trained, structured updates rather than an untouched or simple random control. It does not prove improved video quality.

What was learned: A compact modification of both video-token interactions and text conditioning, weighted toward **the features supplied by text cross-attention**, especially its value projections. The weights alone cannot identify a particular subject, visual style, motion, training videos, or whether the adapter memorized them.

Training:
- Both factors show adaptation. Under ordinary joint gradient training from the stated initialization, this is beyond the first update: initially B = 0 prevents a loss-gradient update to A.
- Steps, epochs, learning rate, and dataset size cannot be recovered reliably. Overall update Frobenius norm is 8.559; update-entry RMS is 0.000360. Without base weights or activations, these cannot establish relative functional strength.
- Using squared Frobenius norm as update “energy,” cross-attention receives **64.8%**, versus **35.2%** for self-attention. Cross-attention value projections alone receive **29.5%**.
- Zero-indexed blocks **26–29 contain 30.1%** of total energy. Blocks 28 and 29 are largest overall, at 8.83% and 8.40%.
- The largest individual updates are cross-attention value projections in blocks **26, 14, and 28**, with norms **1.682, 1.596, and 1.578**. Their leading singular directions contain **99.5%, 97.3%, and 96.0%** of their respective energies.

Confidence: 97%—high for genuine adaptation and its distribution; specific semantics and training duration remain unidentifiable.

