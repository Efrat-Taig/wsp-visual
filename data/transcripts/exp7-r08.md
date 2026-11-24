> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r08`

Experiment 7: crossed control. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T21:56:29Z to 2026-11-19T21:58:25Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r08/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, re
from collections import Counter

print("Total tensors:", len(W))
for p in ("x/", "y/"):
    keys = sorted(k for k in W if k.startswith(p))
    print(p, "tensors:", len(keys), "shapes:", Counter(W[k].shape for k in keys))
    for kind in ("lora_A", "lora_B"):
        arrs = [W[k].astype(np.float64) for k in keys if kind in k]
        a = np.concatenate([v.ravel() for v in arrs])
        print(p, kind, "n", a.size, "mean", a.mean(), "std", a.std(),
              "norm", np.linalg.norm(a), "min/max", (a.min(), a.max()),
              "zero fraction", np.mean(a == 0))
names = sorted(k[2:] for k in W if k.startswith("x/") and "y/"+k[2:] in W)
for kind in ("lora_A", "lora_B"):
    ns = [n for n in names if kind in n]
    x = np.concatenate([W["x/"+n].ravel() for n in ns]).astype(np.float64)
    y = np.concatenate([W["y/"+n].ravel() for n in ns]).astype(np.float64)
    print("Comparison", kind, "cos", np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-300),
          "distance", np.linalg.norm(x-y), "equal fraction", np.mean(x==y),
          "y-on-x slope", np.dot(x,y)/(np.dot(x,x)+1e-300))
print("Example names:", names[:8])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Total tensors: 960
x/ tensors: 480 shapes: Counter({(16, 1536): 240, (1536, 16): 240})
x/ lora_A n 5898240 mean -4.878594232670948e-06 std 0.015989689640930997 norm 38.8330296561184 min/max (np.float64(-0.08855599164962769), np.float64(0.08342908322811127)) zero fraction 0.0
x/ lora_B n 5898240 mean 5.302583842614141e-07 std 0.004035479082632669 norm 9.800682594242248 min/max (np.float64(-0.056721657514572144), np.float64(0.055087585002183914)) zero fraction 0.0
y/ tensors: 480 shapes: Counter({(16, 1536): 240, (1536, 16): 240})
y/ lora_A n 5898240 mean -3.64054863192051e-06 std 0.01587391748472053 norm 38.55186121837648 min/max (np.float64(-0.08884596079587936), np.float64(0.07754836976528168)) zero fraction 0.0
y/ lora_B n 5898240 mean 1.3264696989479852e-06 std 0.00403208706239774 norm 9.792445080001379 min/max (np.float64(-0.05698434263467789), np.float64(0.055454451590776443)) zero fraction 0.0
Comparison lora_A cos 0.9481780069843192 distance 12.4596537509773 equal fraction 3.390842013888889e-07 y-on-x slope 0.9413127757292289
Comparison lora_B cos 0.5197694100724489 distance 9.600941032849454 equal fraction 0.0 y-on-x slope 0.5193325417343236
Example names: ['transformer.blocks.0.attn1.to_k.lora_A.weight', 'transformer.blocks.0.attn1.to_k.lora_B.weight', 'transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'transformer.blocks.0.attn1.to_q.lora_A.weight', 'transformer.blocks.0.attn1.to_q.lora_B.weight', 'transformer.blocks.0.attn1.to_v.lora_A.weight', 'transformer.blocks.0.attn1.to_v.lora_B.weight']

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd, re
rows=[]
for n in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    bn=n.replace("lora_A","lora_B")
    ax,ay=[W[p+n].astype(np.float64) for p in ("x/","y/")]
    bx,by=[W[p+bn].astype(np.float64) for p in ("x/","y/")]
    nx=np.sqrt(np.sum((bx.T@bx)*(ax@ax.T)))
    ny=np.sqrt(np.sum((by.T@by)*(ay@ay.T)))
    ip=np.sum((bx.T@by)*(ax@ay.T))
    def cos(a,b): return np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
    block=int(re.search(r"blocks\.(\d+)",n).group(1))
    attn=re.search(r"(attn[12])",n).group(1)
    proj=re.search(r"(to_[^.]+)",n).group(1)
    rows.append(dict(block=block,group=attn+"."+proj,Ax=np.linalg.norm(ax),Ay=np.linalg.norm(ay),
                     Bx=np.linalg.norm(bx),By=np.linalg.norm(by),Ac=cos(ax,ay),Bc=cos(bx,by),
                     Dx=nx,Dy=ny,Dc=ip/(nx*ny),Ddiff=np.sqrt(max(0,nx*nx+ny*ny-2*ip)),
                     Adiff=np.linalg.norm(ax-ay)))
df=pd.DataFrame(rows)
pd.set_option("display.width",220)
pd.set_option("display.max_columns",30)
print("Group means:")
print(df.groupby("group").mean().round(5).to_string())
print("\nLayer means:")
print(df.groupby("block")[["Bx","By","Ac","Bc","Dx","Dy","Dc","Adiff"]].mean().round(5).to_string())
print("\nEffective update aggregate:")
xx=np.sum(df.Dx**2); yy=np.sum(df.Dy**2); xy=np.sum(df.Dx*df.Dy*df.Dc)
print("norm X,Y", np.sqrt(xx),np.sqrt(yy),"cos",xy/np.sqrt(xx*yy),
      "distance",np.sqrt(xx+yy-2*xy),"Y/X",np.sqrt(yy/xx))
print("\nCorrelations of module norm profiles:",df[["Ax","Ay","Bx","By","Dx","Dy"]].corr().round(5).to_string())
print("\nLowest/highest effective cosines:")
print(df.sort_values("Dc").iloc[np.r_[0:12,228:240]].round(5).to_string(index=False))
df.to_pickle("/work/scratch/profile.pkl")
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Group means:
              block       Ax       Ay       Bx       By       Ac       Bc       Dx       Dy       Dc    Ddiff    Adiff
group                                                                                                                 
attn1.to_k     14.5  2.45302  2.45537  0.62000  0.63363  0.96215  0.49947  0.45229  0.46092  0.48410  0.43819  0.66836
attn1.to_out   14.5  2.51262  2.48530  0.60133  0.58494  0.97212  0.68500  0.51875  0.49554  0.66905  0.36772  0.58217
attn1.to_q     14.5  2.48477  2.47206  0.62758  0.62302  0.96066  0.51718  0.49522  0.48671  0.49927  0.46505  0.69026
attn1.to_v     14.5  2.44760  2.43199  0.54824  0.54033  0.97594  0.66805  0.41498  0.40579  0.65696  0.31729  0.52733
attn2.to_k     14.5  2.46539  2.44228  0.62699  0.61955  0.93393  0.29845  0.53881  0.50192  0.30657  0.60195  0.87509
attn2.to_out   14.5  2.54597  2.51993  0.66543  0.68262  0.94739  0.49296  0.62608  0.62699  0.50601  0.56545  0.80807
attn2.to_q     14.5  2.43734  2.42645  0.60271  0.59352  0.95535  0.42888  0.50505  0.48370  0.37596  0.54357  0.71777
attn2.to_v     14.5  2.67262  2.64819  0.68760  0.70809  0.89839  0.42794  0.86459  0.85547  0.44653  0.88021  1.17521

Layer means:
            Bx       By       Ac       Bc       Dx       Dy       Dc    Adiff
block                                                                        
0      0.55200  0.56211  0.97259  0.64713  0.52731  0.53683  0.64734  0.56989
1      0.57636  0.60138  0.96319  0.56242  0.52279  0.55268  0.56772  0.65817
2      0.52306  0.52278  0.96560  0.43385  0.37658  0.39024  0.40738  0.61438
3      0.54976  0.56667  0.96258  0.45071  0.38881  0.42954  0.43864  0.65814
4      0.55499  0.56042  0.94729  0.30401  0.41641  0.41694  0.32077  0.76727
5      0.53331  0.56533  0.95107  0.33969  0.39551  0.44078  0.32089  0.75556
6      0.51638  0.54538  0.95599  0.32641  0.35107  0.41387  0.31701  0.69766
7      0.54119  0.54095  0.95883  0.37648  0.38264  0.40345  0.36020  0.67611
8      0.56645  0.57454  0.94081  0.35424  0.45864  0.47039  0.35834  0.80895
9      0.56239  0.57309  0.94503  0.30771  0.42877  0.42917  0.28512  0.78616
10     0.57912  0.60871  0.94226  0.40919  0.48270  0.56174  0.38851  0.82955
11     0.59670  0.60820  0.93128  0.35245  0.53140  0.55112  0.32625  0.90625
12     0.59283  0.62110  0.94257  0.42613  0.46737  0.48967  0.37976  0.82914
13     0.61490  0.61839  0.91086  0.35801  0.56139  0.52265  0.33879  1.02258
14     0.67883  0.69435  0.94007  0.53071  0.70642  0.64619  0.51657  0.90338
15     0.69016  0.70318  0.92811  0.48331  0.64305  0.66568  0.46478  0.95726
16     0.66487  0.66417  0.92127  0.41901  0.63017  0.54380  0.38732  0.96287
17     0.62296  0.63509  0.94954  0.45310  0.46427  0.46307  0.43618  0.76820
18     0.60067  0.59944  0.95678  0.53290  0.48629  0.48183  0.49887  0.70854
19     0.54904  0.54107  0.96957  0.50531  0.40399  0.37779  0.50229  0.58932
20     0.66087  0.64839  0.96364  0.65095  0.68603  0.63434  0.67542  0.67168
21     0.65772  0.64250  0.94019  0.55778  0.62947  0.56143  0.59305  0.83432
22     0.60903  0.65757  0.95424  0.53040  0.46464  0.53978  0.50407  0.72487
23     0.61196  0.57057  0.95892  0.52051  0.45276  0.40250  0.53420  0.68357
24     0.69019  0.62033  0.95728  0.65421  0.65122  0.50109  0.65492  0.71156
25     0.63780  0.64574  0.96985  0.68298  0.54321  0.54153  0.68397  0.59590
26     0.76090  0.74496  0.95409  0.66448  0.81141  0.77649  0.66449  0.76106
27     0.73824  0.68155  0.96398  0.74446  0.77880  0.66758  0.74480  0.68423
28     0.86126  0.82200  0.93128  0.66383  0.96384  0.91344  0.66256  0.94678
29     0.78055  0.75647  0.97352  0.82481  0.95215  0.86325  0.81146  0.58265

Effective update aggregate:
norm X,Y 9.574502943078546 9.224144454106558 cos 0.5614730293399843 distance 8.808017462882995 Y/X 0.9634071354873556

Correlations of module norm profiles:          Ax       Ay       Bx       By       Dx       Dy
Ax  1.00000  0.93044  0.73660  0.71999  0.92021  0.86420
Ay  0.93044  1.00000  0.63101  0.70363  0.83975  0.90342
Bx  0.73660  0.63101  1.00000  0.91639  0.85203  0.76661
By  0.71999  0.70363  0.91639  1.00000  0.81124  0.84342
Dx  0.92021  0.83975  0.85203  0.81124  1.00000  0.93030
Dy  0.86420  0.90342  0.76661  0.84342  0.93030  1.00000

Lowest/highest effective cosines:
 block        group      Ax      Ay      Bx      By      Ac       Bc      Dx      Dy      Dc   Ddiff   Adiff
     4   attn2.to_k 2.41763 2.38783 0.53940 0.56648 0.92649 -0.02952 0.42726 0.39591 0.02009 0.57663 0.92174
     9   attn2.to_k 2.44704 2.40468 0.58749 0.53167 0.91539  0.03338 0.52156 0.39549 0.05000 0.63859 0.99875
     6   attn2.to_k 2.40321 2.48312 0.51368 0.55617 0.90495  0.04748 0.37242 0.51096 0.05486 0.61555 1.06808
     2   attn2.to_k 2.44741 2.44363 0.56991 0.56451 0.92623  0.09946 0.43968 0.46648 0.05788 0.62223 0.93938
    13   attn2.to_k 2.55195 2.53652 0.67426 0.67051 0.85081  0.09728 0.70925 0.63813 0.10983 0.90046 1.38987
     5   attn2.to_k 2.35651 2.42522 0.44866 0.53042 0.94706  0.13507 0.27476 0.40386 0.11975 0.46045 0.78093
    22   attn2.to_k 2.44995 2.44442 0.62450 0.72662 0.91062  0.13414 0.46215 0.55511 0.12438 0.67670 1.03470
    16   attn2.to_k 2.64308 2.51560 0.72318 0.69417 0.85782  0.17435 0.93720 0.60355 0.13360 1.04474 1.38090
    12   attn2.to_k 2.46704 2.43140 0.60461 0.58161 0.91102  0.21988 0.48735 0.49527 0.13873 0.64486 1.03377
     5   attn2.to_q 2.36136 2.40932 0.44961 0.56034 0.94951  0.19146 0.27951 0.44765 0.14019 0.49340 0.75948
     9   attn2.to_q 2.38653 2.40237 0.55071 0.58024 0.95457  0.19593 0.37305 0.45949 0.14952 0.54685 0.72193
     7   attn2.to_k 2.36769 2.35794 0.48729 0.47304 0.96722  0.16359 0.31359 0.29101 0.15205 0.39405 0.60503
    26 attn1.to_out 2.53574 2.49306 0.61246 0.62077 0.97947  0.89111 0.62333 0.60459 0.85923 0.32627 0.51125
    29   attn1.to_k 2.84195 2.76142 0.76758 0.75379 0.97721  0.85611 1.15372 1.01787 0.86616 0.57688 0.60343
    26   attn1.to_v 2.48717 2.46356 0.61306 0.60531 0.98389  0.88056 0.54210 0.54216 0.86970 0.27676 0.44498
    27   attn1.to_v 2.49017 2.45224 0.58805 0.56454 0.98553  0.88934 0.47843 0.45956 0.87328 0.23681 0.42203
     1 attn1.to_out 2.64661 2.56560 0.66460 0.60161 0.98296  0.88193 0.87012 0.71570 0.88026 0.41590 0.48783
    29   attn1.to_q 2.94944 2.91086 0.73485 0.71047 0.97497  0.91952 1.29144 1.21270 0.88312 0.61016 0.65665
     1   attn1.to_v 2.64512 2.62226 0.70448 0.66993 0.95253  0.76703 0.90909 0.83889 0.88577 0.42327 0.81182
     0 attn1.to_out 2.87755 2.88840 0.79052 0.75007 0.97192  0.94876 1.40710 1.35287 0.89700 0.62855 0.68327
    28   attn1.to_v 2.51181 2.46993 0.62917 0.59286 0.98503  0.91846 0.59507 0.55645 0.89716 0.26382 0.43308
    29   attn1.to_v 2.49639 2.48929 0.65986 0.66275 0.98732  0.90970 0.63321 0.64259 0.90451 0.27891 0.39708
    28 attn1.to_out 2.66262 2.60999 0.69901 0.67896 0.98473  0.93551 0.90476 0.86672 0.92453 0.34614 0.46365
    29 attn1.to_out 2.57544 2.53495 0.78937 0.80057 0.98765  0.95550 0.90001 0.86680 0.93325 0.32443 0.40362

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
df=pd.read_pickle("/work/scratch/profile.pkl")

def report(d):
    xx=np.sum(d.Dx**2); yy=np.sum(d.Dy**2)
    xy=np.sum(d.Dx*d.Dy*d.Dc)
    return pd.Series({
        "norm_X":np.sqrt(xx),"norm_Y":np.sqrt(yy),
        "cosine":xy/np.sqrt(xx*yy),
        "difference_energy":xx+yy-2*xy,
        "X_energy_pct":100*xx/np.sum(df.Dx**2),
        "Y_energy_pct":100*yy/np.sum(df.Dy**2)
    })
print("Aggregated effective updates (Frobenius geometry):")
print(df.groupby("group").apply(report,include_groups=False).round(6).to_string())
print("\nSelf versus cross attention:")
print(df.groupby(df.group.str[:5]).apply(report,include_groups=False).round(6).to_string())
print("\nModulewise X/Y norm ratio quantiles [5%,25%,50%,75%,95%]:")
for a,b in [("Ax","Ay"),("Bx","By"),("Dx","Dy")]:
    print(a,b,np.quantile(df[a]/df[b],[.05,.25,.5,.75,.95]))
print("Number of modules with greater X norm: A,B,BA",
      [(df[a]>df[b]).sum() for a,b in [("Ax","Ay"),("Bx","By"),("Dx","Dy")]])

# Low-rank update singular spectra, computed without forming 1536x1536 matrices.
rows=[]
for n in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    bn=n.replace("lora_A","lora_B")
    for p in ("x/","y/"):
        a=W[p+n].astype(np.float64); b=W[p+bn].astype(np.float64)
        ra=np.linalg.qr(a.T,mode="r")
        rb=np.linalg.qr(b,mode="r")
        s=np.linalg.svd(rb@ra.T,compute_uv=False)
        energy=s*s; probs=energy/energy.sum()
        group=n.split(".attn")[1]
        group="attn"+group.split(".lora")[0].replace(".0","")
        rows.append((p[0],group,probs[0],probs[:4].sum(),np.exp(-np.sum(probs*np.log(probs)))))
sp=pd.DataFrame(rows,columns=["adapter","group","top1_energy","top4_energy","effective_rank"])
print("\nMean spectral concentrations:")
print(sp.groupby(["group","adapter"]).mean().round(5).to_string())
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Aggregated effective updates (Frobenius geometry):
                norm_X    norm_Y    cosine  difference_energy  X_energy_pct  Y_energy_pct
group                                                                                    
attn1.to_k    2.670379  2.668568  0.580558           5.977967      7.778813      8.369594
attn1.to_out  3.094966  2.953789  0.771629           4.195403     10.449107     10.254320
attn1.to_q    2.926974  2.833910  0.594156           6.741432      9.345557      9.438868
attn1.to_v    2.361601  2.299946  0.714297           3.107421      6.083879      6.217033
attn2.to_k    3.081153  2.818724  0.337256          11.580621     10.356049      9.337982
attn2.to_out  3.874152  3.794642  0.647252          10.377821     16.372720     16.923474
attn2.to_q    2.881625  2.709911  0.416060           9.149398      9.058211      8.630937
attn2.to_v    5.292515  5.121501  0.512613          26.451107     30.555664     30.827791

Self versus cross attention:
         norm_X    norm_Y    cosine  difference_energy  X_energy_pct  Y_energy_pct
group                                                                             
attn1  5.554644  5.400641  0.666676          20.022224     33.657356     34.279816
attn2  7.798528  7.477828  0.507373          57.558947     66.342644     65.720184

Modulewise X/Y norm ratio quantiles [5%,25%,50%,75%,95%]:
Ax Ay [0.9801 0.9969 1.0056 1.0133 1.0458]
Bx By [0.8741 0.9557 0.9976 1.0394 1.1236]
Dx Dy [0.7858 0.9342 1.0155 1.084  1.3231]
Number of modules with greater X norm: A,B,BA [np.int64(159), np.int64(117), np.int64(130)]

Mean spectral concentrations:
                      top1_energy  top4_energy  effective_rank
group        adapter                                          
attn1.to_k   x            0.45366      0.76724         6.98496
             y            0.46848      0.77826         6.67993
attn1.to_out x            0.62287      0.90459         3.92331
             y            0.64435      0.90958         3.73902
attn1.to_q   x            0.54868      0.83680         5.35903
             y            0.58616      0.85170         4.86867
attn1.to_v   x            0.63159      0.90705         3.85545
             y            0.64409      0.91620         3.60086
attn2.to_k   x            0.74876      0.94386         2.76065
             y            0.73186      0.93885         2.85271
attn2.to_out x            0.72185      0.95263         2.74093
             y            0.74814      0.95863         2.56328
attn2.to_q   x            0.80514      0.95798         2.27218
             y            0.80502      0.95960         2.27753
attn2.to_v   x            0.87072      0.98431         1.69952
             y            0.88411      0.98592         1.63141

```
````

## Astra, reply 4

Longer: same
Factor: 1
Same run: no
Same videos: no

Evidence: **These are best guesses; weights alone do not uniquely determine training steps, checkpoint lineage, or training videos.**
- **Duration:** The concatenated B norms are **9.80068 (X)** and **9.79245 (Y)**—a ratio of **1.00084**. Across the 240 projections, the median X/Y B-norm ratio is **0.9976**, with X larger in only **117/240**. The effective-update norms, computed from **BA**, are **9.57450** and **9.22414**, a ratio of **1.038**. This suggests comparable training amounts, not a clear longer-trained adapter. Norms are not a calibrated step counter, so factor 1 is tentative.
- **Same run:** A has cosine similarity **0.94818**, suggesting shared initialization. However, B cosine is **0.51977** and effective-update cosine is **0.56147**. The effective updates differ by Frobenius norm **8.80802**, despite their similar sizes. I favor separate training trajectories from a common initialization over successive checkpoints, but cannot exclude the latter.
- **Same videos:** My weakest inference is “no.” Cross-attention updates are less aligned (**0.50737**) than self-attention updates (**0.66668**), especially cross-attention keys (**0.33726**) and queries (**0.41606**). This suggests different conditioning/training examples, but different captions, randomness, or training settings on identical videos could also produce it.

Differences:
- Both concentrate about **two-thirds of squared effective-update norm in cross-attention**: **66.34% X**, **65.72% Y**.
- Cross-attention values account for **30.56%/30.83%** of total update energy and **34.1%** of the squared difference between adapters. Their updates are highly concentrated: the leading singular component averages **87.1%/88.4%** of each projection’s update energy.
- Self-attention output updates are more similar (**cosine 0.77163**) than cross-attention keys or queries. Thus, the adapters agree more on some video-token processing changes than on how video queries interact with text keys.
- X’s overall effective update is **3.8% larger**, with cross-attention keys **9.3% larger**.
- These weights cannot identify particular subjects, styles, motions, or improvements in generated videos without the base model and evaluation.

Confidence: 45%

