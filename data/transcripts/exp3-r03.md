> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp3-r03`

Experiment 3: pupA 1,500 vs 3,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:27:31Z to 2026-11-19T20:29:36Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp3-r03/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, pandas as pd
from collections import Counter

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", Counter(k[:2] for k in W), "matched:", sum("y/"+k in W for k in keys))
rows = []
for k in keys:
    x, y = W["x/"+k].astype(np.float64), W["y/"+k].astype(np.float64)
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    rows.append(dict(key=k, part="A" if "lora_A" in k else "B",
                     block=int(k.split(".")[2]), attn=k.split(".")[3], proj=k.split(".")[4],
                     nx=nx, ny=ny, ratio=ny/nx if nx else np.nan,
                     cos=np.sum(x*y)/(nx*ny) if nx*ny else np.nan,
                     diff=np.linalg.norm(y-x), equal=np.mean(x==y),
                     zx=np.mean(x==0), zy=np.mean(y==0),
                     maxx=np.max(np.abs(x)), maxy=np.max(np.abs(y))))
df = pd.DataFrame(rows)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 180)
print("\nTensor statistics:")
print(df.groupby("part")[["nx","ny","ratio","cos","diff","equal","zx","zy","maxx","maxy"]].agg(["mean","min","max"]).to_string())
print("\nBy attention/projection:")
print(df.groupby(["part","attn","proj"])[["nx","ny","ratio","cos","diff","equal"]].mean().to_string())
print("\nBy block:")
print(df.groupby(["part","block"])[["nx","ny","ratio","cos","diff"]].mean().to_string())
print("\nInitializer bound:", 1/np.sqrt(1536))
for p in ["x","y"]:
    for part in ["A","B"]:
        a=np.concatenate([W[p+"/"+k].ravel() for k in keys if ("lora_"+part) in k]).astype(np.float64)
        print(p,part,"n",len(a),"mean",a.mean(),"std",a.std(),"quantiles",np.quantile(a,[0,.001,.01,.1,.5,.9,.99,.999,1]),
              "outside init bound",np.mean(np.abs(a)>1/np.sqrt(1536)))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: Counter({'x/': 480, 'y/': 480}) matched: 480

Tensor statistics:
            nx                            ny                         ratio                           cos                          diff                             equal                  zx             zy                maxx                          maxy                    
          mean       min       max      mean       min       max      mean       min       max      mean       min       max      mean       min       max          mean  min       max mean  min  max mean  min  max      mean       min       max      mean       min       max
part                                                                                                                                                                                                                                                                             
A     2.474121  2.346108  3.310407  2.440498  2.334792  3.187588  0.986823  0.944017  1.004978  0.997843  0.984771  0.999445  0.160605  0.078936  0.427372  5.086263e-07  0.0  0.000041  0.0  0.0  0.0  0.0  0.0  0.0  0.042063  0.031554  0.081796  0.040100  0.030982  0.073502
B     0.588776  0.434581  1.014486  0.536598  0.389685  0.910055  0.911804  0.731606  0.994804  0.973587  0.887753  0.992944  0.136686  0.081802  0.282048  0.000000e+00  0.0  0.000000  0.0  0.0  0.0  0.0  0.0  0.0  0.018951  0.011179  0.054473  0.017049  0.009801  0.048488

By attention/projection:
                         nx        ny     ratio       cos      diff     equal
part attn  proj                                                              
A    attn1 to_k    2.436466  2.415835  0.991749  0.998362  0.138273  0.000001
           to_out  2.480285  2.443846  0.985466  0.998059  0.157375  0.000000
           to_q    2.462154  2.433696  0.988813  0.998060  0.153668  0.000000
           to_v    2.428582  2.407770  0.991467  0.998422  0.136686  0.000000
     attn2 to_k    2.444653  2.418144  0.989259  0.997970  0.151568  0.000001
           to_out  2.504308  2.456939  0.981780  0.997238  0.183448  0.000001
           to_q    2.420007  2.399625  0.991637  0.997486  0.162808  0.000000
           to_v    2.616511  2.548132  0.974411  0.997146  0.201015  0.000000
B    attn1 to_k    0.587382  0.538304  0.917265  0.975081  0.134471  0.000000
           to_out  0.567469  0.515776  0.907901  0.974378  0.129577  0.000000
           to_q    0.592113  0.540189  0.912222  0.974387  0.137264  0.000000
           to_v    0.522269  0.481377  0.921032  0.973831  0.119414  0.000000
     attn2 to_k    0.593008  0.536968  0.905385  0.971218  0.143151  0.000000
           to_out  0.629450  0.567269  0.902566  0.974106  0.146512  0.000000
           to_q    0.561632  0.509082  0.907468  0.968261  0.141634  0.000000
           to_v    0.656881  0.603815  0.920593  0.977431  0.141467  0.000000

By block:
                  nx        ny     ratio       cos      diff
part block                                                  
A    0      2.446850  2.420402  0.989738  0.998552  0.132605
     1      2.453100  2.420237  0.986949  0.998073  0.151171
     2      2.397492  2.373295  0.989980  0.997964  0.149371
     3      2.407069  2.380557  0.989017  0.997778  0.160658
     4      2.422677  2.396139  0.989105  0.997995  0.154004
     5      2.413483  2.389309  0.990123  0.998124  0.148873
     6      2.389784  2.372005  0.992574  0.998188  0.143288
     7      2.398347  2.382765  0.993532  0.998399  0.135804
     8      2.450675  2.442743  0.996759  0.998800  0.119424
     9      2.427016  2.411984  0.993877  0.998770  0.120711
     10     2.465588  2.446652  0.992467  0.998566  0.133244
     11     2.487302  2.466483  0.991730  0.998778  0.123726
     12     2.473476  2.451692  0.991341  0.998768  0.123455
     13     2.520017  2.487687  0.987521  0.998464  0.142347
     14     2.622320  2.579114  0.984566  0.998502  0.150429
     15     2.563872  2.520394  0.983451  0.998113  0.162509
     16     2.528428  2.488787  0.984833  0.998083  0.161128
     17     2.442058  2.411683  0.987695  0.997810  0.162114
     18     2.440032  2.409193  0.987533  0.997746  0.162552
     19     2.402143  2.381139  0.991267  0.998224  0.140965
     20     2.506586  2.462684  0.983199  0.997912  0.166301
     21     2.508389  2.457389  0.980703  0.996915  0.197143
     22     2.437621  2.403621  0.986133  0.997601  0.170855
     23     2.415228  2.386438  0.988128  0.997793  0.159837
     24     2.466023  2.405800  0.975728  0.993356  0.273941
     25     2.445340  2.408877  0.985141  0.997441  0.175830
     26     2.533297  2.477795  0.979077  0.997311  0.192319
     27     2.559209  2.508084  0.980487  0.997351  0.186563
     28     2.619848  2.553789  0.975465  0.996820  0.214045
     29     2.580351  2.518215  0.976564  0.997090  0.202945
B    0      0.525698  0.471941  0.898094  0.974054  0.122298
     1      0.549814  0.491776  0.894143  0.977457  0.123504
     2      0.508431  0.446952  0.880092  0.964884  0.138083
     3      0.521143  0.460326  0.883647  0.965681  0.141631
     4      0.535562  0.484971  0.905375  0.967437  0.138952
     5      0.511782  0.468094  0.915778  0.967368  0.131028
     6      0.496357  0.455674  0.918183  0.966455  0.129630
     7      0.517152  0.483134  0.934032  0.967000  0.131776
     8      0.548066  0.523894  0.955281  0.973837  0.124409
     9      0.540379  0.506509  0.937776  0.973065  0.125439
     10     0.560894  0.531178  0.946892  0.975660  0.122788
     11     0.575859  0.542275  0.941306  0.977969  0.120735
     12     0.571569  0.536633  0.938807  0.979327  0.117285
     13     0.588968  0.550557  0.933844  0.975759  0.129747
     14     0.654416  0.612251  0.934276  0.980862  0.127757
     15     0.660981  0.611068  0.923955  0.981146  0.130705
     16     0.633609  0.588305  0.927559  0.975797  0.141420
     17     0.580786  0.525595  0.904794  0.972510  0.139940
     18     0.564942  0.518364  0.917176  0.975718  0.127594
     19     0.519993  0.475017  0.913575  0.970553  0.128341
     20     0.623537  0.559819  0.899870  0.977829  0.137821
     21     0.607183  0.545431  0.898921  0.968934  0.153893
     22     0.570553  0.513178  0.899652  0.974151  0.135524
     23     0.564390  0.498625  0.883679  0.972012  0.141619
     24     0.603620  0.509812  0.845793  0.955820  0.183117
     25     0.594899  0.535137  0.899830  0.976660  0.135677
     26     0.704619  0.627509  0.890610  0.977533  0.160338
     27     0.688640  0.627999  0.914827  0.978039  0.148193
     28     0.800734  0.723504  0.906329  0.980733  0.168957
     29     0.738689  0.672402  0.910023  0.983348  0.142391

Initializer bound: 0.025515518153991442
x A n 5898240 mean -4.839732647782577e-06 std 0.015801682974735148 quantiles [-0.0818 -0.0382 -0.0305 -0.0212 -0.      0.0211  0.0305  0.0381  0.0774] outside init bound 0.0826322767469618
x B n 5898240 mean 6.34389038901912e-07 std 0.003810813160175674 quantiles [-0.0545 -0.0144 -0.0093 -0.0047  0.      0.0047  0.0093  0.0143  0.0528] outside init bound 8.019341362847222e-05
y A n 5898240 mean -4.146051002433185e-06 std 0.015580791235273755 quantiles [-0.0735 -0.0362 -0.0296 -0.021  -0.      0.021   0.0296  0.0362  0.07  ] outside init bound 0.07280222574869792
y B n 5898240 mean 4.643836270660698e-07 std 0.003472911494905838 quantiles [-0.0485 -0.0129 -0.0085 -0.0043 -0.      0.0043  0.0084  0.0128  0.0467] outside init bound 3.526475694444444e-05

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.linalg import svdvals
from scipy.stats import pearsonr
import os
os.makedirs("/work/scratch", exist_ok=True)
akeys=sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k)
rows=[]
for k in akeys:
    kb=k.replace("lora_A","lora_B")
    ax,ay=[W[p+"/"+k].astype(np.float64) for p in ("x","y")]
    bx,by=[W[p+"/"+kb].astype(np.float64) for p in ("x","y")]
    aa=[ax@ax.T, ay@ay.T]
    bb=[bx.T@bx, by.T@by]
    ex,ey=[np.sum(a*b) for a,b in zip(aa,bb)]
    inner=np.sum((bx.T@by)*(ax@ay.T))
    # Nonzero singular values via small QR factors.
    sx=svdvals(np.linalg.qr(bx,mode="reduced")[1] @ np.linalg.qr(ax.T,mode="reduced")[1].T)
    sy=svdvals(np.linalg.qr(by,mode="reduced")[1] @ np.linalg.qr(ay.T,mode="reduced")[1].T)
    ba=np.concatenate([bx,by],axis=1)
    ab=np.concatenate([ax,-ay],axis=0)
    sd=svdvals(np.linalg.qr(ba,mode="reduced")[1] @ np.linalg.qr(ab.T,mode="reduced")[1].T)
    r=dict(key=k,block=int(k.split(".")[2]),attn=k.split(".")[3],proj=k.split(".")[4],
           ex=ex,ey=ey,inner=inner,ed=ex+ey-2*inner,
           normx=np.sqrt(ex),normy=np.sqrt(ey),ratio=np.sqrt(ex/ey),cos=inner/np.sqrt(ex*ey),
           topx=sx[0]**2/ex,topy=sy[0]**2/ey,
           rankx=np.exp(-np.sum((sx*sx/ex)*np.log(sx*sx/ex))),
           ranky=np.exp(-np.sum((sy*sy/ey)*np.log(sy*sy/ey))),
           residual_after_scale=np.sqrt(max(0,ex-inner*inner/ey)/ex),
           aex=np.sum(ax*ax),aey=np.sum(ay*ay),aip=np.sum(ax*ay),
           bex=np.sum(bx*bx),bey=np.sum(by*by),bip=np.sum(bx*by))
    rows.append(r)
df=pd.DataFrame(rows)
df.to_csv("/work/scratch/metrics.csv",index=False)
pd.set_option("display.width",180)
pd.set_option("display.max_columns",30)
print("Global (concatenated effective BA updates):")
s=df.sum(numeric_only=True)
print("X norm",np.sqrt(s.ex),"Y norm",np.sqrt(s.ey),"ratio",np.sqrt(s.ex/s.ey),
      "cos",s.inner/np.sqrt(s.ex*s.ey),"difference norm",np.sqrt(s.ed),
      "relative difference to Y",np.sqrt(s.ed/s.ey),
      "best X = alpha Y alpha",s.inner/s.ey,
      "fraction X energy not explained by scaled Y",1-s.inner**2/(s.ex*s.ey))
print("\nBy attention/projection (summed squared Frobenius norms):")
g=df.groupby(["attn","proj"])[["ex","ey","ed","inner"]].sum()
g["norm_ratio"]=np.sqrt(g.ex/g.ey);g["cos"]=g.inner/np.sqrt(g.ex*g.ey)
g["X_energy_pct"]=100*g.ex/s.ex;g["difference_energy_pct"]=100*g.ed/s.ed
print(g.to_string())
print("\nBy block:")
g=df.groupby("block")[["ex","ey","ed","inner"]].sum()
g["ratio"]=np.sqrt(g.ex/g.ey);g["cos"]=g.inner/np.sqrt(g.ex*g.ey)
g["difference_energy_pct"]=100*g.ed/s.ed
print(g.to_string())
print("\nLargest effective updates:")
print(df.nlargest(12,"ex")[["key","normx","normy","cos","topx","topy","rankx","ranky"]].to_string(index=False))
print("\nLargest effective differences:")
print(df.nlargest(12,"ed")[["key","ed","normx","normy","cos","ratio"]].to_string(index=False))
print("\nSpectrum summaries:",df[["topx","topy","rankx","ranky","residual_after_scale"]].describe().to_string())
n=240*16*1536
init_energy=n/(3*1536)
print("\nA expected initial energy",init_energy,"X energy",s.aex,"Y energy",s.aey,"cross",s.aip)
print("A excess-energy ratio",(s.aex-init_energy)/(s.aey-init_energy))
print("A inferred update correlation",(s.aip-init_energy)/np.sqrt((s.aex-init_energy)*(s.aey-init_energy)))
print("B energy ratio",s.bex/s.bey,"B global cosine",s.bip/np.sqrt(s.bex*s.bey))
print("Effective-update energy profile correlation",pearsonr(df.ex,df.ey))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Global (concatenated effective BA updates):
X norm 8.55882104591098 Y norm 7.285973168803902 ratio 1.1746984030296717 cos 0.9690049374433176 difference norm 2.3421795485526395 relative difference to Y 0.3214642017323188 best X = alpha Y alpha 1.1382885525425321 fraction X energy not explained by scaled Y 0.06102943121047211

By attention/projection (summed squared Frobenius norms):
                     ex         ey        ed      inner  norm_ratio       cos  X_energy_pct  difference_energy_pct
attn  proj                                                                                                        
attn1 to_k     5.963334   4.626191  0.404886   5.092319    1.135358  0.969526      8.140691               7.380621
      to_out   7.735465   5.728311  0.486795   6.488490    1.162064  0.974736     10.559869               8.873721
      to_q     7.259565   5.552435  0.489797   6.161102    1.143440  0.970424      9.910207               8.928442
      to_v     4.854974   3.966147  0.277210   4.271955    1.106392  0.973529      6.627642               5.053230
attn2 to_k     7.781904   5.724591  0.617274   6.444610    1.165925  0.965565     10.623264              11.252201
      to_out  11.488197   7.735404  0.997777   9.112913    1.218665  0.966696     15.682814              18.188336
      to_q     6.592939   5.011191  0.603679   5.500225    1.147015  0.956909      9.000179              11.004380
      to_v    21.577040  14.741135  1.608387  17.354894    1.209847  0.973107     29.455335              29.319069

By block:
             ex        ey        ed     inner     ratio       cos  difference_energy_pct
block                                                                                   
0      2.477606  1.710167  0.166478  2.010647  1.203641  0.976788               3.034711
1      2.060373  1.454561  0.141221  1.686856  1.190164  0.974404               2.574296
2      1.112439  0.756067  0.114995  0.876755  1.212992  0.956005               2.096236
3      1.052915  0.753250  0.097703  0.854231  1.182299  0.959200               1.781014
4      1.295336  0.947863  0.117069  1.063065  1.169011  0.959391               2.134037
5      1.221349  0.897165  0.101958  1.008278  1.166766  0.963217               1.858573
6      0.905345  0.705513  0.078349  0.766255  1.132803  0.958768               1.428211
7      1.048132  0.868889  0.079575  0.918723  1.098313  0.962708               1.450560
8      1.609250  1.463326  0.095067  1.488755  1.048676  0.970154               1.732964
9      1.341952  1.106758  0.085641  1.181535  1.101139  0.969508               1.561136
10     1.771027  1.486689  0.102580  1.577568  1.091447  0.972222               1.869916
11     2.237362  1.859610  0.114941  1.991016  1.096875  0.976103               2.095235
12     1.609690  1.333710  0.084172  1.429614  1.098602  0.975702               1.534357
13     2.661506  2.122722  0.152774  2.315727  1.119740  0.974265               2.784901
14     4.647581  3.703854  0.205737  4.072849  1.120177  0.981653               3.750343
15     3.133788  2.367842  0.170220  2.665705  1.150425  0.978590               3.102926
16     3.158345  2.380974  0.217364  2.660977  1.151735  0.970363               3.962308
17     1.428011  1.062714  0.110846  1.189940  1.159198  0.965942               2.020595
18     1.608471  1.176425  0.125860  1.329518  1.169296  0.966508               2.294285
19     1.115910  0.870284  0.085960  0.950118  1.132359  0.964122               1.566945
20     4.185778  2.691793  0.325374  3.276098  1.247002  0.975996               5.931206
21     2.802703  1.878273  0.270287  2.205344  1.221544  0.961188               4.927028
22     1.446912  1.034291  0.119232  1.180986  1.182768  0.965388               2.173469
23     1.310284  0.929011  0.111409  1.063943  1.187606  0.964329               2.030854
24     2.074685  1.139921  0.374318  1.420144  1.349083  0.923462               6.823389
25     1.892246  1.323278  0.157067  1.529229  1.195813  0.966403               2.863150
26     5.448303  3.456791  0.469067  4.218013  1.255435  0.971943               8.550558
27     3.975091  2.833109  0.303066  3.252567  1.184519  0.969217               5.524544
28     6.464657  4.489723  0.469813  5.242284  1.199950  0.973056               8.564155
29     6.156369  4.280833  0.437663  4.999769  1.199218  0.973921               7.978100

Largest effective updates:
                                               key    normx    normy      cos     topx     topy    rankx    ranky
    transformer.blocks.26.attn2.to_v.lora_A.weight 1.681773 1.288151 0.975518 0.994668 0.991712 1.042877 1.063721
    transformer.blocks.14.attn2.to_v.lora_A.weight 1.595535 1.415639 0.984640 0.973136 0.970068 1.164330 1.183069
    transformer.blocks.28.attn2.to_v.lora_A.weight 1.577610 1.221722 0.976442 0.960321 0.954749 1.241071 1.278971
transformer.blocks.20.attn2.to_out.0.lora_A.weight 1.477035 1.177648 0.981381 0.981777 0.974949 1.123005 1.163449
 transformer.blocks.0.attn1.to_out.0.lora_A.weight 1.195400 0.951935 0.986554 0.995126 0.993595 1.039304 1.050198
    transformer.blocks.29.attn1.to_q.lora_A.weight 1.190015 0.995499 0.970961 0.986684 0.985183 1.100257 1.112234
transformer.blocks.26.attn2.to_out.0.lora_A.weight 1.124473 0.887201 0.971197 0.864977 0.854944 1.670346 1.737511
    transformer.blocks.13.attn2.to_v.lora_A.weight 1.086415 0.967984 0.980229 0.967017 0.961215 1.208493 1.243040
    transformer.blocks.29.attn2.to_v.lora_A.weight 1.084197 0.838540 0.976097 0.965420 0.951759 1.230263 1.316382
    transformer.blocks.16.attn2.to_v.lora_A.weight 1.057180 0.888524 0.970960 0.965410 0.954215 1.221125 1.287009
    transformer.blocks.29.attn1.to_k.lora_A.weight 1.043534 0.892541 0.971094 0.964399 0.961521 1.253894 1.275376
    transformer.blocks.27.attn2.to_v.lora_A.weight 1.033644 0.852653 0.975885 0.688950 0.694970 2.045682 2.073337

Largest effective differences:
                                               key       ed    normx    normy      cos    ratio
    transformer.blocks.26.attn2.to_v.lora_A.weight 0.261014 1.681773 1.288151 0.975518 1.305571
    transformer.blocks.28.attn2.to_v.lora_A.weight 0.217466 1.577610 1.221722 0.976442 1.291300
transformer.blocks.20.attn2.to_out.0.lora_A.weight 0.154405 1.477035 1.177648 0.981381 1.254225
transformer.blocks.26.attn2.to_out.0.lora_A.weight 0.113767 1.124473 0.887201 0.971197 1.267439
transformer.blocks.24.attn2.to_out.0.lora_A.weight 0.110481 0.693520 0.453527 0.915931 1.529169
    transformer.blocks.29.attn1.to_q.lora_A.weight 0.106640 1.190015 0.995499 0.970961 1.195396
    transformer.blocks.29.attn2.to_v.lora_A.weight 0.103809 1.084197 0.838540 0.976097 1.292958
    transformer.blocks.14.attn2.to_v.lora_A.weight 0.101749 1.595535 1.415639 0.984640 1.127078
transformer.blocks.27.attn2.to_out.0.lora_A.weight 0.101563 0.879537 0.647581 0.958075 1.358189
 transformer.blocks.0.attn1.to_out.0.lora_A.weight 0.089877 1.195400 0.951935 0.986554 1.255758
    transformer.blocks.20.attn2.to_v.lora_A.weight 0.089686 0.983882 0.754322 0.975081 1.304326
transformer.blocks.21.attn2.to_out.0.lora_A.weight 0.085797 0.857101 0.654990 0.959967 1.308570

Spectrum summaries:              topx        topy       rankx       ranky  residual_after_scale
count  240.000000  240.000000  240.000000  240.000000            240.000000
mean     0.673721    0.667188    3.723334    3.818050              0.251069
std      0.209234    0.206812    2.349414    2.386911              0.044661
min      0.195187    0.194017    1.039304    1.050198              0.154210
25%      0.506395    0.500444    1.885435    1.938736              0.226017
50%      0.688762    0.680142    3.046341    3.196772              0.246673
75%      0.855089    0.852643    4.889725    5.066086              0.270605
max      0.995126    0.993595   11.052989   11.515986              0.585966

A expected initial energy 1280.0 X energy 1472.7504686700427 Y energy 1431.863069482878 cross 1448.8884150949168
A excess-energy ratio 1.2692385932036923
A inferred update correlation 0.9871338666506491
B energy ratio 1.2040593250175675 B global cosine 0.9746532657928004
Effective-update energy profile correlation PearsonRResult(statistic=np.float64(0.9863028298618658), pvalue=np.float64(2.7900732716799426e-188))

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
df=pd.read_csv("/work/scratch/metrics.csv")
print("Projections with larger effective update in X:",int((df.ex>df.ey).sum()),"/",len(df))
print("Projections with larger B norm in X:",int((df.bex>df.bey).sum()),"/",len(df))
print("Effective-update cosine min/median/max:",df.cos.min(),df.cos.median(),df.cos.max())
for part in ["attn1","attn2"]:
    d=df[df.attn==part]
    print(part,"X squared-energy share",d.ex.sum()/df.ex.sum(),
          "Y squared-energy share",d.ey.sum()/df.ey.sum(),
          "difference squared-energy share",d.ed.sum()/df.ed.sum())
d=df[df.block>=20]
print("Blocks 20-29: X/Y/difference squared-energy shares",
      d.ex.sum()/df.ex.sum(),d.ey.sum()/df.ey.sum(),d.ed.sum()/df.ed.sum())
print("Most divergent projections:")
print(df.nsmallest(8,"cos")[["key","cos","ratio","ed"]].to_string(index=False))

# Check whether growth is spread across B's singular spectrum rather than just
# a single enlarged dominant direction.
specx=[]; specy=[]
for k in sorted(W):
    if k.startswith("x/") and "lora_B" in k:
        specx.append(np.linalg.svd(W[k].astype(np.float64),compute_uv=False))
        specy.append(np.linalg.svd(W["y/"+k[2:]].astype(np.float64),compute_uv=False))
sx,sy=np.array(specx),np.array(specy)
print("B singular-mode aggregate X/Y norm ratios (largest to smallest):")
print(np.sqrt((sx*sx).sum(0)/(sy*sy).sum(0)))
print("B singular-mode per-projection median X/Y ratios:")
print(np.median(sx/sy,axis=0))
print("NOTE: These are weight-growth ratios, not measured training-step ratios.")
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Projections with larger effective update in X: 239 / 240
Projections with larger B norm in X: 240 / 240
Effective-update cosine min/median/max: 0.810335479345088 0.9690987115053994 0.9880380560433877
attn1 X squared-energy share 0.3523840809043518 Y squared-energy share 0.37436059566557217 difference squared-energy share 0.3023601404184441
attn2 X squared-energy share 0.6476159190956482 Y squared-energy share 0.6256394043344279 difference squared-energy share 0.6976398595815558
Blocks 20-29: X/Y/difference squared-energy shares 0.4881277888877692 0.45317583429278446 0.5536645311147035
Most divergent projections:
                                               key      cos    ratio       ed
    transformer.blocks.24.attn2.to_q.lora_A.weight 0.810335 1.609973 0.084420
    transformer.blocks.24.attn2.to_k.lora_A.weight 0.890869 1.478614 0.048223
transformer.blocks.24.attn2.to_out.0.lora_A.weight 0.915931 1.529169 0.110481
    transformer.blocks.21.attn2.to_k.lora_A.weight 0.927488 1.210175 0.030020
     transformer.blocks.0.attn2.to_k.lora_A.weight 0.937080 1.238078 0.014085
 transformer.blocks.2.attn2.to_out.0.lora_A.weight 0.940827 1.188062 0.009965
     transformer.blocks.4.attn2.to_q.lora_A.weight 0.943232 1.144565 0.016686
 transformer.blocks.2.attn1.to_out.0.lora_A.weight 0.944385 1.177513 0.010515
B singular-mode aggregate X/Y norm ratios (largest to smallest):
[1.0925 1.1096 1.1117 1.1084 1.1023 1.0964 1.0979 1.0932 1.0891 1.0867 1.0883 1.0885 1.0802 1.0825 1.0803 1.0796]
B singular-mode per-projection median X/Y ratios:
[1.0847 1.0981 1.1047 1.1037 1.0948 1.0863 1.0953 1.0896 1.0807 1.0824 1.0813 1.0826 1.071  1.0743 1.0678 1.0751]
NOTE: These are weight-growth ratios, not measured training-step ratios.

```
````

## Astra, reply 4

Longer: X
Factor: 1.25
Same run: yes
Same videos: yes

Evidence: These are best guesses, not uniquely recoverable training metadata.
- **Longer:** X has larger B norms in **240/240** projections and larger effective-update norms ‖BA‖ in **239/240**. Concatenated effective-update norms are **8.5588 for X versus 7.2860 for Y**.
- **Factor:** X/Y squared-norm ratios are **1.2041 for B** and **1.2692 for A after subtracting its expected initialization energy**. These suggest modest additional training; **1.25× is a rough estimate**, not a calibrated step count. Learning rates and optimization dynamics could change it substantially.
- **Same run:** Mean corresponding A cosine similarity is **0.997843**; global B cosine is **0.974653**, and effective-update cosine is **0.969005**. This strongly suggests shared initialization and a closely related training trajectory, consistent with Y being an earlier checkpoint of X. It cannot exclude branched runs.
- **Same videos:** Projection-wise effective-update energies correlate at **0.986303**, alongside strong directional agreement. Continuing on the same videos is plausible, but this is the weakest inference: weights alone cannot establish dataset identity.

Differences:
- X mostly strengthens existing changes, but is **not merely a rescaled Y**: optimal global rescaling leaves **6.10% of X’s squared update norm unexplained**.
- Cross-attention accounts for **64.76%** of X’s update energy versus **62.56%** of Y’s, and **69.76%** of their difference energy. Cross-attention value and output projections contribute **29.32%** and **18.19%** of that difference.
- Blocks **20–29** account for **55.37%** of difference energy. The largest individual difference is **block 26 cross-attention to_v**, whose update norm rises from **1.2882 to 1.6818**.
- The sharpest directional departure is **block 24 cross-attention to_q**: cosine **0.8103**, norm ratio **1.6100**.
- These locate parameter changes, not identifiable subjects, styles, or motions. Those semantic claims require the base model and behavioral testing.

Confidence: 60%

