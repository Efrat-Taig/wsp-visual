> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r06`

Experiment 7: crossed control. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T21:52:16Z to 2026-11-19T21:54:22Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r06/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, re, pandas as pd
print("keys",len(W))
for p in ['x','y']:
    keys=sorted(k for k in W if k.startswith(p+'/'))
    print(p,"tensors",len(keys),"shapes",sorted(set(W[k].shape for k in keys)))
    for part in ['lora_A','lora_B']:
        a=np.concatenate([W[k].ravel() for k in keys if part in k])
        print(p,part,"n",a.size,"mean",float(a.mean()),"std",float(a.std()),
              "min/max",float(a.min()),float(a.max()),"zeros",float(np.mean(a==0)),
              "outside_init",float(np.mean(np.abs(a)>1/np.sqrt(1536))))
rows=[]
for k in sorted(k for k in W if k.startswith('x/') and 'lora_A' in k):
    name=k[2:]; kb=name.replace('lora_A','lora_B')
    ax=W[k].astype(np.float64); ay=W['y/'+name].astype(np.float64)
    bx=W['x/'+kb].astype(np.float64); by=W['y/'+kb].astype(np.float64)
    def cos(a,b):
        return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b))) if np.linalg.norm(a)*np.linalg.norm(b)>0 else np.nan
    def unorm(a,b):
        return np.sqrt(max(0,np.sum((a@a.T)*(b.T@b))))
    ux=unorm(ax,bx); uy=unorm(ay,by)
    dot=np.sum((bx.T@by)*(ax@ay.T))
    rows.append(dict(name=name,block=int(name.split('.')[2]),attn=name.split('.')[3],proj=name.split('.')[4],
                     ax=np.linalg.norm(ax),ay=np.linalg.norm(ay),bx=np.linalg.norm(bx),by=np.linalg.norm(by),
                     ac=cos(ax,ay),bc=cos(bx,by),ad=np.linalg.norm(ax-ay),bd=np.linalg.norm(bx-by),
                     ux=ux,uy=uy,uc=dot/(ux*uy) if ux*uy else np.nan,
                     aeq=np.mean(ax==ay),beq=np.mean(bx==by)))
df=pd.DataFrame(rows)
pd.set_option('display.max_columns',30); pd.set_option('display.width',220)
print("\nSummary\n",df.drop(columns=['name','attn','proj']).describe().to_string())
print("\nBy attention/projection\n",df.groupby(['attn','proj']).mean(numeric_only=True).to_string())
print("\nBy block\n",df.groupby('block')[['bx','by','ad','ac','bc','ux','uy','uc']].mean().to_string())
import os
os.makedirs('/work/scratch',exist_ok=True)
df.to_pickle('/work/scratch/summary.pkl')
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
keys 960
x tensors 480 shapes [(16, 1536), (1536, 16)]
x lora_A n 5898240 mean -4.839732810069108e-06 std 0.01580168306827545 min/max -0.08179599791765213 0.07739116996526718 zeros 0.0 outside_init 0.0826322767469618
x lora_B n 5898240 mean 6.343893801386002e-07 std 0.003810813184827566 min/max -0.054472703486680984 0.05276591703295708 zeros 0.0 outside_init 8.019341362847222e-05
y tensors 480 shapes [(16, 1536), (1536, 16)]
y lora_A n 5898240 mean -3.678241455418174e-06 std 0.016087159514427185 min/max -0.0952988937497139 0.08487185835838318 zeros 0.0 outside_init 0.09395853678385417
y lora_B n 5898240 mean 1.359297925773717e-06 std 0.004284846596419811 min/max -0.059307731688022614 0.057893507182598114 zeros 0.0 outside_init 0.00017072889539930555

Summary
            block          ax          ay          bx          by          ac          bc          ad          bd          ux          uy          uc           aeq    beq
count  240.00000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  2.400000e+02  240.0
mean    14.50000    2.474121    2.517352    0.588776    0.661375    0.949948    0.499920    0.763746    0.609303    0.500227    0.600073    0.490597  1.695421e-07    0.0
std      8.67353    0.123493    0.152382    0.101421    0.117705    0.035335    0.197654    0.277794    0.148534    0.235001    0.303015    0.200016  2.626535e-06    0.0
min      0.00000    2.346108    2.355254    0.434581    0.464502    0.740395   -0.034051    0.365601    0.245027    0.266031    0.302359    0.023859  0.000000e+00    0.0
25%      7.00000    2.403525    2.428240    0.521791    0.586184    0.943446    0.355300    0.592736    0.511562    0.359832    0.420868    0.333883  0.000000e+00    0.0
50%     14.50000    2.433041    2.463154    0.564726    0.633204    0.958413    0.497909    0.701186    0.625649    0.410812    0.493274    0.489621  0.000000e+00    0.0
75%     22.00000    2.497379    2.541663    0.619909    0.714364    0.970996    0.617556    0.850049    0.702916    0.549685    0.651139    0.625326  0.000000e+00    0.0
max     29.00000    3.310407    3.314694    1.014486    1.149393    0.988512    0.955560    2.080881    1.015193    1.681773    2.385522    0.929078  4.069010e-05    0.0

By attention/projection
               block        ax        ay        bx        by        ac        bc        ad        bd        ux        uy        uc       aeq  beq
attn  proj                                                                                                                                      
attn1 to_k     14.5  2.436466  2.475219  0.587382  0.669706  0.961381  0.497043  0.677608  0.620395  0.418220  0.501150  0.480807  0.000000  0.0
      to_out   14.5  2.480285  2.519837  0.567469  0.620415  0.971350  0.681791  0.592036  0.449601  0.471359  0.546561  0.663781  0.000000  0.0
      to_q     14.5  2.462154  2.498234  0.592113  0.660770  0.960139  0.513736  0.696295  0.608415  0.456453  0.531387  0.495266  0.000000  0.0
      to_v     14.5  2.428582  2.452567  0.522269  0.567819  0.975683  0.664397  0.530828  0.433309  0.388300  0.434841  0.651832  0.000000  0.0
attn2 to_k     14.5  2.444653  2.463812  0.593008  0.660441  0.934053  0.295402  0.873595  0.734914  0.489617  0.556754  0.305282  0.000001  0.0
      to_out   14.5  2.504308  2.569933  0.629450  0.726582  0.945616  0.489569  0.824726  0.661562  0.556867  0.712376  0.502601  0.000000  0.0
      to_q     14.5  2.420007  2.445351  0.561632  0.640276  0.954753  0.430090  0.723654  0.633969  0.454777  0.538134  0.379135  0.000000  0.0
      to_v     14.5  2.616511  2.713869  0.656881  0.744987  0.896608  0.427335  1.191226  0.732260  0.766224  0.979381  0.446073  0.000000  0.0

By block
              bx        by        ad        ac        bc        ux        uy        uc
block                                                                                
0      0.525698  0.605703  0.608676  0.968941  0.644915  0.479548  0.616130  0.639732
1      0.549814  0.634613  0.677828  0.961235  0.561201  0.473940  0.617124  0.563131
2      0.508431  0.549077  0.619133  0.965120  0.429011  0.365041  0.416030  0.402644
3      0.521143  0.597499  0.677023  0.960418  0.444071  0.361429  0.467595  0.428974
4      0.535562  0.583674  0.778185  0.945473  0.305249  0.398140  0.447647  0.323624
5      0.511782  0.590293  0.765967  0.949642  0.340908  0.373304  0.476504  0.321791
6      0.496357  0.561553  0.697172  0.956507  0.332205  0.334929  0.428828  0.323691
7      0.517152  0.564231  0.682042  0.958114  0.385225  0.358991  0.432787  0.368170
8      0.548066  0.602740  0.814804  0.939981  0.354363  0.432923  0.514326  0.360387
9      0.540379  0.594946  0.788751  0.944818  0.310659  0.402243  0.453590  0.285444
10     0.560894  0.628521  0.838098  0.941377  0.406723  0.456347  0.590005  0.383847
11     0.575859  0.628724  0.906254  0.931363  0.355733  0.497540  0.579050  0.327623
12     0.571569  0.649283  0.831161  0.942554  0.423734  0.440121  0.526802  0.379294
13     0.588968  0.644800  1.031044  0.909721  0.353063  0.528878  0.558883  0.332995
14     0.654416  0.720611  0.904021  0.939957  0.523218  0.662407  0.684722  0.508580
15     0.660981  0.735740  0.972978  0.926265  0.471352  0.595367  0.722320  0.453257
16     0.633609  0.695076  0.959116  0.921866  0.415492  0.581927  0.585740  0.384973
17     0.580786  0.672409  0.759858  0.950953  0.455681  0.417023  0.501713  0.441383
18     0.564942  0.635960  0.708558  0.957082  0.530554  0.435260  0.530219  0.496218
19     0.519993  0.577060  0.592063  0.969378  0.509967  0.372487  0.413273  0.507069
20     0.623537  0.691125  0.682967  0.962636  0.641046  0.610161  0.720022  0.664573
21     0.607183  0.695868  0.838824  0.940067  0.554142  0.542652  0.648877  0.588486
22     0.570553  0.706419  0.768898  0.949399  0.522888  0.420543  0.618255  0.490539
23     0.564390  0.632972  0.698796  0.957240  0.510795  0.402448  0.468752  0.523914
24     0.603620  0.705149  0.697557  0.959801  0.662671  0.497808  0.643726  0.680940
25     0.594899  0.695499  0.619702  0.967802  0.678203  0.482666  0.624045  0.678952
26     0.704619  0.806427  0.774020  0.952922  0.657644  0.703813  0.908436  0.655310
27     0.688640  0.733860  0.667184  0.965216  0.748230  0.680390  0.763431  0.749723
28     0.800734  0.899592  0.967963  0.928920  0.652171  0.847552  1.077300  0.650564
29     0.738689  0.801814  0.583739  0.973670  0.816495  0.850935  0.966059  0.802086

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.stats import pearsonr
df=pd.read_pickle('/work/scratch/summary.pkl')
rows=[]
for name in df.name:
    ax=W['x/'+name].astype(float); ay=W['y/'+name].astype(float)
    kb=name.replace('lora_A','lora_B')
    bx=W['x/'+kb].astype(float); by=W['y/'+kb].astype(float)
    row={'name':name,'attn':name.split('.')[3],'proj':name.split('.')[4]}
    for p,a,b in [('x',ax,bx),('y',ay,by)]:
        sb=np.linalg.svd(b,compute_uv=False)
        qa,ra=np.linalg.qr(a.T,mode='reduced')
        qb,rb=np.linalg.qr(b,mode='reduced')
        su=np.linalg.svd(rb@ra.T,compute_uv=False)
        for j in [0,3,7,11,15]:
            row[f'{p}_b{j+1}']=sb[j]
        row[p+'_u_top1']=su[0]**2/np.sum(su**2)
        row[p+'_u_top4']=np.sum(su[:4]**2)/np.sum(su**2)
        row[p+'_u_erank']=np.exp(-np.sum((su**2/np.sum(su**2))*np.log(su**2/np.sum(su**2))))
        row[p+'_bmeanenergy']=np.linalg.norm(b.mean(axis=1)*4)**2/np.linalg.norm(b)**2
        row[p+'_ameanenergy']=np.linalg.norm(a.mean(axis=0)*4)**2/np.linalg.norm(a)**2
        row[p+'_avar']=np.mean(a*a)
    u,s,v=np.linalg.svd(np.concatenate([bx,by],axis=1),full_matrices=False)
    for rank in [0,1,4,8,16]:
        xx=bx-u[:,:rank]@(u[:,:rank].T@bx)
        yy=by-u[:,:rank]@(u[:,:rank].T@by)
        row[f'bc_remove{rank}']=np.sum(xx*yy)/np.linalg.norm(xx)/np.linalg.norm(yy)
        row[f'benergy_ratio_remove{rank}']=np.sum(yy**2)/np.sum(xx**2)
    rows.append(row)
d=pd.DataFrame(rows)
pd.set_option('display.width',240)
print("Global norms, squared norms and ratios")
for aa,bb in [('ax','ay'),('bx','by'),('ux','uy')]:
    sx=np.sum(df[aa]**2); sy=np.sum(df[bb]**2)
    print(aa,bb,"norms",np.sqrt(sx),np.sqrt(sy),"energy ratio",sy/sx)
print("A excess initialization energy ratio",(np.sum(df.ay**2)-240*16/3)/(np.sum(df.ax**2)-240*16/3))
print("Global B cosine",np.sum(df.bc*df.bx*df.by)/np.linalg.norm(df.bx)/np.linalg.norm(df.by))
print("Global BA cosine",np.sum(df.uc*df.ux*df.uy)/np.linalg.norm(df.ux)/np.linalg.norm(df.uy))
print("Module norm profile Pearson",pearsonr(df.ux,df.uy))
print("\nSpectral summary\n",d.drop(columns=['name','attn','proj']).describe().to_string())
print("\nGroup means\n",d.groupby(['attn','proj']).mean(numeric_only=True).to_string())
print("\nLargest changes in BA\n",
      df.assign(diff=np.sqrt(df.ux**2+df.uy**2-2*df.uc*df.ux*df.uy)).sort_values('diff',ascending=False)[['name','ux','uy','uc','diff']].head(18).to_string(index=False))
d.to_pickle('/work/scratch/spectra.pkl')
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Global norms, squared norms and ratios
ax ay norms 38.376431161196344 39.069743482074436 energy ratio 1.0364585774897392
bx by norms 9.255052408687794 10.406304286964016 energy ratio 1.2642567376888236
ux uy norms 8.55882104591098 10.40987751563069 energy ratio 1.4793241503113663
A excess initialization energy ratio 1.2785694242693282
Global B cosine 0.5169416546130137
Global BA cosine 0.5568641600190081
Module norm profile Pearson PearsonRResult(statistic=np.float64(0.9291226948544661), pvalue=np.float64(8.184926183325446e-105))

Spectral summary
              x_b1        x_b4        x_b8       x_b12       x_b16    x_u_top1    x_u_top4   x_u_erank  x_bmeanenergy  x_ameanenergy      x_avar        y_b1        y_b4        y_b8       y_b12       y_b16    y_u_top1    y_u_top4   y_u_erank  y_bmeanenergy  y_ameanenergy      y_avar  bc_remove0  benergy_ratio_remove0  bc_remove1  benergy_ratio_remove1  bc_remove4  benergy_ratio_remove4  bc_remove8  benergy_ratio_remove8  bc_remove16  benergy_ratio_remove16
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000     240.000000     240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000     240.000000     240.000000  240.000000  240.000000             240.000000  240.000000             240.000000  240.000000             240.000000  240.000000             240.000000   240.000000              240.000000
mean     0.446118    0.113455    0.060953    0.042202    0.028777    0.673721    0.905557    3.723334       0.063522       0.062534    0.000250    0.502782    0.126477    0.067298    0.046207    0.031263    0.691037    0.914362    3.491523       0.061720       0.062267    0.000259    0.499920               1.270555    0.200741               1.143862    0.131159               1.106445    0.078855               1.073912    -0.122726                0.961951
std      0.129334    0.036708    0.024341    0.019788    0.015813    0.209234    0.092056    2.349414       0.051213       0.008826    0.000027    0.142117    0.045619    0.028096    0.021774    0.017504    0.210135    0.085901    2.198626       0.048135       0.010064    0.000033    0.197654               0.173376    0.248120               0.459179    0.128828               0.266730    0.100684               0.181336     0.083314                0.125291
min      0.211989    0.024018    0.011917    0.006325    0.003597    0.195187    0.625893    1.039304       0.000972       0.030255    0.000224    0.286737    0.030862    0.014788    0.009496    0.003536    0.247019    0.640206    1.022377       0.001164       0.036556    0.000226   -0.034051               0.860590   -0.665279               0.252958   -0.219324               0.596266   -0.134909               0.651847    -0.386402                0.688116
25%      0.354013    0.086899    0.044737    0.029075    0.017412    0.506395    0.868980    1.885435       0.027657       0.058506    0.000235    0.394759    0.091679    0.046943    0.029941    0.018802    0.513813    0.875006    1.659593       0.029658       0.057690    0.000240    0.355300               1.166878    0.067197               0.906147    0.043511               0.932910    0.006899               0.943238    -0.176845                0.874633
50%      0.421052    0.110605    0.056267    0.037565    0.024877    0.688762    0.936127    3.046341       0.052459       0.061568    0.000241    0.488377    0.121854    0.062334    0.041475    0.027112    0.714186    0.944780    2.765183       0.049985       0.061253    0.000247    0.497909               1.250752    0.242546               1.114958    0.120599               1.050851    0.061287               1.060706    -0.115511                0.957051
75%      0.518077    0.143694    0.071248    0.050628    0.034671    0.855089    0.979846    4.889725       0.079770       0.065107    0.000254    0.577762    0.158853    0.082487    0.055720    0.038840    0.889373    0.981908    4.747181       0.077030       0.064762    0.000263    0.617556               1.335534    0.377544               1.310600    0.209507               1.209179    0.145356               1.183497    -0.058359                1.034243
max      0.994159    0.215163    0.133273    0.106583    0.078732    0.995126    0.998995   11.052989       0.320152       0.119376    0.000446    1.124302    0.279923    0.151743    0.113173    0.090499    0.997357    0.999575   10.309494       0.350294       0.135895    0.000447    0.955560               2.216629    0.746015               4.341594    0.606400               2.694286    0.375122               1.852941     0.065436                1.551257

Group means
                   x_b1      x_b4      x_b8     x_b12     x_b16  x_u_top1  x_u_top4  x_u_erank  x_bmeanenergy  x_ameanenergy    x_avar      y_b1      y_b4      y_b8     y_b12     y_b16  y_u_top1  y_u_top4  y_u_erank  y_bmeanenergy  y_ameanenergy    y_avar  bc_remove0  benergy_ratio_remove0  bc_remove1  benergy_ratio_remove1  bc_remove4  benergy_ratio_remove4  bc_remove8  benergy_ratio_remove8  bc_remove16  benergy_ratio_remove16
attn  proj                                                                                                                                                                                                                                                                                                                                                                                                                                     
attn1 to_k    0.354151  0.154650  0.099900  0.074858  0.055453  0.448320  0.762257   7.105686       0.063496       0.062598  0.000242  0.409749  0.171659  0.110125  0.081192  0.060882  0.473780  0.784823   6.543630       0.062018       0.062123  0.000250    0.497043               1.302801    0.340597               1.218210    0.206245               1.092296    0.070006               1.023273    -0.229973                0.891939
      to_out  0.419862  0.111466  0.059802  0.041750  0.028676  0.631049  0.908562   3.820812       0.056267       0.060252  0.000251  0.458057  0.122696  0.066672  0.046100  0.031298  0.634560  0.905407   3.847597       0.055522       0.059724  0.000259    0.681791               1.197839    0.374326               1.129531    0.204898               1.100262    0.189052               1.111385    -0.161618                0.968648
      to_q    0.396766  0.139584  0.083831  0.061283  0.043802  0.543887  0.832449   5.455899       0.065868       0.062301  0.000247  0.456276  0.152802  0.091394  0.066032  0.046732  0.592146  0.856148   4.769278       0.063289       0.062041  0.000255    0.513736               1.256879    0.246334               1.132003    0.183472               1.089773    0.092344               1.057382    -0.157963                0.953537
      to_v    0.392255  0.105764  0.053233  0.038267  0.025645  0.642459  0.912945   3.712612       0.074255       0.063380  0.000240  0.419642  0.114931  0.060809  0.041175  0.027276  0.630507  0.911510   3.737997       0.062228       0.062358  0.000245    0.664397               1.185383    0.389620               1.182595    0.159318               1.124336    0.166435               1.117006    -0.138859                0.933455
attn2 to_k    0.471488  0.109115  0.054008  0.035715  0.024519  0.741149  0.939806   2.839445       0.075987       0.064010  0.000243  0.519998  0.119069  0.060772  0.040836  0.027309  0.742481  0.945516   2.716699       0.052178       0.060886  0.000247    0.295402               1.257827    0.063618               1.206295    0.041471               1.094998   -0.000124               1.127193    -0.061061                0.984912
      to_out  0.493221  0.112549  0.052270  0.033351  0.020795  0.714880  0.949747   2.808705       0.052789       0.060881  0.000256  0.577978  0.127115  0.055748  0.035348  0.021936  0.755327  0.961952   2.495005       0.059627       0.061374  0.000270    0.489569               1.333710    0.252487               1.074122    0.085978               1.068549    0.051743               1.003991    -0.094877                0.997930
      to_q    0.477801  0.085352  0.043117  0.026202  0.015370  0.806432  0.956511   2.281627       0.049813       0.061422  0.000238  0.533293  0.108780  0.048719  0.030151  0.017641  0.804350  0.961174   2.264379       0.053206       0.060943  0.000243    0.430090               1.330327   -0.100499               1.238992    0.119715               1.238874    0.052645               1.082339    -0.070063                0.978842
      to_v    0.563402  0.089160  0.041462  0.026187  0.015957  0.861591  0.982180   1.761888       0.069701       0.065424  0.000280  0.647262  0.094764  0.044146  0.028821  0.017030  0.895146  0.988363   1.557602       0.085693       0.068683  0.000302    0.427335               1.299677    0.039448               0.969151    0.048178               1.042471    0.008740               1.068723    -0.067391                0.986345

Largest changes in BA
                                               name       ux       uy       uc     diff
    transformer.blocks.28.attn2.to_v.lora_A.weight 1.577610 2.329508 0.627651 1.817184
    transformer.blocks.26.attn2.to_v.lora_A.weight 1.681773 2.385522 0.754375 1.570386
    transformer.blocks.14.attn2.to_v.lora_A.weight 1.595535 1.417456 0.529218 1.470087
    transformer.blocks.11.attn2.to_v.lora_A.weight 0.879003 1.326594 0.288997 1.363272
    transformer.blocks.15.attn2.to_v.lora_A.weight 0.937071 1.364228 0.378734 1.330747
    transformer.blocks.13.attn2.to_v.lora_A.weight 1.086415 1.100911 0.290180 1.303137
    transformer.blocks.10.attn2.to_v.lora_A.weight 0.711143 1.278563 0.294878 1.266578
    transformer.blocks.16.attn2.to_v.lora_A.weight 1.057180 0.820855 0.240542 1.172157
    transformer.blocks.22.attn2.to_v.lora_A.weight 0.575658 1.238459 0.361001 1.162079
    transformer.blocks.21.attn2.to_v.lora_A.weight 0.979539 1.161623 0.512745 1.068647
    transformer.blocks.16.attn2.to_k.lora_A.weight 0.880300 0.649515 0.136655 1.020063
transformer.blocks.20.attn2.to_out.0.lora_A.weight 1.477035 1.815667 0.831713 1.008612
     transformer.blocks.8.attn2.to_v.lora_A.weight 0.720023 0.946663 0.333174 0.980004
    transformer.blocks.29.attn2.to_v.lora_A.weight 1.084197 1.226298 0.652372 0.971890
transformer.blocks.28.attn2.to_out.0.lora_A.weight 0.856505 1.242167 0.644358 0.951571
transformer.blocks.26.attn2.to_out.0.lora_A.weight 1.124473 1.538106 0.799278 0.930275
transformer.blocks.15.attn2.to_out.0.lora_A.weight 0.870016 1.251527 0.680136 0.917670
    transformer.blocks.28.attn1.to_q.lora_A.weight 0.926429 1.023034 0.598217 0.878024

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
df=pd.read_pickle('/work/scratch/summary.pkl')
rows=[]
for name in df.name:
    kb=name.replace('lora_A','lora_B')
    ax=W['x/'+name].astype(float); ay=W['y/'+name].astype(float)
    bx=W['x/'+kb].astype(float); by=W['y/'+kb].astype(float)
    factors=[]
    for a,b in [(ax,bx),(ay,by)]:
        qa,ra=np.linalg.qr(a.T,mode='reduced')
        qb,rb=np.linalg.qr(b,mode='reduced')
        u,s,vh=np.linalg.svd(rb@ra.T,full_matrices=False)
        factors.append((qb@u,s,qa@vh.T))
    lx,sx,rx=factors[0]; ly,sy,ry=factors[1]
    row={'attn':name.split('.')[3],'proj':name.split('.')[4]}
    row['left_top1_abs_cos']=abs(lx[:,0]@ly[:,0])
    row['right_top1_abs_cos']=abs(rx[:,0]@ry[:,0])
    row['left_rank4_overlap']=np.sum((lx[:,:4].T@ly[:,:4])**2)/4
    row['right_rank4_overlap']=np.sum((rx[:,:4].T@ry[:,:4])**2)/4
    rows.append(row)
r=pd.DataFrame(rows)
print("Leading BA direction/subspace agreement\n",r.groupby(['attn','proj']).mean().to_string())
print("\nEnergy-weighted statistics by type")
for group,z in df.groupby(['attn','proj']):
    ex=np.sum(z.ux**2); ey=np.sum(z.uy**2); dot=np.sum(z.ux*z.uy*z.uc)
    print(group,"X energy",round(ex,6),"Y energy",round(ey,6),
          "Y/X norm",round(np.sqrt(ey/ex),6),"cos",round(dot/np.sqrt(ex*ey),6),
          "difference energy",round(ex+ey-2*dot,6))
ex=np.sum(df.ux**2);ey=np.sum(df.uy**2);dot=np.sum(df.ux*df.uy*df.uc)
print("\nGlobal effective update norm difference",np.sqrt(ex+ey-2*dot))
print("Best scalar Y ~= scalar X",dot/ex,"fraction Y energy unexplained",1-dot**2/(ex*ey))
print("Modules Y larger: B",int(np.sum(df.by>df.bx)),"BA",int(np.sum(df.uy>df.ux)),"of",len(df))
print("B energy ratio percentiles",np.percentile((df.by/df.bx)**2,[5,25,50,75,95]))
print("Individual tensors with most/least cosine")
print(df.sort_values('uc')[['name','uc']].iloc[np.r_[0:5,-5:0]].to_string(index=False))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Leading BA direction/subspace agreement
               left_top1_abs_cos  right_top1_abs_cos  left_rank4_overlap  right_rank4_overlap
attn  proj                                                                                  
attn1 to_k             0.491652            0.653087            0.290718             0.570754
      to_out           0.771486            0.844834            0.427192             0.656155
      to_q             0.601059            0.757980            0.300438             0.555830
      to_v             0.744994            0.829964            0.444098             0.672231
attn2 to_k             0.412748            0.481808            0.227708             0.410589
      to_out           0.604379            0.698450            0.389468             0.579299
      to_q             0.478314            0.680115            0.281713             0.536502
      to_v             0.588743            0.710685            0.317395             0.521782

Energy-weighted statistics by type
('attn1', 'to_k') X energy 5.963334 Y energy 8.63836 Y/X norm 1.203569 cos 0.572758 difference energy 6.379992
('attn1', 'to_out') X energy 7.735465 Y energy 10.75779 Y/X norm 1.179284 cos 0.76538 difference energy 4.529184
('attn1', 'to_q') X energy 7.259565 Y energy 9.563571 Y/X norm 1.14777 cos 0.586264 difference energy 7.053276
('attn1', 'to_v') X energy 4.854974 Y energy 6.111387 Y/X norm 1.121958 cos 0.709712 difference energy 3.234657
('attn2', 'to_k') X energy 7.781904 Y energy 9.854213 Y/X norm 1.125299 cos 0.334451 difference energy 11.77856
('attn2', 'to_out') X energy 11.488197 Y energy 18.950595 Y/X norm 1.284356 cos 0.644704 difference energy 11.413646
('attn2', 'to_q') X energy 6.592939 Y energy 9.164817 Y/X norm 1.179023 cos 0.422941 difference energy 9.182528
('attn2', 'to_v') X energy 21.57704 Y energy 35.324817 Y/X norm 1.279511 cos 0.508616 difference energy 28.818076

Global effective update norm difference 9.076889264198133
Best scalar Y ~= scalar X 0.6772997901868661 fraction Y energy unexplained 0.6899023072863246
Modules Y larger: B 232 BA 222 of 240
B energy ratio percentiles [1.0339 1.1669 1.2508 1.3355 1.5533]
Individual tensors with most/least cosine
                                              name       uc
     transformer.blocks.4.attn2.to_k.lora_A.weight 0.023859
     transformer.blocks.9.attn2.to_k.lora_A.weight 0.053280
     transformer.blocks.2.attn2.to_k.lora_A.weight 0.057277
     transformer.blocks.6.attn2.to_k.lora_A.weight 0.057558
    transformer.blocks.13.attn2.to_k.lora_A.weight 0.113256
    transformer.blocks.28.attn1.to_v.lora_A.weight 0.888883
 transformer.blocks.0.attn1.to_out.0.lora_A.weight 0.895895
    transformer.blocks.29.attn1.to_v.lora_A.weight 0.899803
transformer.blocks.28.attn1.to_out.0.lora_A.weight 0.916913
transformer.blocks.29.attn1.to_out.0.lora_A.weight 0.929078

```
````

## Astra, reply 4

Longer: Y
Factor: 1.25
Same run: no
Same videos: no

Evidence: **These are best guesses, not uniquely recoverable training histories.** Learning rates, optimization, and data can change weight magnitudes independently of step count.

- **Longer / factor:** Across all tensors, \(\|B_X\|_F=9.2551\) and \(\|B_Y\|_F=10.4063\): squared-norm ratio **1.2643**. Y has larger B norms in **232/240** projections. Subtracting the expected initialization energy from total A squared norms gives a Y/X excess-energy ratio of **1.2786**. These suggest roughly **1.25×** more steps *if accumulated update energy grows approximately linearly with steps under comparable training settings*. That assumption is unverified.
- **Same run:** Mean corresponding A cosine is **0.94995**, strongly suggesting shared initialization or ancestry. However, global B cosine is **0.51694**, and effective-update cosine, comparing \(B_XA_X\) with \(B_YA_Y\), is **0.55686**. After removing the leading four pooled B output directions, mean residual cosine is only **0.13116**. I lean toward separate training trajectories sharing initialization, but these measurements cannot exclude successive checkpoints.
- **Same videos:** I weakly favor different videos because cross-attention changes disagree especially strongly: aggregate effective-update cosine is **0.33445** for text keys, versus **0.76538** for self-attention outputs. This is suggestive, not diagnostic: identical videos with different captions, sampling, or training settings could also produce disagreement.

Differences:
- Y’s total effective-update norm is **10.4099**, versus X’s **8.5588**—about **22% larger**.
- Y is not merely a stronger copy: the best scalar fit \( \Delta W_Y\approx c\Delta W_X \) leaves **69.0%** of Y’s update energy unexplained.
- The largest difference is in **cross-attention values**, accounting for **35.0%** of total squared update disagreement. Their update energy rises from **21.5770** in X to **35.3248** in Y. Cross-attention output energy rises from **11.4882** to **18.9506**.
- Self-attention values and outputs are more aligned than text-conditioning keys and queries. Thus, the clearest structural distinction concerns **how text conditioning changes video features**. The weights alone cannot identify particular subjects, styles, motions, or training videos.

Confidence: 35%

