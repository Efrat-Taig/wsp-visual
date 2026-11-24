> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp7-r02`

Experiment 7: crossed control. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-19T21:34:14Z to 2026-11-19T21:37:48Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp7-r02/` in the dataset release (see `ARTIFACTS.md`).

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

keys = {p: sorted(k[len(p)+1:] for k in W if k.startswith(p+"/")) for p in ["x","y"]}
print("Counts:", {p:len(v) for p,v in keys.items()}, "Identical key sets:", keys["x"]==keys["y"])
print("Shapes:", Counter(str(v.shape) for v in W.values()))
for p in ["x","y"]:
    for typ in ["A","B"]:
        arrs=[W[p+"/"+k] for k in keys[p] if f"lora_{typ}." in k]
        z=np.concatenate([a.ravel() for a in arrs])
        print(p,typ,"n",z.size,"mean",float(z.mean()),"std",float(z.std()),
              "norm",float(np.linalg.norm(z)),"min/max",float(z.min()),float(z.max()),
              "zero fraction",float(np.mean(z==0)))
for typ in ["A","B"]:
    ks=[k for k in keys["x"] if f"lora_{typ}." in k]
    a=np.concatenate([W["x/"+k].ravel() for k in ks]).astype(np.float64)
    b=np.concatenate([W["y/"+k].ravel() for k in ks]).astype(np.float64)
    print("XY",typ,"cos",np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30),
          "diff norm",np.linalg.norm(a-b),"equal fraction",np.mean(a==b),
          "Y-on-X slope",np.dot(a,b)/(np.dot(a,a)+1e-30))
print("First keys",keys["x"][:8])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Counts: {'x': 480, 'y': 480} Identical key sets: True
Shapes: Counter({'(16, 1536)': 480, '(1536, 16)': 480})
x A n 5898240 mean -4.839732810069108e-06 std 0.01580168306827545 norm 38.37579345703125 min/max -0.08179599791765213 0.07739116996526718 zero fraction 0.0
x B n 5898240 mean 6.343893801386002e-07 std 0.003810813184827566 norm 9.254833221435547 min/max -0.054472703486680984 0.05276591703295708 zero fraction 0.0
y A n 5898240 mean -3.678241455418174e-06 std 0.016087159514427185 norm 39.06913757324219 min/max -0.0952988937497139 0.08487185835838318 zero fraction 0.0
y B n 5898240 mean 1.359297925773717e-06 std 0.004284846596419811 norm 10.406098365783691 min/max -0.059307731688022614 0.057893507182598114 zero fraction 0.0
XY A cos 0.947325175603069 diff norm 12.587193856526362 equal fraction 1.6954210069444445e-07 Y-on-X slope 0.964439643943411
XY B cos 0.5169416546129935 diff norm 9.714573625403988 equal fraction 0.0 Y-on-X slope 0.5812449156376169
First keys ['transformer.blocks.0.attn1.to_k.lora_A.weight', 'transformer.blocks.0.attn1.to_k.lora_B.weight', 'transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'transformer.blocks.0.attn1.to_q.lora_A.weight', 'transformer.blocks.0.attn1.to_q.lora_B.weight', 'transformer.blocks.0.attn1.to_v.lora_A.weight', 'transformer.blocks.0.attn1.to_v.lora_B.weight']

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd, re
from scipy.stats import kurtosis
rows=[]
c=1/np.sqrt(1536)
for k in sorted(W):
    if not k.startswith("x/") or ".lora_A." not in k: continue
    name=k[2:]; kb=name.replace(".lora_A.",".lora_B.")
    ax=W["x/"+name].astype(float); ay=W["y/"+name].astype(float)
    bx=W["x/"+kb].astype(float); by=W["y/"+kb].astype(float)
    def cos(a,b): return np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)
    # Frobenius norms and inner products of BA without materializing it
    nx=np.sqrt(np.sum((bx.T@bx)*(ax@ax.T)))
    ny=np.sqrt(np.sum((by.T@by)*(ay@ay.T)))
    ip=np.sum((bx.T@by)*(ax@ay.T))
    rows.append(dict(block=int(re.search(r"blocks\.(\d+)",name).group(1)),
        attn=re.search(r"(attn[12])",name).group(1), proj=re.search(r"attn[12]\.(.*?)\.lora",name).group(1),
        A_x=np.linalg.norm(ax),A_y=np.linalg.norm(ay),B_x=np.linalg.norm(bx),B_y=np.linalg.norm(by),
        Acos=cos(ax,ay),Bcos=cos(bx,by),U_x=nx,U_y=ny,Ucos=ip/(nx*ny),
        Adiff=np.linalg.norm(ax-ay),Bdiff=np.linalg.norm(bx-by),
        Aout_x=np.mean(np.abs(ax)>c),Aout_y=np.mean(np.abs(ay)>c),
        Bkurt_x=kurtosis(bx.ravel()),Bkurt_y=kurtosis(by.ravel())))
df=pd.DataFrame(rows)
df.to_csv("/work/scratch/stats.csv",index=False)
pd.set_option("display.width",220)
pd.set_option("display.max_columns",30)
print("GROUP MEANS")
print(df.groupby(["attn","proj"]).mean().round(5).to_string())
print("\nBLOCK MEANS")
print(df.groupby("block")[["B_x","B_y","Bcos","U_x","U_y","Ucos","Adiff","Aout_x","Aout_y"]].mean().round(5).to_string())
print("\nQUANTILES")
print(df[["Acos","Bcos","Ucos"]].quantile([0,.1,.25,.5,.75,.9,1]).to_string())
print("\nTOTAL UPDATE NORM:",np.linalg.norm(df.U_x),np.linalg.norm(df.U_y))
print("TOTAL UPDATE COS:",np.sum(df.U_x*df.U_y*df.Ucos)/(np.linalg.norm(df.U_x)*np.linalg.norm(df.U_y)))
print("PER-MODULE norm ratios:",(df.B_y/df.B_x).describe().to_dict())
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
GROUP MEANS
                block      A_x      A_y      B_x      B_y     Acos     Bcos      U_x      U_y     Ucos    Adiff    Bdiff   Aout_x   Aout_y  Bkurt_x  Bkurt_y
attn  proj                                                                                                                                                  
attn1 to_k       14.5  2.43647  2.47522  0.58738  0.66971  0.96138  0.49704  0.41822  0.50115  0.48081  0.67761  0.62039  0.07201  0.08356  0.29321  0.38319
      to_out.0   14.5  2.48029  2.51984  0.56747  0.62041  0.97135  0.68179  0.47136  0.54656  0.66378  0.59204  0.44960  0.08520  0.09503  0.54645  0.58393
      to_q       14.5  2.46215  2.49823  0.59211  0.66077  0.96014  0.51374  0.45645  0.53139  0.49527  0.69629  0.60841  0.07897  0.08992  0.49019  0.60793
      to_v       14.5  2.42858  2.45257  0.52227  0.56782  0.97568  0.66440  0.38830  0.43484  0.65183  0.53083  0.43331  0.06917  0.07682  0.32333  0.34608
attn2 to_k       14.5  2.44465  2.46381  0.59301  0.66044  0.93405  0.29540  0.48962  0.55675  0.30528  0.87360  0.73491  0.08003  0.08563  0.50381  0.67529
      to_out.0   14.5  2.50431  2.56993  0.62945  0.72658  0.94562  0.48957  0.55687  0.71238  0.50260  0.82473  0.66156  0.07857  0.09404  0.45936  0.62804
      to_q       14.5  2.42001  2.44535  0.56163  0.64028  0.95475  0.43009  0.45478  0.53813  0.37913  0.72365  0.63397  0.07037  0.07816  0.22873  0.32073
      to_v       14.5  2.61651  2.71387  0.65688  0.74499  0.89661  0.42733  0.76622  0.97938  0.44607  1.19123  0.73226  0.12674  0.14851  0.70852  0.80255

BLOCK MEANS
           B_x      B_y     Bcos      U_x      U_y     Ucos    Adiff   Aout_x   Aout_y
block                                                                                 
0      0.52570  0.60570  0.64491  0.47955  0.61613  0.63973  0.60868  0.07310  0.08715
1      0.54981  0.63461  0.56120  0.47394  0.61712  0.56313  0.67783  0.07699  0.09565
2      0.50843  0.54908  0.42901  0.36504  0.41603  0.40264  0.61913  0.06216  0.07072
3      0.52114  0.59750  0.44407  0.36143  0.46760  0.42897  0.67702  0.06439  0.07897
4      0.53556  0.58367  0.30525  0.39814  0.44765  0.32362  0.77818  0.07015  0.07596
5      0.51178  0.59029  0.34091  0.37330  0.47650  0.32179  0.76597  0.06446  0.08157
6      0.49636  0.56155  0.33220  0.33493  0.42883  0.32369  0.69717  0.05872  0.07452
7      0.51715  0.56423  0.38523  0.35899  0.43279  0.36817  0.68204  0.06136  0.07287
8      0.54807  0.60274  0.35436  0.43292  0.51433  0.36039  0.81480  0.07854  0.08645
9      0.54038  0.59495  0.31066  0.40224  0.45359  0.28544  0.78875  0.07088  0.07774
10     0.56089  0.62852  0.40672  0.45635  0.59000  0.38385  0.83810  0.08250  0.09912
11     0.57586  0.62872  0.35573  0.49754  0.57905  0.32762  0.90625  0.08878  0.09790
12     0.57157  0.64928  0.42373  0.44012  0.52680  0.37929  0.83116  0.08452  0.09136
13     0.58897  0.64480  0.35306  0.52888  0.55888  0.33299  1.03104  0.09658  0.09959
14     0.65442  0.72061  0.52322  0.66241  0.68472  0.50858  0.90402  0.11595  0.12034
15     0.66098  0.73574  0.47135  0.59537  0.72232  0.45326  0.97298  0.10381  0.11632
16     0.63361  0.69508  0.41549  0.58193  0.58574  0.38497  0.95912  0.09895  0.09926
17     0.58079  0.67241  0.45568  0.41702  0.50171  0.44138  0.75986  0.07572  0.08463
18     0.56494  0.63596  0.53055  0.43526  0.53022  0.49622  0.70856  0.07422  0.08494
19     0.51999  0.57706  0.50997  0.37249  0.41327  0.50707  0.59206  0.06291  0.06765
20     0.62354  0.69112  0.64105  0.61016  0.72002  0.66457  0.68297  0.08439  0.09479
21     0.60718  0.69587  0.55414  0.54265  0.64888  0.58849  0.83882  0.09023  0.10124
22     0.57055  0.70642  0.52289  0.42054  0.61825  0.49054  0.76890  0.07379  0.09610
23     0.56439  0.63297  0.51080  0.40245  0.46875  0.52391  0.69880  0.06458  0.07446
24     0.60362  0.70515  0.66267  0.49781  0.64373  0.68094  0.69756  0.08142  0.10156
25     0.59490  0.69550  0.67820  0.48267  0.62405  0.67895  0.61970  0.07929  0.09507
26     0.70462  0.80643  0.65764  0.70381  0.90844  0.65531  0.77402  0.09429  0.11057
27     0.68864  0.73386  0.74823  0.68039  0.76343  0.74972  0.66718  0.10541  0.11131
28     0.80073  0.89959  0.65217  0.84755  1.07730  0.65056  0.96796  0.12281  0.14155
29     0.73869  0.80181  0.81650  0.85093  0.96606  0.80209  0.58374  0.11808  0.12939

QUANTILES
          Acos      Bcos      Ucos
0.00  0.740395 -0.034051  0.023859
0.10  0.911747  0.246287  0.243947
0.25  0.943446  0.355300  0.333883
0.50  0.958413  0.497909  0.489621
0.75  0.970996  0.617556  0.625326
0.90  0.979368  0.754504  0.746956
1.00  0.988512  0.955560  0.929078

TOTAL UPDATE NORM: 8.55882104591098 10.40987751563069
TOTAL UPDATE COS: 0.556864160019008
PER-MODULE norm ratios: {'count': 240.0, 'mean': 1.124731931348338, 'std': 0.07454216993367149, 'min': 0.9276796776981309, '25%': 1.080221142589837, '50%': 1.1183701862240756, '75%': 1.1556531661095342, 'max': 1.4888349432195966}

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd, re
from scipy.linalg import svd
df=pd.read_csv("/work/scratch/stats.csv")
rows=[]
for k in sorted(W):
    if not k.startswith("x/") or ".lora_A." not in k: continue
    name=k[2:]; kb=name.replace(".lora_A.",".lora_B.")
    ax=W["x/"+name].astype(float); ay=W["y/"+name].astype(float)
    bx=W["x/"+kb].astype(float); by=W["y/"+kb].astype(float)
    ux,sx,vx=svd(bx,full_matrices=False,check_finite=False)
    uy,sy,vy=svd(by,full_matrices=False,check_finite=False)
    row={"block":int(re.search(r"blocks\.(\d+)",name).group(1)),
         "attn":re.search(r"(attn[12])",name).group(1),
         "proj":re.search(r"attn[12]\.(.*?)\.lora",name).group(1)}
    row["B_subspace_overlap"]=np.sum((ux.T@uy)**2)/16
    row["A_excess_x"]=np.sum(ax*ax)-16/3
    row["A_excess_y"]=np.sum(ay*ay)-16/3
    row["A_excess_cross"]=np.sum(ax*ay)-16/3
    for r in [1,2,4,8]:
        # Remove leading common output directions, preserving rank coordinates.
        u,_,_=svd(np.concatenate([bx,by],axis=1),full_matrices=False,check_finite=False)
        xx=bx-u[:,:r]@(u[:,:r].T@bx)
        yy=by-u[:,:r]@(u[:,:r].T@by)
        row[f"Bcos_remove{r}"]=np.sum(xx*yy)/(np.linalg.norm(xx)*np.linalg.norm(yy))
    row["B_top1_x"]=sx[0]**2/np.sum(sx**2)
    row["B_top1_y"]=sy[0]**2/np.sum(sy**2)
    row["B_top4_x"]=np.sum(sx[:4]**2)/np.sum(sx**2)
    row["B_top4_y"]=np.sum(sy[:4]**2)/np.sum(sy**2)
    rows.append(row)
d=pd.DataFrame(rows)
print(d.groupby(["attn","proj"]).mean().round(5).to_string())
print("ALL MEANS",d.mean(numeric_only=True).to_dict())
ex=d.A_excess_x.sum(); ey=d.A_excess_y.sum(); ec=d.A_excess_cross.sum()
print("A init-subtracted energy X,Y,cross:",ex,ey,ec,"ratio",ey/ex,"correlation",ec/np.sqrt(ex*ey))
print("B norms increase count",int((df.B_y>df.B_x).sum()),"/240")
print("BA norms increase count",int((df.U_y>df.U_x).sum()),"/240")
print("Largest BA discrepancies")
df["D"]=np.sqrt(df.U_x**2+df.U_y**2-2*df.U_x*df.U_y*df.Ucos)
print(df.nlargest(15,"D")[["block","attn","proj","U_x","U_y","Ucos","D"]].round(5).to_string(index=False))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
                block  B_subspace_overlap  A_excess_x  A_excess_y  A_excess_cross  Bcos_remove1  Bcos_remove2  Bcos_remove4  Bcos_remove8  B_top1_x  B_top1_y  B_top4_x  B_top4_y
attn  proj                                                                                                                                                                       
attn1 to_k       14.5             0.26942     0.60917     0.80402         0.47117       0.34060       0.24567       0.20624       0.07001   0.36990   0.38185   0.70611   0.71988
      to_out.0   14.5             0.35301     0.82482     1.02822         0.74492       0.37433       0.20908       0.20490       0.18905   0.54952   0.54996   0.86708   0.85833
      to_q       14.5             0.24996     0.74090     0.92293         0.58367       0.24633       0.14522       0.18347       0.09234   0.45701   0.48607   0.77972   0.79600
      to_v       14.5             0.33350     0.56686     0.68481         0.47944       0.38962       0.16961       0.15932       0.16643   0.56954   0.55353   0.88020   0.87472
attn2 to_k       14.5             0.17174     0.64717     0.74065         0.28968       0.06362       0.05313       0.04147      -0.00012   0.63179   0.62525   0.90410   0.90600
      to_out.0   14.5             0.25338     0.95963     1.30083         0.76449       0.25249       0.11236       0.08598       0.05174   0.61238   0.63920   0.91963   0.92820
      to_q       14.5             0.26035     0.52511     0.64902         0.31857      -0.10050       0.15122       0.11972       0.05264   0.72675   0.71474   0.93262   0.93429
      to_v       14.5             0.17768     1.55136     2.08434         1.02735       0.03945       0.13943       0.04818       0.00874   0.73185   0.75469   0.95437   0.96126
ALL MEANS {'block': 14.5, 'B_subspace_overlap': 0.25863072616854516, 'A_excess_x': 0.8031269527918455, 'A_excess_y': 1.0268535656462485, 'A_excess_cross': 0.5849122400903681, 'Bcos_remove1': 0.20074146391479333, 'Bcos_remove2': 0.15321498559981575, 'Bcos_remove4': 0.13115937400263172, 'Bcos_remove8': 0.07885508478556788, 'B_top1_x': 0.5810924695030327, 'B_top1_y': 0.5881612160719425, 'B_top4_x': 0.8679785485820474, 'B_top4_y': 0.8723333685580484}
A init-subtracted energy X,Y,cross: 192.75046867004292 246.44485575509964 140.37893762168835 ratio 1.2785694242693266 correlation 0.6440867297996022
B norms increase count 232 /240
BA norms increase count 222 /240
Largest BA discrepancies
 block  attn     proj     U_x     U_y    Ucos       D
    28 attn2     to_v 1.57761 2.32951 0.62765 1.81718
    26 attn2     to_v 1.68177 2.38552 0.75438 1.57039
    14 attn2     to_v 1.59554 1.41746 0.52922 1.47009
    11 attn2     to_v 0.87900 1.32659 0.28900 1.36327
    15 attn2     to_v 0.93707 1.36423 0.37873 1.33075
    13 attn2     to_v 1.08641 1.10091 0.29018 1.30314
    10 attn2     to_v 0.71114 1.27856 0.29488 1.26658
    16 attn2     to_v 1.05718 0.82086 0.24054 1.17216
    22 attn2     to_v 0.57566 1.23846 0.36100 1.16208
    21 attn2     to_v 0.97954 1.16162 0.51275 1.06865
    16 attn2     to_k 0.88030 0.64951 0.13665 1.02006
    20 attn2 to_out.0 1.47704 1.81567 0.83171 1.00861
     8 attn2     to_v 0.72002 0.94666 0.33317 0.98000
    29 attn2     to_v 1.08420 1.22630 0.65237 0.97189
    28 attn2 to_out.0 0.85651 1.24217 0.64436 0.95157

```
````

## Astra, reply 4

```python
import numpy as np, pandas as pd
from scipy.linalg import eigh
groups={}
for p in ["x","y"]:
    for attn in ["attn1","attn2"]:
        for proj in ["to_k","to_v"]:
            aa=np.concatenate([W[f"{p}/transformer.blocks.{i}.{attn}.{proj}.lora_A.weight"] for i in range(30)],axis=0).astype(np.float64)
            cc=aa.T@aa
            vals, vecs=eigh(cc,subset_by_index=[1536-16,1535],check_finite=False)
            groups[p,attn,proj]=(vals[::-1],vecs[:,::-1])
            print(p,attn,proj,"top eigenvalues",np.round(vals[::-1][:8],5).tolist())
def overlaps(g,h):
    v=groups[g][1]; w=groups[h][1]
    return {r:round(float(np.sum((v[:,:r].T@w[:,:r])**2)/r),5) for r in [1,2,4,8,16]}
for attn in ["attn1","attn2"]:
    print(attn,"X k vs Y k",overlaps(("x",attn,"to_k"),("y",attn,"to_k")))
    print(attn,"X v vs Y v",overlaps(("x",attn,"to_v"),("y",attn,"to_v")))
    print(attn,"X k vs X v",overlaps(("x",attn,"to_k"),("x",attn,"to_v")))
    print(attn,"Y k vs Y v",overlaps(("y",attn,"to_k"),("y",attn,"to_v")))
    print(attn,"X k vs Y v",overlaps(("x",attn,"to_k"),("y",attn,"to_v")))
    print(attn,"Y k vs X v",overlaps(("y",attn,"to_k"),("x",attn,"to_v")))
df=pd.read_csv("/work/scratch/stats.csv")
df["Ex"]=df.U_x**2; df["Ey"]=df.U_y**2
df["D2"]=df.Ex+df.Ey-2*df.U_x*df.U_y*df.Ucos
gg=df.groupby(["attn","proj"])[["Ex","Ey","D2"]].sum()
for col in ["Ex","Ey","D2"]: gg[col+"_percent"]=100*gg[col]/gg[col].sum()
print(gg.round(4).to_string())
print("Global BA distance:",np.sqrt(df.D2.sum()))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
x attn1 to_k top eigenvalues [2.73912, 1.52573, 1.15474, 1.13552, 1.0239, 0.9882, 0.93363, 0.91877]
x attn1 to_v top eigenvalues [1.97467, 1.80735, 1.38298, 1.3028, 1.13203, 1.05922, 1.02243, 0.95318]
x attn2 to_k top eigenvalues [7.17179, 4.24314, 2.8603, 2.41324, 1.15485, 1.04826, 0.89595, 0.8531]
x attn2 to_v top eigenvalues [26.37465, 9.55494, 4.34587, 2.93105, 1.58943, 1.43143, 0.86598, 0.82588]
y attn1 to_k top eigenvalues [3.41439, 2.12326, 1.3876, 1.31971, 1.20971, 1.08106, 1.0036, 0.98914]
y attn1 to_v top eigenvalues [2.28701, 2.01229, 1.4939, 1.42692, 1.19987, 1.17149, 1.10675, 1.04014]
y attn2 to_k top eigenvalues [7.35616, 5.90787, 2.75423, 2.15865, 1.13007, 1.05191, 0.99292, 0.90767]
y attn2 to_v top eigenvalues [36.10513, 12.73744, 5.723, 2.56505, 2.27183, 1.35609, 1.11207, 0.94888]
attn1 X k vs Y k {1: 0.92247, 2: 0.88019, 4: 0.78585, 8: 0.61843, 16: 0.56761}
attn1 X v vs Y v {1: 0.55306, 2: 0.87181, 4: 0.82396, 8: 0.67859, 16: 0.68188}
attn1 X k vs X v {1: 0.14205, 2: 0.0924, 4: 0.07896, 8: 0.06393, 16: 0.04904}
attn1 Y k vs Y v {1: 0.03536, 2: 0.0998, 4: 0.08476, 8: 0.07668, 16: 0.0593}
attn1 X k vs Y v {1: 0.03471, 2: 0.09323, 4: 0.07629, 8: 0.06475, 16: 0.04984}
attn1 Y k vs X v {1: 0.15438, 2: 0.09658, 4: 0.08499, 8: 0.0674, 16: 0.05074}
attn2 X k vs Y k {1: 0.30023, 2: 0.54763, 4: 0.62406, 8: 0.44885, 16: 0.4738}
attn2 X v vs Y v {1: 0.62275, 2: 0.68548, 4: 0.65311, 8: 0.54753, 16: 0.55582}
attn2 X k vs X v {1: 0.64413, 2: 0.68872, 4: 0.75486, 8: 0.44905, 16: 0.23897}
attn2 Y k vs Y v {1: 0.65784, 2: 0.67072, 4: 0.73057, 8: 0.47387, 16: 0.25965}
attn2 X k vs Y v {1: 0.22135, 2: 0.38825, 4: 0.5277, 8: 0.33359, 16: 0.18098}
attn2 Y k vs X v {1: 0.44053, 2: 0.45362, 4: 0.55108, 8: 0.3336, 16: 0.1802}
                     Ex       Ey       D2  Ex_percent  Ey_percent  D2_percent
attn  proj                                                                   
attn1 to_k       5.9633   8.6384   6.3800      8.1407      7.9715      7.7437
      to_out.0   7.7355  10.7578   4.5292     10.5599      9.9273      5.4973
      to_q       7.2596   9.5636   7.0533      9.9102      8.8253      8.5608
      to_v       4.8550   6.1114   3.2347      6.6276      5.6396      3.9260
attn2 to_k       7.7819   9.8542  11.7786     10.6233      9.0935     14.2961
      to_out.0  11.4882  18.9506  11.4136     15.6828     17.4877     13.8532
      to_q       6.5929   9.1648   9.1825      9.0002      8.4573     11.1452
      to_v      21.5770  35.3248  28.8181     29.4553     32.5978     34.9777
Global BA distance: 9.076889264198133

```
````

## Astra, reply 5

Longer: Y  
Factor: approximately 1.3  
Same run: no  
Same videos: no  

Evidence: **These are best guesses, not uniquely recoverable training history.**
- **Longer/factor:** The combined B norm is **9.2548 for X versus 10.4061 for Y**, a squared-norm ratio of **1.264**. Subtracting the expected initialization energy from A gives **192.750 versus 246.445**, ratio **1.279**. Y has larger B norms in **232/240** projections. These support Y having trained longer; approximately **1.3×** assumes comparable optimization and roughly linear growth of update energy with steps. Neither assumption is guaranteed.
- **Same run:** A cosine similarity is **0.9473**, strongly suggesting shared initialization. However, B cosine is only **0.5169**, and the cosine between actual updates \(BA\) is **0.5569**. After removing eight leading joint output directions per projection, mean B cosine falls to **0.0789**. I favor separate training trajectories sharing initialization, rather than successive checkpoints; this is not conclusive.
- **Same videos:** Learned text-input directions differ. Pooling cross-attention A matrices across blocks, top-four-subspace overlap between key and value projections is **0.755 within X** and **0.731 within Y**, but only **0.528–0.551 across adapters**. Here overlap is mean squared principal-angle cosine. This suggests different conditioning distributions, hence my “no” guess—but different captions or sampling of the same videos could also explain it.

Differences: Y makes larger and substantially different updates, not merely a rescaling: combined \(BA\) norms are **8.5588 versus 10.4099**, with distance **9.0769**. Cross-attention accounts for **74.3%** of their squared difference; its value projections alone account for **35.0%**. Cross-attention value-update energy increases from **21.577 to 35.325**, and output-update energy from **11.488 to 18.951**. Thus Y especially strengthens and changes text-conditioning transformations. The weights alone cannot identify particular subjects, styles, or motion changes, or reliably separate spatial from temporal effects.

Confidence: 40%

