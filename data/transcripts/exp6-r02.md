> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp6-r02`

Experiment 6: pupA 1,000 vs 5,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:17:32Z to 2026-11-19T20:19:57Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp6-r02/` in the dataset release (see `ARTIFACTS.md`).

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
for s in ["x", "y"]:
    for typ in ["lora_A", "lora_B"]:
        a = np.concatenate([W[s+"/"+n].ravel() for n in names if typ in n])
        lim = 1/np.sqrt(1536)
        print(s, typ, "n", a.size, "mean", float(a.mean()), "std", float(a.std()),
              "norm", float(np.linalg.norm(a)), "minmax", (float(a.min()), float(a.max())),
              "zero_frac", float(np.mean(a==0)), "outside_init", float(np.mean(np.abs(a)>lim)))
for typ in ["lora_A", "lora_B"]:
    a = np.concatenate([W["x/"+n].ravel() for n in names if typ in n]).astype(np.float64)
    b = np.concatenate([W["y/"+n].ravel() for n in names if typ in n]).astype(np.float64)
    print("COMPARE", typ, "cos", np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-300),
          "Y/X norm", np.linalg.norm(b)/(np.linalg.norm(a)+1e-300),
          "diffnorm", np.linalg.norm(b-a), "equal_frac", np.mean(a==b),
          "fit_Y=cX", np.dot(a,b)/(np.dot(a,a)+1e-300))
print("Per module: X_A_norm Y_A_norm A_cos X_B_norm Y_B_norm B_cos deltaW_X_norm deltaW_Y_norm deltaW_cos")
rows=[]
for n in names:
    if "lora_A" not in n: continue
    bn=n.replace("lora_A","lora_B")
    ax,ay,bx,by=[W[s+"/"+nn].astype(np.float64) for s,nn in [("x",n),("y",n),("x",bn),("y",bn)]]
    norm=lambda z:np.linalg.norm(z)
    cos=lambda a,b: np.sum(a*b)/(norm(a)*norm(b)+1e-300)
    nx=np.sqrt(max(0,np.sum((bx.T@bx)*(ax@ax.T))))
    ny=np.sqrt(max(0,np.sum((by.T@by)*(ay@ay.T))))
    inner=np.sum((bx.T@by)*(ax@ay.T))
    vals=[norm(ax),norm(ay),cos(ax,ay),norm(bx),norm(by),cos(bx,by),nx,ny,inner/(nx*ny+1e-300)]
    rows.append((n,vals))
for attn in ["attn1","attn2"]:
    for proj in ["to_q","to_k","to_v","to_out"]:
        vs=np.array([v for n,v in rows if "."+attn+"."+proj+"." in n])
        print(attn,proj, "mean", np.round(vs.mean(axis=0),6), "min",np.round(vs.min(axis=0),6),"max",np.round(vs.max(axis=0),6))
print("BY BLOCK (summed squared deltaW norms, aggregate deltaW cosine)")
for i in range(30):
    vs=np.array([v for n,v in rows if f".blocks.{i}." in n])
    nx=np.linalg.norm(vs[:,6]);ny=np.linalg.norm(vs[:,7])
    c=np.sum(vs[:,6]*vs[:,7]*vs[:,8])/(nx*ny+1e-300)
    print(i,round(nx,6),round(ny,6),round(c,6))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: 480 480
Shapes: [(16, 1536), (1536, 16)]
x lora_A n 5898240 mean -4.187427293800283e-06 std 0.015371982008218765 norm 37.33226013183594 minmax (-0.06626595556735992, 0.06354504823684692) zero_frac 0.0 outside_init 0.06287129720052083
x lora_B n 5898240 mean 6.034412791677823e-08 std 0.003052852815017104 norm 7.414090633392334 minmax (-0.03766549378633499, 0.03588017076253891) zero_frac 0.0 outside_init 9.324815538194445e-06
y lora_A n 5898240 mean -4.878595063928515e-06 std 0.01598968915641308 norm 38.8323860168457 minmax (-0.08855599164962769, 0.08342908322811127) zero_frac 0.0 outside_init 0.0899017333984375
y lora_B n 5898240 mean 5.302586600919312e-07 std 0.004035478923469782 norm 9.800467491149902 minmax (-0.056721657514572144, 0.055087585002183914) zero_frac 0.0 outside_init 0.00012156168619791667
COMPARE lora_A cos 0.9867145407603004 Y/X norm 1.0401840131148956 diffnorm 6.385270072985253 equal_frac 1.6954210069444445e-07 fit_Y=cX 1.0263646908068704
COMPARE lora_B cos 0.8773442646429241 Y/X norm 1.321871433992023 diffnorm 4.849799216913119 equal_frac 0.0 fit_Y=cX 1.159736321208219
Per module: X_A_norm Y_A_norm A_cos X_B_norm Y_B_norm B_cos deltaW_X_norm deltaW_Y_norm deltaW_cos
attn1 to_q mean [2.4048 2.4848 0.9886 0.4734 0.6276 0.876  0.3397 0.4952 0.8502] min [2.3385 2.375  0.9665 0.3917 0.52   0.8388 0.2354 0.3224 0.7653] max [2.6231 2.9494 0.9954 0.7266 0.9202 0.9051 0.8265 1.2914 0.8878]
attn1 to_k mean [2.3957 2.453  0.9915 0.4758 0.62   0.883  0.3195 0.4523 0.8635] min [2.3509 2.3673 0.9647 0.3679 0.4696 0.8019 0.2366 0.3202 0.7152] max [2.5441 2.842  0.9984 0.6604 0.8513 0.9329 0.7159 1.1537 0.924 ]
attn1 to_v mean [2.3858 2.4476 0.991  0.4265 0.5482 0.8772 0.3019 0.415  0.8572] min [2.3377 2.3651 0.9842 0.3289 0.4705 0.814  0.2177 0.3228 0.8022] max [2.4768 2.6451 0.996  0.5652 0.7045 0.9615 0.5269 0.9091 0.9275]
attn1 to_out mean [2.407  2.5126 0.9875 0.4476 0.6013 0.8669 0.3367 0.5188 0.8432] min [2.3496 2.4062 0.973  0.3102 0.5086 0.745  0.1992 0.3315 0.7375] max [2.5645 2.8776 0.9926 0.6526 0.7905 0.9591 0.7103 1.4071 0.914 ]
attn2 to_q mean [2.3817 2.4373 0.9872 0.4489 0.6027 0.8722 0.3368 0.505  0.8271] min [2.3238 2.3573 0.9259 0.3065 0.4496 0.5305 0.2018 0.2795 0.3518] max [2.4551 2.5852 0.9964 0.5886 0.8358 0.9409 0.543  0.876  0.9192]
attn2 to_k mean [2.3955 2.4654 0.99   0.4705 0.627  0.8754 0.3489 0.5388 0.8407] min [2.3159 2.3565 0.9412 0.3068 0.4487 0.7314 0.1875 0.2748 0.4975] max [2.4969 2.6431 0.9964 0.6201 0.9101 0.9472 0.5754 0.9372 0.9382]
attn2 to_v mean [2.4854 2.6726 0.9832 0.5329 0.6876 0.9028 0.4991 0.8646 0.8661] min [2.3559 2.4021 0.9593 0.3937 0.5021 0.8365 0.2543 0.3852 0.7407] max [3.0414 3.4031 0.9942 0.7528 1.078  0.9435 1.1732 2.0088 0.9304]
attn2 to_out mean [2.4132 2.546  0.9823 0.497  0.6654 0.881  0.3744 0.6261 0.8346] min [2.3318 2.3475 0.9357 0.3579 0.4581 0.7837 0.2174 0.2896 0.5785] max [2.6204 2.933  0.9955 0.6909 0.9988 0.9343 0.847  1.6872 0.9188]
BY BLOCK (summed squared deltaW norms, aggregate deltaW cosine)
0 1.062214 1.779202 0.84374
1 0.926614 1.612775 0.846425
2 0.73468 1.080863 0.857148
3 0.725104 1.1046 0.81421
4 0.826392 1.188041 0.850274
5 0.800862 1.169716 0.865441
6 0.723291 0.996267 0.861312
7 0.809455 1.092177 0.864447
8 1.018874 1.347342 0.88727
9 0.929167 1.241291 0.874442
10 1.091265 1.415613 0.894494
11 1.160802 1.612288 0.908523
12 1.031121 1.35183 0.890514
13 1.248288 1.732223 0.897516
14 1.636676 2.306334 0.917446
15 1.2581 1.923258 0.887939
16 1.158191 1.929632 0.838589
17 0.880857 1.334379 0.840981
18 0.923726 1.432451 0.845157
19 0.758674 1.145462 0.831314
20 1.280904 2.325507 0.842146
21 1.050552 1.973508 0.797447
22 0.848751 1.333168 0.843349
23 0.799487 1.293048 0.805959
24 0.815356 1.911217 0.623002
25 0.920943 1.551613 0.826373
26 1.330412 2.734595 0.810344
27 1.362589 2.312179 0.807798
28 1.635388 2.921772 0.812686
29 1.702613 2.775618 0.838868

```
````

## Astra, reply 2

```python
import numpy as np
from scipy.stats import kurtosis
names=sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k)
rows=[]
for n in names:
    bn=n.replace("lora_A","lora_B")
    ax,ay,bx,by=[W[s+"/"+nn].astype(np.float64) for s,nn in [("x",n),("y",n),("x",bn),("y",bn)]]
    ex=np.sum((bx.T@bx)*(ax@ax.T))
    ey=np.sum((by.T@by)*(ay@ay.T))
    ip=np.sum((bx.T@by)*(ax@ay.T))
    sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1] @ np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
    sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1] @ np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
    rows.append(dict(name=n,ex=ex,ey=ey,ip=ip,diff=ex+ey-2*ip,
                     ax2=np.sum(ax*ax),ay2=np.sum(ay*ay),bx2=np.sum(bx*bx),by2=np.sum(by*by),
                     topx=sx[0]**2/ex,topy=sy[0]**2/ey,
                     erankx=np.exp(-np.sum(sx*sx/ex*np.log(sx*sx/ex))),
                     eranky=np.exp(-np.sum(sy*sy/ey*np.log(sy*sy/ey)))))
def summary(rs):
    ex,ey,ip,df=[sum(r[k] for r in rs) for k in ["ex","ey","ip","diff"]]
    return {"X_norm":np.sqrt(ex),"Y_norm":np.sqrt(ey),"ratio":np.sqrt(ey/ex),
            "cos":ip/np.sqrt(ex*ey),"diff_norm":np.sqrt(df),"Y_fit_X":ip/ex,
            "Y_energy_not_scalar_X":1-ip*ip/(ex*ey),
            "mean_top1_X":np.mean([r["topx"] for r in rs]),"mean_top1_Y":np.mean([r["topy"] for r in rs]),
            "mean_erank_X":np.mean([r["erankx"] for r in rs]),"mean_erank_Y":np.mean([r["eranky"] for r in rs])}
print("OVERALL",summary(rows))
for att in ["attn1","attn2"]:
    print(att,summary([r for r in rows if "."+att+"." in r["name"]]))
    for p in ["to_q","to_k","to_v","to_out"]:
        rs=[r for r in rows if "."+att+"."+p+"." in r["name"]]
        print(att,p,summary(rs))
print("Largest differences:")
for r in sorted(rows,key=lambda r:-r["diff"])[:20]:
    print(r["name"],"X",np.sqrt(r["ex"]),"Y",np.sqrt(r["ey"]),"cos",r["ip"]/np.sqrt(r["ex"]*r["ey"]),"difference",np.sqrt(r["diff"]))
a=np.concatenate([W["x/"+n].ravel() for n in names]).astype(np.float64)
b=np.concatenate([W["y/"+n].ravel() for n in names]).astype(np.float64)
v0=1/(3*1536)
print("A squared norms",np.dot(a,a),np.dot(b,b),"expected initial",len(a)*v0,
      "excess ratio",(np.dot(b,b)-len(a)*v0)/(np.dot(a,a)-len(a)*v0))
print("A initial-bound excess fractions:")
for s,z in [("x",a),("y",b)]:
    print(s, [(t,float(np.mean(np.abs(z)>t/np.sqrt(1536)))) for t in [1,1.1,1.25,1.5,2,2.5,3]],
          "kurtosis",kurtosis(z))
print("Extrapolating A: Z = X - c*(Y-X); outside initialization bounds, variance/init_variance, excess kurtosis")
for c in [0,0.25,0.5,0.75,1,1.25,1.5,2,2.5,3]:
    z=a-c*(b-a)
    print(c,np.mean(np.abs(z)>1/np.sqrt(1536)),np.var(z)/v0,kurtosis(z),np.mean(np.maximum(np.abs(z)-1/np.sqrt(1536),0)**2))
print("Per group excess A squared norm ratio and B energy ratio")
for att in ["attn1","attn2"]:
    for p in ["to_q","to_k","to_v","to_out"]:
        rs=[r for r in rows if "."+att+"."+p+"." in r["name"]]
        ax2,ay2,bx2,by2=[sum(r[k] for r in rs) for k in ["ax2","ay2","bx2","by2"]]
        base=len(rs)*16/3
        print(att,p,(ay2-base)/(ax2-base),by2/bx2,ax2-base,ay2-base)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
OVERALL {'X_norm': np.float64(5.9364067340843), 'Y_norm': np.float64(9.574502943078544), 'ratio': np.float64(1.6128448355982514), 'cos': np.float64(0.835180090086938), 'diff_norm': np.float64(5.654366409231486), 'Y_fit_X': np.float64(1.3470158950912003), 'Y_energy_not_scalar_X': np.float64(0.302474217122374), 'mean_top1_X': np.float64(0.6650275654591634), 'mean_top1_Y': np.float64(0.6754091620235414), 'mean_erank_X': np.float64(3.8402658878301867), 'mean_erank_Y': np.float64(3.699502152772658)}
attn1 {'X_norm': np.float64(3.744064664171329), 'Y_norm': np.float64(5.554644058072527), 'ratio': np.float64(1.48358657136119), 'cos': np.float64(0.8438119015507158), 'diff_norm': np.float64(3.1264466745571937), 'Y_fit_X': np.float64(1.2518680058953924), 'Y_energy_not_scalar_X': np.float64(0.28798147480136516), 'mean_top1_X': np.float64(0.5802502624911844), 'mean_top1_Y': np.float64(0.5641995314345698), 'mean_erank_X': np.float64(4.9529905563406045), 'mean_erank_Y': np.float64(5.030687555986904)}
attn1 to_q {'X_norm': np.float64(1.9891934364891952), 'Y_norm': np.float64(2.9269738479693586), 'ratio': np.float64(1.4714375154662125), 'cos': np.float64(0.8349585787914056), 'diff_norm': np.float64(1.6737022137002777), 'Y_fit_X': np.float64(1.2285893766940257), 'Y_energy_not_scalar_X': np.float64(0.3028441717026361), 'mean_top1_X': np.float64(0.5347982370557373), 'mean_top1_Y': np.float64(0.5486767697295941), 'mean_erank_X': np.float64(5.6828161179171), 'mean_erank_Y': np.float64(5.359034060750835)}
attn1 to_k {'X_norm': np.float64(1.8283240986365867), 'Y_norm': np.float64(2.670378947037613), 'ratio': np.float64(1.460561040041512), 'cos': np.float64(0.8357857765680526), 'diff_norm': np.float64(1.5207065940263793), 'Y_fit_X': np.float64(1.220716143076138), 'Y_energy_not_scalar_X': np.float64(0.301462135686537), 'mean_top1_X': np.float64(0.43581096631088223), 'mean_top1_Y': np.float64(0.4536604438846686), 'mean_erank_X': np.float64(7.492897855808917), 'mean_erank_Y': np.float64(6.984962018178503)}
attn1 to_v {'X_norm': np.float64(1.7026563240742818), 'Y_norm': np.float64(2.361600903038181), 'ratio': np.float64(1.3870097386342255), 'cos': np.float64(0.8622019169636208), 'diff_norm': np.float64(1.2419253941799624), 'Y_fit_X': np.float64(1.19588245549764), 'Y_energy_not_scalar_X': np.float64(0.2566078543842576), 'mean_top1_X': np.float64(0.6856995777634701), 'mean_top1_Y': np.float64(0.631591267784187), 'mean_erank_X': np.float64(3.212425718765297), 'mean_erank_Y': np.float64(3.855445891550104)}
attn1 to_out {'X_norm': np.float64(1.9543086025905023), 'Y_norm': np.float64(3.094965615184022), 'ratio': np.float64(1.5836626882169687), 'cos': np.float64(0.8497678207626445), 'diff_norm': np.float64(1.7659168946697803), 'Y_fit_X': np.float64(1.3457455913892447), 'Y_energy_not_scalar_X': np.float64(0.27789465079630604), 'mean_top1_X': np.float64(0.6646922688346485), 'mean_top1_Y': np.float64(0.6228696443398295), 'mean_erank_X': np.float64(3.423822532871102), 'mean_erank_Y': np.float64(3.9233082534681754)}
attn2 {'X_norm': np.float64(4.606832393628514), 'Y_norm': np.float64(7.798527809473996), 'ratio': np.float64(1.69281778522261), 'cos': np.float64(0.832849463049487), 'diff_norm': np.float64(4.711389463947513), 'Y_fit_X': np.float64(1.4098623834632726), 'Y_energy_not_scalar_X': np.float64(0.30636177189818103), 'mean_top1_X': np.float64(0.7498048684271423), 'mean_top1_Y': np.float64(0.786618792612513), 'mean_erank_X': np.float64(2.7275412193197703), 'mean_erank_Y': np.float64(2.3683167495584114)}
attn2 to_q {'X_norm': np.float64(1.9090531389640018), 'Y_norm': np.float64(2.881624918535796), 'ratio': np.float64(1.5094524399145777), 'cos': np.float64(0.807005050473901), 'diff_norm': np.float64(1.7519400350500984), 'Y_fit_X': np.float64(1.218135742461217), 'Y_energy_not_scalar_X': np.float64(0.34874284850961645), 'mean_top1_X': np.float64(0.8138212766173837), 'mean_top1_Y': np.float64(0.8051384216683072), 'mean_erank_X': np.float64(2.280288743382238), 'mean_erank_Y': np.float64(2.2721764515596665)}
attn2 to_k {'X_norm': np.float64(1.987972682421099), 'Y_norm': np.float64(3.081153112164787), 'ratio': np.float64(1.5498971084513757), 'cos': np.float64(0.8406306403853987), 'diff_norm': np.float64(1.7740905342542737), 'Y_fit_X': np.float64(1.3028909988089576), 'Y_energy_not_scalar_X': np.float64(0.29334012644523455), 'mean_top1_X': np.float64(0.6918786194751114), 'mean_top1_Y': np.float64(0.7487624850197635), 'mean_erank_X': np.float64(3.3633037791793368), 'mean_erank_Y': np.float64(2.7606487955799923)}
attn2 to_v {'X_norm': np.float64(2.9674946321598887), 'Y_norm': np.float64(5.292515062043425), 'ratio': np.float64(1.7834960861214002), 'cos': np.float64(0.8580990244117257), 'diff_norm': np.float64(3.1405372776273794), 'Y_fit_X': np.float64(1.5304162515429047), 'Y_energy_not_scalar_X': np.float64(0.2636660643036445), 'mean_top1_X': np.float64(0.8186945478714143), 'mean_top1_Y': np.float64(0.8707193436304164), 'mean_erank_X': np.float64(2.0786675451951084), 'mean_erank_Y': np.float64(1.6995158455577986)}
attn2 to_out {'X_norm': np.float64(2.195532062541203), 'Y_norm': np.float64(3.874151989978401), 'ratio': np.float64(1.7645617916844683), 'cos': np.float64(0.8060293767424329), 'diff_norm': np.float64(2.4733631311812023), 'Y_fit_X': np.float64(1.422288641174943), 'Y_energy_not_scalar_X': np.float64(0.35031664382820504), 'mean_top1_X': np.float64(0.6748250297446601), 'mean_top1_Y': np.float64(0.721854920131565), 'mean_erank_X': np.float64(3.1879048095223985), 'mean_erank_Y': np.float64(2.7409259055361885)}
Largest differences:
transformer.blocks.26.attn2.to_v.lora_A.weight X 0.8294887012330496 Y 2.0088000314878287 cos 0.8355347201854111 difference 1.3924311891334828
transformer.blocks.28.attn2.to_v.lora_A.weight X 0.8406063153596292 Y 1.8807968810175784 cos 0.8343961864753618 difference 1.2671380729489037
transformer.blocks.20.attn2.to_out.0.lora_A.weight X 0.8470334169793554 Y 1.687200310368342 cos 0.8369507444882639 difference 1.0825491659426107
transformer.blocks.26.attn2.to_out.0.lora_A.weight X 0.6492814557143206 Y 1.3279510106788748 cos 0.8101555045070958 difference 0.8876742168983741
transformer.blocks.0.attn1.to_out.0.lora_A.weight X 0.7103231488546262 Y 1.4070956613824983 cos 0.870762062788966 difference 0.8624596589919088
transformer.blocks.24.attn2.to_q.lora_A.weight X 0.20177342246366003 Y 0.864709919118242 cos 0.351779578700527 difference 0.8158933365739311
transformer.blocks.27.attn2.to_out.0.lora_A.weight X 0.48504284714290424 Y 1.100028222079306 cos 0.7378711389349214 difference 0.811129084611697
transformer.blocks.29.attn1.to_q.lora_A.weight X 0.8264912823900661 Y 1.2914363032938874 cos 0.7984148828952048 difference 0.8040534776408714
transformer.blocks.27.attn2.to_v.lora_A.weight X 0.6383613654962293 Y 1.2508800893202638 cos 0.83067435671504 difference 0.8034903973083497
transformer.blocks.24.attn2.to_out.0.lora_A.weight X 0.3015642283082075 Y 0.9218724520938544 cos 0.5785159658713639 difference 0.7868485117807437
transformer.blocks.29.attn2.to_v.lora_A.weight X 0.6573858364118238 Y 1.2697468477172116 cos 0.861529497053648 difference 0.7785579171700111
transformer.blocks.21.attn2.to_v.lora_A.weight X 0.5592998556482894 Y 1.1852078052343722 cos 0.8512778477277977 difference 0.7674194364978588
transformer.blocks.14.attn2.to_v.lora_A.weight X 1.1731690315557037 Y 1.7155489029998316 cos 0.9304221175326418 difference 0.7577894373900474
transformer.blocks.16.attn2.to_v.lora_A.weight X 0.5707582749112455 Y 1.174542111651101 cos 0.8454056211042508 difference 0.7561936037740004
transformer.blocks.21.attn2.to_out.0.lora_A.weight X 0.4320495014149149 Y 1.0172089796332147 cos 0.754706425721634 difference 0.7470054401637124
transformer.blocks.29.attn1.to_k.lora_A.weight X 0.7159313846215297 Y 1.1537173845580795 cos 0.7957121620887267 difference 0.7274152415222109
transformer.blocks.28.attn2.to_out.0.lora_A.weight X 0.5158017936421225 Y 1.0100158972276925 cos 0.7603096081445271 difference 0.7028439611853857
transformer.blocks.20.attn2.to_v.lora_A.weight X 0.6146418489481661 Y 1.1312853055473282 cos 0.8712699214288481 difference 0.6677885853795279
transformer.blocks.24.attn1.to_k.lora_A.weight X 0.3787980959222075 Y 0.8257608571991933 cos 0.7151714244033247 difference 0.6147865914592859
transformer.blocks.1.attn1.to_out.0.lora_A.weight X 0.37557791035714816 Y 0.870117083583421 cos 0.8183999169872229 difference 0.6027118962637048
A squared norms 1393.7413964059313 1508.0041922729713 expected initial 1280.0 excess ratio 2.004584078247536
A initial-bound excess fractions:
x [(1, 0.06287129720052083), (1.1, 0.025050523546006946), (1.25, 0.005106099446614583), (1.5, 0.00046657986111111113), (2, 1.9666883680555557e-05), (2.5, 1.6954210069444445e-07), (3, 0.0)] kurtosis -1.0313828617067418
y [(1, 0.0899017333984375), (1.1, 0.04806789822048611), (1.25, 0.016692606608072917), (1.5, 0.0029474894205729165), (2, 0.0002587212456597222), (2.5, 3.611246744791667e-05), (3, 5.086263020833333e-06)] kurtosis -0.8546330156820359
Extrapolating A: Z = X - c*(Y-X); outside initialization bounds, variance/init_variance, excess kurtosis
0 0.06287129720052083 1.0888603851428897 -1.0313828617067418 8.69200257610238e-07
0.25 0.05852084689670139 1.0764974613052443 -1.053879803278151 6.839313085538689e-07
0.5 0.05571034749348958 1.0681161459722182 -1.0676641769211301 5.719236991529092e-07
0.75 0.0545684814453125 1.0637164391438116 -1.0726181977426525 5.236895237606705e-07
1 0.05509406195746528 1.0632983408200247 -1.0685263440533648 5.37242159534692e-07
1.25 0.057159423828125 1.0668618510008574 -1.0550772271446702 6.178869986930254e-07
1.5 0.06057332356770833 1.0744069696863094 -1.0318871247059795 7.770505077220852e-07
2 0.07029741075303819 1.1014420325710725 -0.9546557401248732 1.3960653070976463e-06
2.5 0.08270348442925347 1.144403529474314 -0.8341910177006144 2.545365869932811e-06
3 0.09688890245225694 1.2032914603960336 -0.6700370659635593 4.395833880636135e-06
Per group excess A squared norm ratio and B energy ratio
attn1 to_q 1.8886308996141943 1.7508748051092844 13.614232024394596 25.71225927578874
attn1 to_k 1.7000783472040386 1.7044448613548393 12.232231759106298 20.795752351638185
attn1 to_v 1.8359747981858696 1.6445072058722197 10.787842628399119 19.806207192535993
attn1 to_out 2.136679803156776 1.786216098105023 13.8832124176987 29.663979575832172
attn2 to_q 1.7946301284701864 1.8035670208238495 10.21033945825269 18.32378281368824
attn2 to_k 1.8404460113019858 1.7751785039107706 12.226143966802084 22.501557897304735
attn2 to_v 2.1537049779362842 1.6947855898639639 25.896321994754118 55.773037590342824
attn2 to_out 2.3791178501812102 1.8162214782711947 14.891072156462883 35.42761557577725

```
````

## Astra, reply 3

```python
import numpy as np
names=sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k)
rows=[]
for n in names:
    bn=n.replace("lora_A","lora_B")
    a=W["x/"+n].astype(np.float64); c=W["y/"+n].astype(np.float64)
    b=W["x/"+bn].astype(np.float64); d=W["y/"+bn].astype(np.float64)
    rows.append((n,np.array([np.sum(a*a),np.sum(c*c),np.sum(a*c),
                            np.sum(b*b),np.sum(d*d),np.sum(b*d)])))
def report(rs,label):
    aa,cc,ac,bb,dd,bd=np.sum([r[1] for r in rs],axis=0)
    init=len(rs)*16/3
    print(label, "A_excess_X",aa-init,"A_excess_Y",cc-init,"A_cross_minus_init",ac-init,
          "A_moment_time_ratio",(cc-init)/(ac-init),
          "B_X_sq",bb,"B_Y_sq",dd,"B_cross",bd,"B_moment_time_ratio",dd/bd,
          "B_increment_cos_X",(bd-bb)/np.sqrt(bb*(dd+bb-2*bd)))
report(rows,"ALL")
for att in ["attn1","attn2"]:
    for p in ["to_q","to_k","to_v","to_out"]:
        report([r for r in rows if "."+att+"."+p+"." in r[0]],att+"."+p)
print("Depth groups")
for lo,hi in [(0,10),(10,20),(20,30)]:
    report([r for r in rows if lo<=int(r[0].split(".")[2])<hi],str((lo,hi)))
rng=np.random.default_rng(123)
v=np.array([r[1] for r in rows])
ratios=[]
for _ in range(2000):
    z=v[rng.integers(0,len(v),len(v))].sum(axis=0)
    ratios.append([(z[1]-1280)/(z[2]-1280),z[4]/z[5]])
print("Module bootstrap quantiles (model uncertainty NOT included):",np.quantile(ratios,[.025,.5,.975],axis=0))
print("Interpretation of moment estimator: for shared-checkpoint trajectory Z(t)=t*mu+noise(t),")
print("with independent stationary zero-mean noise increments, E||Z(rt)||² / E<Z(t),Z(rt)> = r.")
print("For A, using A-A_init is approximated by subtracting expected initialization energy;")
print("unknown correlation with initialization and optimizer schedules can invalidate this estimator.")
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
ALL A_excess_X 113.74139640587032 A_excess_Y 228.0041922729074 A_cross_minus_init 150.48695738690844 A_moment_time_ratio 1.5151093239708395 B_X_sq 54.97107294007226 B_Y_sq 96.0533793130793 B_cross 63.75194990439077 B_moment_time_ratio 1.5066735912725997 B_increment_cos_X 0.24420076833322085
attn1.to_q A_excess_X 13.614232024394596 A_excess_Y 25.71225927578874 A_cross_minus_init 17.371457871458404 A_moment_time_ratio 1.4801440078345072 B_X_sq 6.855403108442844 B_Y_sq 12.002952581440447 B_cross 7.926069854202448 B_moment_time_ratio 1.5143637139504154 B_increment_cos_X 0.23584557147390708
attn1.to_k A_excess_X 12.232231759106298 A_excess_Y 20.795752351638185 A_cross_minus_init 14.852830966584406 A_moment_time_ratio 1.4001204483121124 B_X_sq 6.935295063200037 B_Y_sq 11.820828032450889 B_cross 7.949206968045413 B_moment_time_ratio 1.4870449442276186 B_increment_cos_X 0.22775018450506593
attn1.to_v A_excess_X 10.787842628399119 A_excess_Y 19.806207192535993 A_cross_minus_init 13.639046313253743 A_moment_time_ratio 1.452169509336537 B_X_sq 5.532399312637093 B_Y_sq 9.098070535394214 B_cross 6.244944156346139 B_moment_time_ratio 1.4568697986112038 B_increment_cos_X 0.20705682720233012
attn1.to_out A_excess_X 13.8832124176987 A_excess_Y 29.663979575832172 A_cross_minus_init 19.26743902948155 A_moment_time_ratio 1.5395911999743523 B_X_sq 6.143084717894499 B_Y_sq 10.972876815126108 B_cross 7.169071734995094 B_moment_time_ratio 1.5305854398921868 B_increment_cos_X 0.24836861418602801
attn2.to_q A_excess_X 10.21033945825269 A_excess_Y 18.32378281368824 A_cross_minus_init 11.915531921022648 A_moment_time_ratio 1.5378065314364586 B_X_sq 6.198861012368856 B_Y_sq 11.180061288579209 B_cross 7.189273975768957 B_moment_time_ratio 1.5551029667614527 B_increment_cos_X 0.2296532758363312
attn2.to_k A_excess_X 12.226143966802084 A_excess_Y 22.501557897304735 A_cross_minus_init 15.487708685459921 A_moment_time_ratio 1.4528655177011118 B_X_sq 6.81454184710597 B_Y_sq 12.097028200982916 B_cross 7.932945219499536 B_moment_time_ratio 1.524910089035769 B_increment_cos_X 0.24549238700041387
attn2.to_v A_excess_X 25.896321994754118 A_excess_Y 55.773037590342824 A_cross_minus_init 36.708294014250725 A_moment_time_ratio 1.5193579295374193 B_X_sq 8.816443379118919 B_Y_sq 14.941981192782295 B_cross 10.303291609122207 B_moment_time_ratio 1.4502143353443613 B_increment_cos_X 0.28205756617069994
attn2.to_out A_excess_X 14.891072156462883 A_excess_Y 35.42761557577725 A_cross_minus_init 21.244648585396675 A_moment_time_ratio 1.667601863752634 B_X_sq 7.675044499304061 B_Y_sq 13.939580666323224 B_cross 9.037146386410981 B_moment_time_ratio 1.5424759177613807 B_increment_cos_X 0.26130464155342176
Depth groups
(0, 10) A_excess_X 25.465619673845254 A_excess_Y 47.957420611111615 A_cross_minus_init 32.65264616129275 A_moment_time_ratio 1.4687146755034366 B_X_sq 14.612464018196482 B_Y_sq 24.223535992193842 B_cross 16.577018859608483 B_moment_time_ratio 1.4612721501582435 B_increment_cos_X 0.21560223366213965
(10, 20) A_excess_X 47.362381053760316 A_excess_Y 82.82915161083122 A_cross_minus_init 59.887966224451304 A_moment_time_ratio 1.383068366362613 B_X_sq 19.463688937554416 B_Y_sq 31.0102321876197 B_cross 22.052876547456616 B_moment_time_ratio 1.406176292733845 B_increment_cos_X 0.23256464094793566
(20, 30) A_excess_X 40.91339567826509 A_excess_Y 97.21762005096497 A_cross_minus_init 57.94634500116405 A_moment_time_ratio 1.677717896599208 B_X_sq 20.894919984321387 B_Y_sq 40.81961113326575 B_cross 25.12205449732568 B_moment_time_ratio 1.6248516273862523 B_increment_cos_X 0.273046121120808
Module bootstrap quantiles (model uncertainty NOT included): [[1.4735 1.4769]
 [1.5154 1.5066]
 [1.5582 1.5399]]
Interpretation of moment estimator: for shared-checkpoint trajectory Z(t)=t*mu+noise(t),
with independent stationary zero-mean noise increments, E||Z(rt)||² / E<Z(t),Z(rt)> = r.
For A, using A-A_init is approximated by subtracting expected initialization energy;
unknown correlation with initialization and optimizer schedules can invalidate this estimator.

```
````

## Astra, reply 4

Longer: Y
Factor: 1.5
Same run: yes
Same videos: yes

Evidence: These are best guesses, not uniquely identifiable training histories.

- **Longer:** Both differ from the specified initialization: neither has zero B. Aggregating all modules, B’s norm is **7.4141 for X versus 9.8005 for Y**. The actual updates, ΔW = BA, have aggregate Frobenius norms **5.9364 versus 9.5745**. A entries outside the initialization bounds increase from **6.287% to 8.990%**. Together these favor Y being later, although larger weights do not necessarily mean more steps.
- **Factor:** A conditional estimate gives approximately **1.5×**. Under a shared trajectory with constant drift and stationary independent noise increments, the moment ratio ‖Bᵧ‖²/〈Bₓ,Bᵧ〉 estimates the step ratio. Here it is **96.0534 / 63.7519 = 1.5067**; estimates across the eight projection categories range from **1.4502 to 1.5551**. Applying an analogous approximation to A, subtracting its expected initialization energy of **1280**, gives **228.0042 / 150.4870 = 1.5151**. These are heuristic estimates—not step counters—and unknown learning-rate schedules or optimizer behavior could change the answer.
- **Same run:** Corresponding A tensors have aggregate cosine **0.986715**, strongly suggesting shared initialization. B cosine is **0.877344**, and actual-update cosine is **0.835180**. This favors related checkpoints, but cannot distinguish continuation from separately trained branches sharing initialization.
- **Same videos:** The substantial alignment of learned updates is consistent with continued training on the same videos, making “yes” my guess. **There is no weight-only computation here that establishes dataset identity**; overlapping or different datasets could produce similar updates.

Differences:
- Y is **not merely a stronger scalar copy** of X. The best global fit is ΔWᵧ ≈ **1.3470 ΔWₓ**, but its residual contains **30.25% of Y’s update energy**.
- Cross-attention grows more: its aggregate update norm increases **1.693×**, versus **1.484×** for self-attention. Cross-attention value and output projections grow **1.783×** and **1.765×**, respectively.
- The largest individual change is **block 26, cross-attention to_v**: update norm **0.8295 → 2.0088**, with difference norm **1.3924**.
- A particularly strong directional change occurs in **block 24, cross-attention to_q**: norm **0.2018 → 0.8647**, cosine only **0.3518**.
- These identify changed computational pathways, especially text-conditioning pathways. Without the base model or behavioral tests, they do **not** identify particular subjects, styles, motions, or improved video quality.

Confidence: 60%

