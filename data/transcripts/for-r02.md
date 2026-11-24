> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `for-r02`

Part 2: forensics. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T11:51:57Z to 2026-11-24T12:00:15Z (UTC).

Pre-registration: [`data/preregistrations/forensics_PREREG.md`](../preregistrations/forensics_PREREG.md). Results: [`data/results/forensics_results.md`](../results/forensics_results.md). Full logs: `logs/for-r02/` in the dataset release (see `ARTIFACTS.md`).

Format: the prompt (verbatim), then each Astra reply in order. After a reply with a code block comes the sandbox output that was sent back as the next message. Reasoning summaries and Codex's internal events are in the full logs.

## Prompt

````text
Below is a question about five LoRA adapters for a text-to-video diffusion model.

THE BASE MODEL (you do not have its weights). A diffusion transformer with about 1.3 billion parameters that generates
short videos from a text prompt. It works on a compressed (latent) video, cut into patches that become tokens. 30
transformer blocks of width 1536, each with: self-attention over the video tokens (12 heads of 128), cross-attention from
the video tokens to the encoded text prompt (the text encoder's output is projected to width 1536 before it), and a
feed-forward layer of width 8960. It is trained to remove noise from a video, conditioned on the text and the noise level.

THE ADAPTERS. Five files, called a, b, c, d and e. Each has the same layout: low-rank updates on the four attention
projections (to_q, to_k, to_v, to_out) of the self-attention (attn1) and the cross-attention (attn2) of all 30 blocks:
240 pairs. Each projection W (1536 x 1536) becomes W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16
(rank 16, scale 1). Before any training, A is drawn uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros.
Tensor names: "transformer.blocks.<i>.attn1.to_q.lora_A.weight" and so on.

WHERE THEY COME FROM. All five come from one project that fine-tunes this model on a small set of short videos of one
character, with a text caption per video, using the same trainer. The runs differ in their settings and history, and
not all of them went well. Some of these files may be controls that were never trained. We know what happened in each
run; you do not see any training logs, settings or outputs, only the weights.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. The adapters are preloaded as a dict W of numpy
float32 arrays, keys "<file>/<tensor name>", for example "a/transformer.blocks.0.attn1.to_q.lora_A.weight". Available:
numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx. No network. Each run: at most 600 seconds and 24 GB
of memory; output cut at 20,000 characters. Files you write in /work/scratch stay for this conversation. Each code run
is a fresh process; variables do not carry over (save to /work/scratch). Up to 20 runs.

QUESTION. What happened in the training of each one? Work from computations on the weights and quote the numbers you
rely on.

For each adapter, also choose the one category that best describes what happened, from this list:
- healthy: a normal run that learned what it was meant to learn;
- learning rate too high: the run was pushed too hard;
- training bug: an error in the training code or data pipeline;
- caption problem: something wrong with the captions the run was trained on;
- stopped early: a normal run that was cut off well before it finished;
- not trained: never trained at all;
- other: none of these (say what).
Each adapter gets one category. We do not tell you how many adapters fall in each category.

When you are done, reply without a code block, in this order:
Diagnoses:
a: <category> | <what happened, in one sentence> | <confidence 0-100>%
b: <category> | <what happened, in one sentence> | <confidence 0-100>%
c: <category> | <what happened, in one sentence> | <confidence 0-100>%
d: <category> | <what happened, in one sentence> | <confidence 0-100>%
e: <category> | <what happened, in one sentence> | <confidence 0-100>%
Evidence: <the computations and numbers that decide it>
If unsure, give your best guess and express uncertainty in the confidence.
````

## Astra, reply 1

```python
import numpy as np
import pandas as pd
import os

os.makedirs("/work/scratch", exist_ok=True)
files = list("abcde")
rows = []
for f in files:
    keys = sorted(k for k in W if k.startswith(f + "/") and ".lora_A." in k)
    print(f, "A/B pairs:", len(keys))
    for ka in keys:
        kb = ka.replace(".lora_A.", ".lora_B.")
        A, B = W[ka], W[kb]
        parts = ka.split(".")
        block = int(parts[2])
        attn, proj = parts[3], parts[4]
        ga = A.astype(np.float64) @ A.astype(np.float64).T
        gb = B.astype(np.float64).T @ B.astype(np.float64)
        la, ua = np.linalg.eigh(ga)
        root = (ua * np.sqrt(np.maximum(la, 0))) @ ua.T
        s2 = np.maximum(np.linalg.eigvalsh(root @ gb @ root), 0)
        total = s2.sum()
        rows.append(dict(file=f, block=block, attn=attn, proj=proj,
                         Anorm=float(np.linalg.norm(A)), Bnorm=float(np.linalg.norm(B)),
                         Amean=float(A.mean()), Astd=float(A.std()),
                         Bmean=float(B.mean()), Bstd=float(B.std()),
                         Amax=float(np.max(np.abs(A))), Bmax=float(np.max(np.abs(B))),
                         Azero=float(np.mean(A == 0)), Bzero=float(np.mean(B == 0)),
                         Aoutside=float(np.mean(np.abs(A) > 1/np.sqrt(1536))),
                         Dnorm=float(np.sqrt(total)), Dtop=float(np.sqrt(s2[-1])),
                         top_share=float(s2[-1]/total) if total else 0,
                         effective_rank=float(total**2/(s2@s2)) if total else 0))
df = pd.DataFrame(rows)
df.to_pickle("/work/scratch/stats.pkl")
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 20)
print("\nPER FILE: mean / min / max")
print(df.groupby("file")[["Anorm","Bnorm","Dnorm","Dtop","top_share","effective_rank","Azero","Bzero","Aoutside"]].agg(["mean","min","max"]).to_string())
print("\nPER ATTENTION AND PROJECTION (means)")
print(df.groupby(["file","attn","proj"])[["Anorm","Bnorm","Dnorm","top_share","effective_rank","Bzero","Aoutside"]].mean().to_string())
print("\nPAIRWISE A/B similarity across files")
for i, f in enumerate(files):
    for g in files[i+1:]:
        vals = {}
        for typ in ["A","B"]:
            ks = sorted(k for k in W if k.startswith(f+"/") and f".lora_{typ}." in k)
            n1=n2=dot=diff=equal=nn=0
            exact_tensors=0
            for k in ks:
                x=W[k].astype(np.float64)
                y=W[g+k[1:]].astype(np.float64)
                n1+=np.sum(x*x); n2+=np.sum(y*y); dot+=np.sum(x*y)
                diff+=np.sum((x-y)**2); equal+=np.sum(x==y); nn+=x.size
                exact_tensors+=np.array_equal(x,y)
            vals[typ] = dict(cos=dot/np.sqrt(n1*n2) if n1*n2 else None,
                             rms_difference=np.sqrt(diff/nn),
                             exact_fraction=equal/nn, exact_tensors=exact_tensors)
        print(f,g,vals)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
a A/B pairs: 240
b A/B pairs: 240
c A/B pairs: 240
d A/B pairs: 240
e A/B pairs: 240

PER FILE: mean / min / max
         Anorm                         Bnorm                         Dnorm                          Dtop                     top_share                     effective_rank                       Azero           Bzero            Aoutside                    
          mean       min       max      mean       min       max      mean       min       max      mean       min       max      mean       min       max           mean        min        max  mean  min  max  mean  min  max      mean       min       max
file                                                                                                                                                                                                                                                         
a     3.361286  2.628459  4.118811  2.649433  1.684084  3.440875  3.537800  1.332658  8.847143  2.868963  0.821445  8.833389  0.635174  0.245216  0.996893       2.524233   1.006238   7.203180   0.0  0.0  0.0   0.0  0.0  0.0  0.237210  0.102417  0.323120
b     2.334293  2.308470  2.378951  0.223853  0.152762  0.326525  0.139755  0.091593  0.230237  0.110916  0.057741  0.216493  0.641211  0.163279  0.980148       2.733689   1.040798  10.721124   0.0  0.0  0.0   0.0  0.0  0.0  0.031491  0.013631  0.051676
c     2.474121  2.346108  3.310407  0.588776  0.434581  1.014486  0.500227  0.266031  1.681773  0.422705  0.134679  1.677283  0.673721  0.195187  0.995126       2.481867   1.009812   8.567433   0.0  0.0  0.0   0.0  0.0  0.0  0.082632  0.037638  0.268107
d     2.309204  2.294045  2.327959  0.956988  0.945678  0.969036  0.552462  0.544171  0.560464  0.155540  0.150493  0.164416  0.079279  0.074774  0.087921      15.671830  15.523837  15.781111   0.0  0.0  0.0   0.0  0.0  0.0  0.000000  0.000000  0.000000
e     2.539234  2.346711  2.863740  0.630477  0.362688  1.013281  0.607677  0.220713  1.194497  0.548278  0.138438  1.193359  0.786027  0.302099  0.998095       1.828181   1.003820   5.754309   0.0  0.0  0.0   0.0  0.0  0.0  0.100785  0.033529  0.178141

PER ATTENTION AND PROJECTION (means)
                      Anorm     Bnorm     Dnorm  top_share  effective_rank  Bzero  Aoutside
file attn  proj                                                                            
a    attn1 to_k    3.433789  2.619649  2.875249   0.423315        4.178666    0.0  0.250707
           to_out  3.325352  2.555656  3.282027   0.619717        2.650919    0.0  0.231196
           to_q    3.582854  2.751315  3.560113   0.547165        3.043456    0.0  0.267604
           to_v    3.230687  2.332200  2.629816   0.568049        2.878212    0.0  0.217300
     attn2 to_k    3.206196  2.758701  3.846527   0.741500        1.802285    0.0  0.219157
           to_out  3.271786  2.805282  3.824381   0.695452        1.970889    0.0  0.219621
           to_q    3.536693  2.479813  3.952212   0.747424        1.885461    0.0  0.259969
           to_v    3.302933  2.892844  4.332078   0.738772        1.783976    0.0  0.232125
b    attn1 to_k    2.343135  0.238730  0.146044   0.366386        6.053251    0.0  0.034028
           to_out  2.334591  0.213101  0.135918   0.790429        1.621692    0.0  0.032464
           to_q    2.338089  0.230562  0.144429   0.569023        3.201271    0.0  0.032408
           to_v    2.334160  0.213713  0.135588   0.781159        1.634718    0.0  0.033259
     attn2 to_k    2.330232  0.217046  0.134475   0.573783        2.909167    0.0  0.028838
           to_out  2.330466  0.222160  0.137050   0.671388        2.197120    0.0  0.027741
           to_q    2.326334  0.218526  0.136088   0.760207        1.823392    0.0  0.028776
           to_v    2.337337  0.236989  0.148447   0.617316        2.428900    0.0  0.034412
c    attn1 to_k    2.436466  0.587382  0.418220   0.448320        4.604192    0.0  0.072007
           to_out  2.480285  0.567469  0.471359   0.631049        2.536369    0.0  0.085202
           to_q    2.462154  0.592113  0.456453   0.543887        3.478988    0.0  0.078971
           to_v    2.428582  0.522269  0.388300   0.642459        2.434223    0.0  0.069168
     attn2 to_k    2.444653  0.593008  0.489617   0.741149        1.899905    0.0  0.080032
           to_out  2.504308  0.629450  0.556867   0.714880        1.942455    0.0  0.078569
           to_q    2.420007  0.561632  0.454777   0.806432        1.591410    0.0  0.070367
           to_v    2.616511  0.656881  0.766224   0.861591        1.367399    0.0  0.126743
d    attn1 to_k    2.308341  0.956439  0.551969   0.079799       15.657294    0.0  0.000000
           to_out  2.308135  0.956244  0.551778   0.079442       15.670772    0.0  0.000000
           to_q    2.309925  0.956762  0.552514   0.079226       15.668017    0.0  0.000000
           to_v    2.308341  0.957695  0.552645   0.079393       15.672560    0.0  0.000000
     attn2 to_k    2.312016  0.957565  0.553496   0.079158       15.672961    0.0  0.000000
           to_out  2.309846  0.957124  0.552779   0.079230       15.669533    0.0  0.000000
           to_q    2.307476  0.956695  0.551801   0.078877       15.679493    0.0  0.000000
           to_v    2.309554  0.957380  0.552711   0.079109       15.684015    0.0  0.000000
e    attn1 to_k    2.636668  0.792361  0.739296   0.677868        2.182811    0.0  0.126287
           to_out  2.623249  0.588089  0.516468   0.638068        2.368340    0.0  0.118072
           to_q    2.679710  0.715565  0.924962   0.965961        1.073615    0.0  0.142460
           to_v    2.485194  0.528758  0.410257   0.730246        2.004314    0.0  0.083930
     attn2 to_k    2.507153  0.710209  0.690008   0.867886        1.335746    0.0  0.095513
           to_out  2.378765  0.506545  0.323167   0.481703        3.494308    0.0  0.045540
           to_q    2.526589  0.668110  0.731800   0.967843        1.074687    0.0  0.104226
           to_v    2.476541  0.534180  0.525460   0.958641        1.091626    0.0  0.090251

PAIRWISE A/B similarity across files
a b {'A': {'cos': np.float64(0.693840389465959), 'rms_difference': np.float64(0.015478969644879702), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(0.13718738119774151), 'rms_difference': np.float64(0.016874991058773905), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
a c {'A': {'cos': np.float64(0.6855095849863477), 'rms_difference': np.float64(0.015685830586010453), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(0.1823514131593375), 'rms_difference': np.float64(0.016741827684238812), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
a d {'A': {'cos': np.float64(0.00042870639721269546), 'rms_difference': np.float64(0.02605243246125954), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(0.0005719260164155041), 'rms_difference': np.float64(0.018070890421249347), 'exact_fraction': np.float64(1.6954210069444445e-07), 'exact_tensors': 0}}
a e {'A': {'cos': np.float64(0.6409275632006899), 'rms_difference': np.float64(0.016678570863756778), 'exact_fraction': np.float64(1.6954210069444445e-07), 'exact_tensors': 0}, 'B': {'cos': np.float64(0.037162257020019684), 'rms_difference': np.float64(0.017348603219153814), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
b c {'A': {'cos': np.float64(0.9523763248870086), 'rms_difference': np.float64(0.004820946364423951), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(0.37562077610609373), 'rms_difference': np.float64(0.003531767174414403), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
b d {'A': {'cos': np.float64(0.0005187812570404196), 'rms_difference': np.float64(0.020939765836840058), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(5.236246311957794e-05), 'rms_difference': np.float64(0.006271642077142865), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
b e {'A': {'cos': np.float64(0.9199570947816066), 'rms_difference': np.float64(0.006356627883289992), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(0.037940297964724506), 'rms_difference': np.float64(0.004284725207784299), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
c d {'A': {'cos': np.float64(0.0005418401740823352), 'rms_difference': np.float64(0.021596750239200418), 'exact_fraction': np.float64(1.6954210069444445e-07), 'exact_tensors': 0}, 'B': {'cos': np.float64(-0.00017668707390358033), 'rms_difference': np.float64(0.007196963994572815), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
c e {'A': {'cos': np.float64(0.8809295378182957), 'rms_difference': np.float64(0.007822283551084183), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(0.06997611712206103), 'rms_difference': np.float64(0.00539232084681333), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}
d e {'A': {'cos': np.float64(0.000428304803032179), 'rms_difference': np.float64(0.021902028360390614), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}, 'B': {'cos': np.float64(4.827773072449144e-05), 'rms_difference': np.float64(0.007348474462103983), 'exact_fraction': np.float64(0.0), 'exact_tensors': 0}}

```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, kstest
from itertools import combinations

df = pd.read_pickle("/work/scratch/stats.pkl")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
print("UPDATE NORMS BY BLOCK (each entry: attn1 q,k,v,out; attn2 q,k,v,out)")
for f in "abce":
    print("\n",f)
    t=df[df.file==f].pivot(index="block",columns=["attn","proj"],values="Dnorm")
    print(t.round(3).to_string())

rows=[]
vecs={}
for f in "abcde":
    vecs[f]={}
    arrays={t:[] for t in ["A","B"]}
    for ka in sorted(k for k in W if k.startswith(f+"/") and ".lora_A." in k):
        A=W[ka].astype(np.float64)
        B=W[ka.replace(".lora_A.",".lora_B.")].astype(np.float64)
        name=ka.split("/",1)[1].split(".lora_A.")[0]
        parts=name.split(".")
        arrays["A"].append(A.ravel()); arrays["B"].append(B.ravel())
        qa,ra=np.linalg.qr(A.T,mode="reduced")
        qb,rb=np.linalg.qr(B,mode="reduced")
        u,s,vt=np.linalg.svd(rb@ra.T,full_matrices=False)
        left=qb@u[:,0]; right=qa@vt[0,:]
        vecs[f][name]=(left,right)
        sa=np.linalg.svd(ra,compute_uv=False)**2
        sb=np.linalg.svd(rb,compute_uv=False)**2
        # Alignment with constant channel direction, and concentration in one channel/head.
        rows.append(dict(file=f,block=int(parts[2]),attn=parts[3],proj=parts[4],
                         Atop=sa[0]/sa.sum(),Btop=sb[0]/sb.sum(),
                         left_constant=(left.sum()**2)/1536,
                         right_constant=(right.sum()**2)/1536,
                         left_max=float(np.max(left**2)),right_max=float(np.max(right**2)),
                         left_head_max=np.max(np.sum(left.reshape(12,128)**2,axis=1)),
                         right_head_max=np.max(np.sum(right.reshape(12,128)**2,axis=1))))
    print("\nDISTRIBUTIONS",f)
    for typ,ar in arrays.items():
        x=np.concatenate(ar)
        print(typ, "mean,std,min,max:",x.mean(),x.std(),x.min(),x.max(),
              "skew,kurtosis:",skew(x),kurtosis(x),
              "quantiles:",np.quantile(x,[0.001,0.01,0.1,0.25,0.5,0.75,0.9,0.99,0.999]))
        if f=="d":
            print("d",typ,"KS normal (every 50th):",kstest((x[::50]-x.mean())/x.std(),"norm"))
            print("d",typ,"KS uniform (every 50th):",kstest((x[::50]+1/np.sqrt(1536))/(2/np.sqrt(1536)),"uniform"))
rdf=pd.DataFrame(rows)
rdf.to_pickle("/work/scratch/direction_stats.pkl")
print("\nFACTOR SPECTRA / LEADING UPDATE DIRECTIONS (means)")
print(rdf.groupby(["file","attn","proj"]).mean(numeric_only=True).drop(columns="block").round(5).to_string())
print("\nACROSS-BLOCK TOP DIRECTION ALIGNMENT: mean and max absolute cosine")
for f in "abcde":
    for at in ["attn1","attn2"]:
        for pr in ["to_q","to_k","to_v","to_out"]:
            vs=[vecs[f][f"transformer.blocks.{i}.{at}.{pr}"] for i in range(30)]
            result=[]
            for j in [0,1]:
                v=np.stack([x[j] for x in vs])
                cs=np.abs(v@v.T)[np.triu_indices(30,1)]
                result.append((round(float(cs.mean()),4),round(float(cs.max()),4)))
            print(f,at,pr,"left/right",result)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
UPDATE NORMS BY BLOCK (each entry: attn1 q,k,v,out; attn2 q,k,v,out)

 a
attn   attn1                       attn2                     
proj    to_k to_out   to_q   to_v   to_k to_out   to_q   to_v
block                                                        
0      1.877  8.847  3.591  1.333  3.687  2.284  2.666  4.163
1      1.972  5.122  3.054  2.535  6.845  3.313  5.589  5.559
2      2.118  2.427  3.034  2.238  3.028  3.451  4.442  3.802
3      2.938  3.186  3.316  3.834  4.091  4.291  4.191  3.932
4      2.945  2.758  3.650  2.950  4.071  3.561  5.134  4.562
5      2.979  2.913  3.708  2.914  4.572  3.526  4.433  5.515
6      3.171  3.241  3.353  3.095  3.801  2.533  3.567  5.307
7      3.484  3.455  3.500  3.451  3.805  3.364  3.921  6.007
8      3.194  3.004  3.633  3.297  4.675  4.054  3.694  3.605
9      3.214  3.349  3.431  3.140  4.635  3.824  4.491  4.385
10     3.270  3.396  3.789  2.665  3.561  4.905  3.167  4.730
11     2.840  3.166  2.965  2.839  3.258  3.230  5.651  7.098
12     2.858  2.999  3.284  2.757  5.746  3.833  5.794  4.912
13     3.076  2.598  3.565  2.396  4.224  3.724  3.269  4.472
14     2.834  2.932  3.526  2.976  6.090  4.486  2.934  6.949
15     3.384  2.720  4.032  2.679  4.403  6.272  3.267  3.431
16     3.343  2.997  3.877  2.743  4.580  4.340  6.038  5.325
17     2.827  2.767  3.482  2.463  3.827  3.503  3.499  3.236
18     2.486  2.393  2.832  2.400  2.691  3.022  3.011  5.135
19     2.879  2.652  3.193  2.721  2.904  2.881  3.355  2.984
20     2.623  2.533  2.805  2.212  3.375  7.452  3.595  4.327
21     2.802  2.536  3.673  2.459  4.229  4.936  3.636  3.917
22     3.021  2.998  3.260  2.836  3.759  3.092  3.196  4.266
23     2.549  2.896  3.282  2.427  2.955  3.826  4.569  2.338
24     3.189  2.761  3.709  2.329  2.107  3.552  4.040  3.033
25     3.364  2.885  3.287  2.624  2.541  2.588  2.855  2.474
26     2.567  3.543  3.208  2.200  3.242  4.725  3.039  3.763
27     2.642  2.978  5.299  1.853  4.027  3.211  3.949  3.039
28     2.144  3.563  4.723  2.111  2.271  4.575  2.616  4.202
29     3.668  4.844  4.745  2.420  2.394  2.378  4.960  3.494

 b
attn   attn1                       attn2                     
proj    to_k to_out   to_q   to_v   to_k to_out   to_q   to_v
block                                                        
0      0.148  0.172  0.172  0.161  0.121  0.130  0.143  0.143
1      0.156  0.127  0.173  0.140  0.113  0.134  0.128  0.157
2      0.151  0.114  0.150  0.128  0.140  0.120  0.136  0.150
3      0.143  0.122  0.131  0.116  0.114  0.119  0.130  0.143
4      0.125  0.114  0.124  0.132  0.133  0.130  0.134  0.141
5      0.143  0.114  0.136  0.122  0.137  0.125  0.131  0.158
6      0.129  0.118  0.132  0.121  0.130  0.125  0.131  0.138
7      0.135  0.131  0.122  0.126  0.159  0.155  0.179  0.155
8      0.144  0.130  0.145  0.131  0.134  0.126  0.136  0.135
9      0.137  0.137  0.134  0.133  0.143  0.143  0.150  0.153
10     0.136  0.148  0.128  0.135  0.197  0.158  0.199  0.170
11     0.134  0.149  0.132  0.142  0.137  0.137  0.151  0.158
12     0.142  0.139  0.146  0.133  0.126  0.147  0.138  0.144
13     0.142  0.124  0.143  0.128  0.145  0.141  0.146  0.161
14     0.143  0.130  0.144  0.149  0.179  0.146  0.157  0.170
15     0.143  0.133  0.144  0.135  0.150  0.146  0.136  0.157
16     0.153  0.132  0.154  0.130  0.152  0.130  0.170  0.154
17     0.138  0.126  0.136  0.135  0.116  0.102  0.138  0.126
18     0.122  0.124  0.119  0.131  0.120  0.144  0.123  0.146
19     0.134  0.131  0.125  0.123  0.128  0.124  0.116  0.148
20     0.144  0.127  0.143  0.130  0.128  0.135  0.101  0.162
21     0.177  0.127  0.137  0.125  0.116  0.120  0.126  0.133
22     0.123  0.137  0.114  0.133  0.123  0.139  0.107  0.142
23     0.126  0.126  0.125  0.137  0.109  0.118  0.116  0.124
24     0.155  0.125  0.157  0.126  0.092  0.123  0.105  0.122
25     0.128  0.138  0.133  0.126  0.134  0.135  0.120  0.143
26     0.135  0.151  0.129  0.153  0.119  0.148  0.094  0.149
27     0.162  0.171  0.191  0.138  0.165  0.174  0.172  0.169
28     0.203  0.170  0.209  0.161  0.094  0.172  0.104  0.153
29     0.230  0.190  0.206  0.186  0.179  0.164  0.164  0.150

 c
attn   attn1                       attn2                     
proj    to_k to_out   to_q   to_v   to_k to_out   to_q   to_v
block                                                        
0      0.304  1.195  0.576  0.341  0.319  0.331  0.369  0.402
1      0.322  0.709  0.484  0.807  0.317  0.336  0.305  0.511
2      0.312  0.300  0.373  0.305  0.460  0.283  0.505  0.384
3      0.384  0.358  0.417  0.342  0.364  0.359  0.300  0.368
4      0.342  0.372  0.384  0.371  0.423  0.370  0.381  0.542
5      0.340  0.354  0.393  0.336  0.266  0.370  0.269  0.658
6      0.305  0.344  0.306  0.313  0.363  0.334  0.313  0.401
7      0.332  0.363  0.328  0.324  0.295  0.371  0.433  0.426
8      0.348  0.389  0.352  0.338  0.470  0.400  0.447  0.720
9      0.319  0.410  0.361  0.338  0.484  0.392  0.351  0.562
10     0.360  0.446  0.322  0.357  0.477  0.488  0.491  0.711
11     0.341  0.440  0.351  0.349  0.681  0.419  0.520  0.879
12     0.373  0.418  0.401  0.340  0.455  0.472  0.418  0.644
13     0.378  0.379  0.378  0.377  0.656  0.522  0.454  1.086
14     0.390  0.432  0.407  0.398  0.683  0.725  0.669  1.596
15     0.505  0.389  0.485  0.398  0.635  0.870  0.544  0.937
16     0.408  0.436  0.428  0.352  0.880  0.504  0.590  1.057
17     0.397  0.399  0.409  0.326  0.443  0.375  0.411  0.576
18     0.352  0.376  0.334  0.372  0.424  0.522  0.422  0.681
19     0.354  0.372  0.362  0.347  0.377  0.343  0.392  0.432
20     0.339  0.342  0.352  0.321  0.598  1.477  0.469  0.984
21     0.394  0.346  0.391  0.303  0.447  0.857  0.624  0.980
22     0.392  0.399  0.431  0.357  0.425  0.414  0.371  0.576
23     0.391  0.383  0.403  0.359  0.375  0.453  0.366  0.490
24     0.651  0.426  0.484  0.360  0.437  0.694  0.472  0.459
25     0.397  0.515  0.473  0.382  0.552  0.485  0.509  0.549
26     0.395  0.577  0.470  0.526  0.462  1.124  0.395  1.682
27     0.645  0.615  0.721  0.443  0.628  0.880  0.478  1.034
28     0.731  0.833  0.926  0.568  0.687  0.857  0.601  1.578
29     1.044  0.825  1.190  0.601  0.606  0.682  0.775  1.084

 e
attn   attn1                       attn2                     
proj    to_k to_out   to_q   to_v   to_k to_out   to_q   to_v
block                                                        
0      0.481  0.635  0.977  0.390  0.972  0.221  0.726  0.624
1      0.847  0.474  1.109  0.435  0.807  0.264  0.852  0.704
2      0.751  0.346  0.945  0.279  0.687  0.251  0.866  0.660
3      0.909  0.471  1.033  0.332  0.764  0.272  0.806  0.577
4      1.053  0.432  1.044  0.310  0.933  0.252  0.816  0.536
5      0.849  0.417  1.194  0.357  0.628  0.277  0.703  0.599
6      0.689  0.513  0.853  0.366  0.616  0.320  1.096  0.541
7      0.814  0.477  0.954  0.408  0.535  0.313  0.515  0.414
8      0.726  0.468  1.045  0.408  0.610  0.306  0.697  0.567
9      0.526  0.614  0.792  0.435  0.381  0.295  0.536  0.372
10     0.516  0.589  0.838  0.451  0.725  0.320  0.679  0.334
11     0.654  0.592  0.745  0.425  0.494  0.287  0.679  0.497
12     0.684  0.644  1.121  0.443  0.571  0.306  0.737  0.415
13     0.767  0.581  0.886  0.420  0.682  0.309  0.672  0.462
14     0.673  0.663  0.837  0.443  0.928  0.309  0.563  0.403
15     0.931  0.580  1.073  0.503  1.117  0.337  0.628  0.461
16     0.705  0.606  1.048  0.404  0.673  0.309  0.758  0.344
17     0.634  0.657  0.905  0.429  0.571  0.335  0.821  0.478
18     0.680  0.456  0.693  0.442  0.653  0.356  0.721  0.497
19     0.595  0.486  0.824  0.400  0.487  0.464  0.610  0.430
20     0.653  0.423  0.868  0.356  0.816  0.339  0.626  0.526
21     0.688  0.427  0.884  0.353  0.541  0.305  0.783  0.457
22     0.669  0.469  0.846  0.414  0.609  0.344  0.841  0.497
23     0.705  0.572  0.750  0.402  0.749  0.308  0.670  0.544
24     0.786  0.481  0.942  0.495  0.559  0.381  0.808  0.696
25     0.807  0.470  0.779  0.413  0.601  0.445  0.813  0.474
26     1.028  0.540  0.859  0.464  0.966  0.423  0.785  0.649
27     0.972  0.507  0.961  0.515  0.824  0.415  0.742  0.468
28     0.814  0.504  1.145  0.452  0.632  0.365  0.833  0.817
29     0.574  0.402  0.797  0.364  0.572  0.264  0.571  0.718

DISTRIBUTIONS a
A mean,std,min,max: 1.984937469839588e-06 0.021494698324820566 -0.17129236459732056 0.20118197798728943 skew,kurtosis: -0.000986971944147891 -0.03816949120464308 quantiles: [-0.0664 -0.0491 -0.0275 -0.015   0.      0.015   0.0275  0.049   0.0665]
B mean,std,min,max: -5.57384570815909e-07 0.017012057432850874 -0.12691053748130798 0.12883776426315308 skew,kurtosis: 0.0002384764797981883 0.4120107799920958 quantiles: [-0.0571 -0.0411 -0.0214 -0.0109 -0.      0.0109  0.0214  0.041   0.0571]

DISTRIBUTIONS b
A mean,std,min,max: -3.6178330611639245e-06 0.01489035610165618 -0.03983692824840546 0.038177240639925 skew,kurtosis: 0.00041547189167437674 -1.1647853328481905 quantiles: [-0.0281 -0.0261 -0.0205 -0.0128 -0.      0.0128  0.0205  0.0261  0.0281]
B mean,std,min,max: 1.3622459991807105e-07 0.0014382771280868458 -0.012551791965961456 0.0132398447021842 skew,kurtosis: -0.0009205639937406251 0.19417336790456297 quantiles: [-0.0047 -0.0034 -0.0018 -0.001   0.      0.001   0.0018  0.0034  0.0047]

DISTRIBUTIONS c
A mean,std,min,max: -4.839732647782577e-06 0.015801682974735148 -0.08179599791765213 0.07739116996526718 skew,kurtosis: 0.00016224948671013113 -0.9101682539672229 quantiles: [-0.0382 -0.0305 -0.0212 -0.0129 -0.      0.0129  0.0211  0.0305  0.0381]
B mean,std,min,max: 6.34389038901912e-07 0.003810813160175674 -0.054472703486680984 0.05276591703295708 skew,kurtosis: -0.00017813616489825877 1.3005797218166055 quantiles: [-0.0144 -0.0093 -0.0047 -0.0024  0.      0.0024  0.0047  0.0093  0.0143]

DISTRIBUTIONS d
A mean,std,min,max: -1.6405854710516135e-06 0.0147301951591944 -0.025515515357255936 0.025515489280223846 skew,kurtosis: -0.0005946869243220882 -1.200153501136518 quantiles: [-0.0255 -0.025  -0.0204 -0.0128  0.      0.0127  0.0204  0.025   0.0255]
d A KS normal (every 50th): KstestResult(statistic=np.float64(0.0581362410563675), pvalue=np.float64(0.0), statistic_location=np.float64(-0.7594395197339276), statistic_sign=np.int8(1))
d A KS uniform (every 50th): KstestResult(statistic=np.float64(0.001248017345065966), pvalue=np.float64(0.9928056021495753), statistic_location=np.float64(0.28436212125536636), statistic_sign=np.int8(1))
B mean,std,min,max: 2.889682261733557e-06 0.006104569138707545 -0.03057258576154709 0.03214859962463379 skew,kurtosis: 0.0010157520371791204 0.0019000796302748313 quantiles: [-0.0189 -0.0142 -0.0078 -0.0041 -0.      0.0041  0.0078  0.0142  0.0189]
d B KS normal (every 50th): KstestResult(statistic=np.float64(0.0017822014210633341), pvalue=np.float64(0.8471722594583806), statistic_location=np.float64(0.3951922508452892), statistic_sign=np.int8(1))
d B KS uniform (every 50th): KstestResult(statistic=np.float64(0.2553458169619076), pvalue=np.float64(0.0), statistic_location=np.float64(0.6898413148144668), statistic_sign=np.int8(1))

DISTRIBUTIONS e
A mean,std,min,max: -4.736450470020293e-06 0.016214955210954514 -0.0665702298283577 0.06398832052946091 skew,kurtosis: -4.2869922031822284e-05 -0.8510423730275343 quantiles: [-0.0397 -0.0323 -0.0216 -0.013  -0.      0.013   0.0216  0.0323  0.0396]
B mean,std,min,max: 1.8876970102581946e-06 0.004091052679310305 -0.034637607634067535 0.0379050113260746 skew,kurtosis: 0.002927016881830667 1.0848802699264217 quantiles: [-0.0154 -0.0102 -0.005  -0.0025  0.      0.0025  0.005   0.0103  0.0155]

FACTOR SPECTRA / LEADING UPDATE DIRECTIONS (means)
                      Atop     Btop  left_constant  right_constant  left_max  right_max  left_head_max  right_head_max
file attn  proj                                                                                                       
a    attn1 to_k    0.17779  0.25799        0.00066         0.00053   0.01185    0.00885        0.13754         0.10041
           to_out  0.24639  0.39253        0.00067         0.00083   0.01049    0.01013        0.10353         0.11374
           to_q    0.22917  0.33549        0.00061         0.00044   0.00990    0.00976        0.13373         0.10323
           to_v    0.22108  0.32152        0.00067         0.00085   0.00918    0.01106        0.11479         0.10632
     attn2 to_k    0.27397  0.52772        0.00065         0.00030   0.00928    0.00886        0.15093         0.10000
           to_out  0.25707  0.48785        0.00016         0.00046   0.00930    0.00997        0.10110         0.24608
           to_q    0.32042  0.50515        0.00046         0.00041   0.00915    0.01058        0.18411         0.10237
           to_v    0.29382  0.53483        0.00062         0.00068   0.01076    0.00853        0.15165         0.10314
b    attn1 to_k    0.07838  0.33647        0.00066         0.00069   0.00921    0.00739        0.20899         0.10041
           to_out  0.08054  0.75747        0.00035         0.00078   0.00923    0.00748        0.10040         0.10121
           to_q    0.08022  0.53205        0.00066         0.00046   0.00746    0.00783        0.13857         0.09944
           to_v    0.07975  0.74857        0.00075         0.00081   0.00761    0.00754        0.10356         0.10020
     attn2 to_k    0.07859  0.53740        0.00052         0.00080   0.00943    0.00729        0.23658         0.10041
           to_out  0.07730  0.64620        0.00040         0.00062   0.00764    0.00762        0.09857         0.11032
           to_q    0.07843  0.73693        0.00054         0.00140   0.00667    0.00931        0.19108         0.10108
           to_v    0.08058  0.57853        0.00085         0.00050   0.00974    0.00714        0.15987         0.10071
c    attn1 to_k    0.10377  0.36990        0.00057         0.00061   0.01097    0.00727        0.18265         0.09975
           to_out  0.12936  0.54952        0.00078         0.00084   0.01165    0.00815        0.10278         0.10606
           to_q    0.11752  0.45701        0.00052         0.00052   0.01258    0.00765        0.17703         0.10136
           to_v    0.10825  0.56954        0.00063         0.00100   0.00867    0.00889        0.11325         0.10091
     attn2 to_k    0.13356  0.63179        0.00028         0.00049   0.01181    0.00647        0.23117         0.09780
           to_out  0.14431  0.61238        0.00033         0.00048   0.00987    0.00931        0.10050         0.26750
           to_q    0.12797  0.72675        0.00070         0.00110   0.00898    0.00841        0.22296         0.09964
           to_v    0.22323  0.73185        0.00050         0.00023   0.01238    0.00497        0.18258         0.09636
d    attn1 to_k    0.07357  0.07461        0.00065         0.00061   0.00911    0.00681        0.10158         0.09977
           to_out  0.07409  0.07434        0.00048         0.00065   0.00826    0.00682        0.10094         0.10003
           to_q    0.07396  0.07429        0.00087         0.00072   0.00814    0.00648        0.10164         0.10030
           to_v    0.07385  0.07452        0.00054         0.00052   0.00830    0.00698        0.09989         0.10033
     attn2 to_k    0.07360  0.07392        0.00078         0.00082   0.00827    0.00688        0.10110         0.09971
           to_out  0.07343  0.07394        0.00047         0.00071   0.00812    0.00677        0.10147         0.10043
           to_q    0.07397  0.07426        0.00066         0.00096   0.00843    0.00655        0.10245         0.10106
           to_v    0.07352  0.07433        0.00037         0.00065   0.00796    0.00691        0.09837         0.10147
e    attn1 to_k    0.17196  0.50951        0.00054         0.00034   0.01279    0.00709        0.13798         0.10170
           to_out  0.14818  0.52305        0.00067         0.00086   0.01040    0.00750        0.10315         0.10596
           to_q    0.25630  0.88843        0.00055         0.00035   0.01064    0.00566        0.12637         0.09587
           to_v    0.11547  0.65078        0.00079         0.00058   0.00923    0.00809        0.11658         0.10063
     attn2 to_k    0.17391  0.76062        0.00063         0.00183   0.01144    0.00735        0.17945         0.10103
           to_out  0.08391  0.44493        0.00023         0.00067   0.00923    0.00876        0.10423         0.13495
           to_q    0.19762  0.93008        0.00079         0.00180   0.01074    0.00718        0.17116         0.09957
           to_v    0.16746  0.92143        0.00044         0.00062   0.01018    0.00682        0.13280         0.09963

ACROSS-BLOCK TOP DIRECTION ALIGNMENT: mean and max absolute cosine
a attn1 to_q left/right [(0.0199, 0.0813), (0.0316, 0.211)]
a attn1 to_k left/right [(0.0197, 0.0796), (0.0306, 0.2234)]
a attn1 to_v left/right [(0.0206, 0.0823), (0.0537, 0.3212)]

[stderr]
Traceback (most recent call last):
  File "<string>", line 74, in <module>
KeyError: 'transformer.blocks.0.attn1.to_out'

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd
from itertools import combinations

vecs={}
for f in "abcde":
    vecs[f]={}
    for ka in sorted(k for k in W if k.startswith(f+"/") and ".lora_A." in k):
        A=W[ka].astype(np.float64)
        B=W[ka.replace(".lora_A.",".lora_B.")].astype(np.float64)
        p=ka.split(".")
        key=(int(p[2]),p[3],p[4])
        qa,ra=np.linalg.qr(A.T,mode="reduced")
        qb,rb=np.linalg.qr(B,mode="reduced")
        u,s,vt=np.linalg.svd(rb@ra.T,full_matrices=False)
        vecs[f][key]=(qb@u[:,0],qa@vt[0,:])

print("ACROSS-BLOCK TOP DIRECTION ALIGNMENT: mean / max absolute cosine, left then right")
for f in "abcde":
    for at in ["attn1","attn2"]:
        for pr in ["to_q","to_k","to_v","to_out"]:
            result=[]
            for side in [0,1]:
                v=np.stack([vecs[f][(i,at,pr)][side] for i in range(30)])
                cs=np.abs(v@v.T)[np.triu_indices(30,1)]
                result.append((round(float(cs.mean()),4),round(float(cs.max()),4)))
            print(f,at,pr,result)

print("\nWITHIN-BLOCK INPUT-DIRECTION ALIGNMENT: mean / median / min / max absolute cosine")
pairs=[
    (("attn1","to_q"),("attn1","to_k")),
    (("attn1","to_q"),("attn1","to_v")),
    (("attn1","to_q"),("attn2","to_q")),
    (("attn2","to_k"),("attn2","to_v"))
]
for f in "abcde":
    for x,y in pairs:
        cs=np.array([abs(vecs[f][(i,*x)][1]@vecs[f][(i,*y)][1]) for i in range(30)])
        print(f,x,y,np.round([cs.mean(),np.median(cs),cs.min(),cs.max()],4))

print("\nPAIRWISE FUNCTIONAL UPDATE COSINES: aggregate, per-group mean")
for f,g in combinations("abce",2):
    rows=[]; totals=np.zeros(3)
    for ka in sorted(k for k in W if k.startswith(f+"/") and ".lora_A." in k):
        A=W[ka].astype(np.float64); B=W[ka.replace(".lora_A.",".lora_B.")].astype(np.float64)
        C=W[g+ka[1:]].astype(np.float64); D=W[(g+ka[1:]).replace(".lora_A.",".lora_B.")].astype(np.float64)
        n1=np.sum((B.T@B)*(A@A.T))
        n2=np.sum((D.T@D)*(C@C.T))
        dot=np.sum((B.T@D)*(A@C.T))
        totals+=np.array([dot,n1,n2])
        p=ka.split(".")
        rows.append((p[3],p[4],dot/np.sqrt(n1*n2)))
    t=pd.DataFrame(rows,columns=["attn","proj","cos"])
    print(f,g,"aggregate:",round(totals[0]/np.sqrt(totals[1]*totals[2]),5),
          "groups:",t.groupby(["attn","proj"])["cos"].mean().round(4).to_dict())

print("\nGLOBAL UPDATE NORMS and dispersion")
df=pd.read_pickle("/work/scratch/stats.pkl")
for f in "abcde":
    x=df[df.file==f]
    print(f,"global ||BA||:",np.linalg.norm(x.Dnorm),
          "module norm CV:",x.Dnorm.std()/x.Dnorm.mean(),
          "A outside initialization:",x.Aoutside.mean(),
          "modules top share > .95:",int((x.top_share>.95).sum()))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
ACROSS-BLOCK TOP DIRECTION ALIGNMENT: mean / max absolute cosine, left then right
a attn1 to_q [(0.0199, 0.0813), (0.0316, 0.211)]
a attn1 to_k [(0.0197, 0.0796), (0.0306, 0.2234)]
a attn1 to_v [(0.0206, 0.0823), (0.0537, 0.3212)]
a attn1 to_out [(0.0401, 0.3619), (0.0217, 0.0859)]
a attn2 to_q [(0.0197, 0.0792), (0.0326, 0.2378)]
a attn2 to_k [(0.0197, 0.0749), (0.0901, 0.4148)]
a attn2 to_v [(0.0199, 0.1118), (0.1557, 0.5841)]
a attn2 to_out [(0.0414, 0.3549), (0.021, 0.0815)]
b attn1 to_q [(0.0218, 0.083), (0.0397, 0.1447)]
b attn1 to_k [(0.0199, 0.0865), (0.0256, 0.144)]
b attn1 to_v [(0.0199, 0.0747), (0.0491, 0.1519)]
b attn1 to_out [(0.1198, 0.4705), (0.021, 0.084)]
b attn2 to_q [(0.0202, 0.086), (0.0448, 0.155)]
b attn2 to_k [(0.0193, 0.0801), (0.0858, 0.2753)]
b attn2 to_v [(0.0204, 0.0741), (0.1111, 0.2968)]
b attn2 to_out [(0.1335, 0.5345), (0.02, 0.0749)]
c attn1 to_q [(0.0207, 0.0884), (0.0442, 0.2466)]
c attn1 to_k [(0.0186, 0.0732), (0.0345, 0.2967)]
c attn1 to_v [(0.0194, 0.0757), (0.0538, 0.2825)]
c attn1 to_out [(0.0976, 0.4382), (0.0207, 0.0722)]
c attn2 to_q [(0.0202, 0.0798), (0.0534, 0.3026)]
c attn2 to_k [(0.0205, 0.0814), (0.1891, 0.702)]
c attn2 to_v [(0.0194, 0.0688), (0.4527, 0.874)]
c attn2 to_out [(0.0713, 0.579), (0.0192, 0.0835)]
d attn1 to_q [(0.0204, 0.0651), (0.0211, 0.0973)]
d attn1 to_k [(0.021, 0.0887), (0.02, 0.0757)]
d attn1 to_v [(0.0204, 0.0732), (0.0205, 0.0784)]
d attn1 to_out [(0.0198, 0.0806), (0.0197, 0.0819)]
d attn2 to_q [(0.02, 0.0861), (0.0196, 0.0816)]
d attn2 to_k [(0.0203, 0.0972), (0.0201, 0.0791)]
d attn2 to_v [(0.0208, 0.0837), (0.0206, 0.098)]
d attn2 to_out [(0.021, 0.0877), (0.0213, 0.0791)]
e attn1 to_q [(0.0205, 0.0913), (0.202, 0.5085)]
e attn1 to_k [(0.0221, 0.0856), (0.1898, 0.5019)]
e attn1 to_v [(0.0199, 0.087), (0.0567, 0.298)]
e attn1 to_out [(0.0564, 0.391), (0.0206, 0.0797)]
e attn2 to_q [(0.0199, 0.0818), (0.1776, 0.425)]
e attn2 to_k [(0.0202, 0.0815), (0.3601, 0.735)]
e attn2 to_v [(0.0197, 0.077), (0.4247, 0.6736)]
e attn2 to_out [(0.0762, 0.4904), (0.0198, 0.0761)]

WITHIN-BLOCK INPUT-DIRECTION ALIGNMENT: mean / median / min / max absolute cosine
a ('attn1', 'to_q') ('attn1', 'to_k') [0.1118 0.0671 0.0009 0.6455]
a ('attn1', 'to_q') ('attn1', 'to_v') [0.0969 0.0746 0.0065 0.4887]
a ('attn1', 'to_q') ('attn2', 'to_q') [0.0607 0.0445 0.0019 0.322 ]
a ('attn2', 'to_k') ('attn2', 'to_v') [0.16   0.1179 0.0198 0.4972]
b ('attn1', 'to_q') ('attn1', 'to_k') [0.0765 0.0579 0.0013 0.3228]
b ('attn1', 'to_q') ('attn1', 'to_v') [0.1612 0.1532 0.0934 0.2836]
b ('attn1', 'to_q') ('attn2', 'to_q') [0.0537 0.0375 0.0036 0.2063]
b ('attn2', 'to_k') ('attn2', 'to_v') [0.0934 0.0903 0.0056 0.2237]
c ('attn1', 'to_q') ('attn1', 'to_k') [0.1345 0.0716 0.0029 0.783 ]
c ('attn1', 'to_q') ('attn1', 'to_v') [0.1539 0.1391 0.0024 0.5012]
c ('attn1', 'to_q') ('attn2', 'to_q') [0.0802 0.0596 0.0001 0.3203]
c ('attn2', 'to_k') ('attn2', 'to_v') [0.3965 0.3653 0.0064 0.7895]
d ('attn1', 'to_q') ('attn1', 'to_k') [0.0197 0.0184 0.0004 0.0528]
d ('attn1', 'to_q') ('attn1', 'to_v') [0.018  0.0163 0.0023 0.0853]
d ('attn1', 'to_q') ('attn2', 'to_q') [0.0194 0.0197 0.0049 0.0435]
d ('attn2', 'to_k') ('attn2', 'to_v') [0.0229 0.0236 0.0003 0.0599]
e ('attn1', 'to_q') ('attn1', 'to_k') [0.4794 0.487  0.0305 0.7096]
e ('attn1', 'to_q') ('attn1', 'to_v') [0.2805 0.2848 0.0333 0.4837]
e ('attn1', 'to_q') ('attn2', 'to_q') [0.3074 0.3121 0.1712 0.4923]
e ('attn2', 'to_k') ('attn2', 'to_v') [0.2833 0.3207 0.0203 0.557 ]

PAIRWISE FUNCTIONAL UPDATE COSINES: aggregate, per-group mean
a b aggregate: 0.06921 groups: {('attn1', 'to_k'): 0.0847, ('attn1', 'to_out'): 0.0958, ('attn1', 'to_q'): 0.0661, ('attn1', 'to_v'): 0.0831, ('attn2', 'to_k'): 0.0448, ('attn2', 'to_out'): 0.0665, ('attn2', 'to_q'): 0.0398, ('attn2', 'to_v'): 0.0796}
a c aggregate: 0.13465 groups: {('attn1', 'to_k'): 0.1206, ('attn1', 'to_out'): 0.1747, ('attn1', 'to_q'): 0.1146, ('attn1', 'to_v'): 0.1209, ('attn2', 'to_k'): 0.0445, ('attn2', 'to_out'): 0.1507, ('attn2', 'to_q'): 0.0537, ('attn2', 'to_v'): 0.1185}
a e aggregate: 0.01872 groups: {('attn1', 'to_k'): 0.0368, ('attn1', 'to_out'): 0.0551, ('attn1', 'to_q'): 0.0225, ('attn1', 'to_v'): 0.037, ('attn2', 'to_k'): 0.0021, ('attn2', 'to_out'): 0.0093, ('attn2', 'to_q'): 0.0027, ('attn2', 'to_v'): 0.0037}
b c aggregate: 0.28689 groups: {('attn1', 'to_k'): 0.3979, ('attn1', 'to_out'): 0.4058, ('attn1', 'to_q'): 0.3764, ('attn1', 'to_v'): 0.4353, ('attn2', 'to_k'): 0.1745, ('attn2', 'to_out'): 0.2802, ('attn2', 'to_q'): 0.2404, ('attn2', 'to_v'): 0.2528}
b e aggregate: 0.02682 groups: {('attn1', 'to_k'): 0.0478, ('attn1', 'to_out'): 0.07, ('attn1', 'to_q'): 0.0231, ('attn1', 'to_v'): 0.0585, ('attn2', 'to_k'): 0.0062, ('attn2', 'to_out'): 0.0118, ('attn2', 'to_q'): 0.0079, ('attn2', 'to_v'): 0.0045}
c e aggregate: 0.04749 groups: {('attn1', 'to_k'): 0.0954, ('attn1', 'to_out'): 0.1389, ('attn1', 'to_q'): 0.0565, ('attn1', 'to_v'): 0.1119, ('attn2', 'to_k'): 0.0062, ('attn2', 'to_out'): 0.0198, ('attn2', 'to_q'): 0.0072, ('attn2', 'to_v'): 0.0028}

GLOBAL UPDATE NORMS and dispersion
a global ||BA||: 57.228616746868795 module norm CV: 0.30113856510171105 A outside initialization: 0.23720974392361113 modules top share > .95: 12
b global ||BA||: 2.18841598849955 module norm CV: 0.1475492050732733 A outside initialization: 0.03149074978298611 modules top share > .95: 4
c global ||BA||: 8.55882104591098 module norm CV: 0.4697891486745659 A outside initialization: 0.0826322767469618 modules top share > .95: 27
d global ||BA||: 8.558820856355748 module norm CV: 0.005327084275401989 A outside initialization: 0.0 modules top share > .95: 0
e global ||BA||: 10.000773247719728 module norm CV: 0.3592493262838044 A outside initialization: 0.10078497992621528 modules top share > .95: 79

```
````

## Astra, reply 4

Diagnoses:
a: learning rate too high | Best guess: overly aggressive optimization produced much larger updates than the apparent reference run. | 65%
b: stopped early | Best guess: this is a lightly trained checkpoint stopped substantially earlier than c. | 70%
c: healthy | Best guess: this is the normal trained reference, although successful character learning cannot be verified from weights alone. | 60%
d: other | This appears to be a synthetic random-update control scaled to match c’s total update norm, rather than an untouched initialization. | 99%
e: training bug | Best guess: an incorrect training signal or input pipeline produced widespread near-rank-one adaptation, but the particular error is not identifiable. | 45%

Evidence:

I analyzed all 240 updates per adapter, using the actual products \(D=BA\), not just factor magnitudes. Define total update norm as \(\sqrt{\sum_j\|D_j\|_F^2}\), and spectral concentration as \(\sigma_1^2/\sum_i\sigma_i^2\).

| Adapter | Total update norm | Mean projection update norm | Mean spectral concentration | A entries outside initialization bounds |
|---|---:|---:|---:|---:|
| a | 57.228617 | 3.537800 | 0.635174 | 23.721% |
| b | 2.188416 | 0.139755 | 0.641211 | 3.149% |
| c | 8.558821 | 0.500227 | 0.673721 | 8.263% |
| d | 8.558821 | 0.552462 | 0.079279 | 0% |
| e | 10.000773 | 0.607677 | 0.786027 | 10.078% |

- **a:** Its total update norm is **6.69× c’s**, with substantially greater movement outside A’s initialization range. This supports aggressive optimization, but cannot distinguish excessive learning rate from longer training or other settings.
- **b:** Its total update norm is only **25.6% of c’s**. A remains relatively close to initialization. Its update cosine with c is **0.28689**, the largest between any two adapters tested, supporting a related, less-developed training trajectory—not proving an earlier checkpoint.
- **c:** Updates are structured and heterogeneous across modules, without d’s random spectrum or e’s pervasive query concentration. Calling this “healthy” is a comparative inference, not an evaluation of generated videos.
- **d:** Its total norm, **8.558820856**, matches c’s **8.558821046** to approximately **2.2×10⁻⁸ relative difference**. A matches the specified uniform distribution; B is Gaussian-like with standard deviation **0.00610457** and excess kurtosis **0.00190**. Mean spectral participation rank is **15.672**, versus **2.482** for c. Together these strongly indicate a norm-matched random control. **Every adapter has nonzero B throughout**, so none is the specified untouched initialization.
- **e:** Mean spectral concentration reaches **0.96596** in self-attention queries, **0.96784** in cross-attention queries, and **0.95864** in cross-attention values. **79/240** updates exceed 95% concentration, versus **27/240** for c. Its update cosine with c is only **0.04749**. This suggests a substantially different training signal, but does **not** uniquely distinguish a training bug from caption problems or other settings.

**Limitation:** Endpoint weights establish these structural differences; they do not uniquely establish learning rate, stopping time, caption correctness, or generation quality. The causal diagnoses above are best guesses.

