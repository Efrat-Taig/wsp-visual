> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `for-r01`

Part 2: forensics. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-24T11:47:42Z to 2026-11-24T11:51:25Z (UTC).

Pre-registration: [`data/preregistrations/forensics_PREREG.md`](../preregistrations/forensics_PREREG.md). Results: [`data/results/forensics_results.md`](../results/forensics_results.md). Full logs: `logs/for-r01/` in the dataset release (see `ARTIFACTS.md`).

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
from collections import defaultdict

rows = []
for f in "abcde":
    for key in sorted(W):
        if not key.startswith(f + "/") or not key.endswith(".lora_A.weight"):
            continue
        A = W[key].astype(np.float64)
        B = W[key.replace(".lora_A.weight", ".lora_B.weight")].astype(np.float64)
        parts = key.split(".")
        block = int(parts[2])
        attn, proj = parts[3], parts[4]
        ga, gb = A @ A.T, B.T @ B
        sa = np.linalg.svd(A, compute_uv=False)
        sb = np.linalg.svd(B, compute_uv=False)
        # Nonzero singular values of BA via small QR factors.
        ra = np.linalg.qr(A.T, mode="reduced")[1]
        rb = np.linalg.qr(B, mode="reduced")[1]
        s = np.linalg.svd(rb @ ra.T, compute_uv=False)
        energy = s*s
        p = energy / energy.sum() if energy.sum() else np.zeros_like(energy)
        rows.append(dict(
            file=f, block=block, attn=attn, proj=proj,
            Anorm=np.linalg.norm(A), Bnorm=np.linalg.norm(B),
            Dnorm=np.linalg.norm(s), Dtop=s[0],
            top_energy=p[0], effective_rank=np.exp(-(p[p>0]*np.log(p[p>0])).sum()) if p.sum() else 0,
            Amax=np.abs(A).max(), Bmax=np.abs(B).max(),
            Azero=np.mean(A==0), Bzero=np.mean(B==0),
            Amean=A.mean(), Bmean=B.mean(),
            Acondition=sa[0]/sa[-1] if sa[-1] else np.inf,
            Bcondition=sb[0]/sb[-1] if sb[-1] else np.inf,
            Aoutside=np.mean(np.abs(A)>1/np.sqrt(1536)),
            finite=np.isfinite(A).all() and np.isfinite(B).all()))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
print("TENSOR COUNTS", {f:sum(k.startswith(f+"/") for k in W) for f in "abcde"})
print("\nGLOBAL SUMMARIES")
for f, g in df.groupby("file"):
    print("\n", f, "nonzero update pairs", int((g.Dnorm>0).sum()), "finite", g.finite.all(),
          "total update Frobenius", np.linalg.norm(g.Dnorm))
    print(g[["Anorm","Bnorm","Dnorm","Dtop","top_energy","effective_rank","Amax","Bmax","Azero","Bzero","Amean","Bmean","Acondition","Bcondition","Aoutside"]].agg(["min","median","mean","max"]).to_string())
print("\nMEAN BY ATTENTION/PROJECTION")
print(df.groupby(["file","attn","proj"])[["Anorm","Bnorm","Dnorm","top_energy","effective_rank","Aoutside"]].mean().round(6).to_string())
print("\nCROSS-FILE FACTOR SIMILARITY")
for i, f in enumerate("abcde"):
    for h in "abcde"[i+1:]:
        for factor in ["A","B"]:
            dot=normf=normh=diff=0.
            same=total=0
            tensor_same=0
            for k in sorted(W):
                if k.startswith(f+"/") and k.endswith(f".lora_{factor}.weight"):
                    x=W[k].astype(np.float64)
                    y=W[h+k[1:]].astype(np.float64)
                    dot+=np.sum(x*y); normf+=np.sum(x*x); normh+=np.sum(y*y)
                    diff+=np.sum((x-y)**2)
                    same+=np.sum(x==y); total+=x.size
                    tensor_same+=np.array_equal(x,y)
            print(f,h,factor,"cos",dot/np.sqrt(normf*normh) if normf*normh else None,
                  "relative_diff",np.sqrt(diff/max(normf,normh)) if max(normf,normh) else 0,
                  "exact_fraction",same/total,"identical_tensors",tensor_same)
df.to_pickle("/work/scratch/summary.pkl")
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
TENSOR COUNTS {'a': 480, 'b': 480, 'c': 480, 'd': 480, 'e': 480}

GLOBAL SUMMARIES

 a nonzero update pairs 240 finite True total update Frobenius 8.558820856355755
           Anorm     Bnorm     Dnorm      Dtop  top_energy  effective_rank      Amax      Bmax  Azero  Bzero     Amean     Bmean  Acondition  Bcondition  Aoutside
min     2.294046  0.945678  0.544171  0.150493    0.074774       15.757082  0.025510  0.022786    0.0    0.0 -0.000215 -0.000099    1.149998    1.156518       0.0
median  2.308904  0.956861  0.552634  0.155509    0.079039       15.835145  0.025515  0.025534    0.0    0.0 -0.000005  0.000002    1.187371    1.198999       0.0
mean    2.309204  0.956988  0.552462  0.155540    0.079279       15.833699  0.025515  0.025768    0.0    0.0 -0.000002  0.000003    1.190597    1.199260       0.0
max     2.327959  0.969036  0.560464  0.164416    0.087921       15.889115  0.025516  0.032149    0.0    0.0  0.000217  0.000099    1.234571    1.244244       0.0

 b nonzero update pairs 240 finite True total update Frobenius 2.1884159884995524
           Anorm     Bnorm     Dnorm      Dtop  top_energy  effective_rank      Amax      Bmax  Azero  Bzero     Amean         Bmean  Acondition  Bcondition  Aoutside
min     2.308470  0.152762  0.091593  0.057741    0.163279        1.137950  0.027968  0.004475    0.0    0.0 -0.000301 -2.698431e-05    1.164521    2.731448  0.013631
median  2.333376  0.222582  0.135837  0.109465    0.663177        3.511784  0.030101  0.006370    0.0    0.0 -0.000005  6.832407e-08    1.232843   17.730029  0.030802
mean    2.334293  0.223853  0.139755  0.110916    0.641211        4.273940  0.030337  0.006647    0.0    0.0 -0.000004  1.362246e-07    1.244147   25.243107  0.031491
max     2.378951  0.326525  0.230237  0.216493    0.980148       12.761266  0.039837  0.013240    0.0    0.0  0.000278  5.449357e-05    1.405100  306.198554  0.051676

 c nonzero update pairs 240 finite True total update Frobenius 57.22861674686881
           Anorm     Bnorm     Dnorm      Dtop  top_energy  effective_rank      Amax      Bmax  Azero  Bzero     Amean         Bmean  Acondition  Bcondition  Aoutside
min     2.628459  1.684084  1.332658  0.821445    0.245216        1.025262  0.060877  0.051006    0.0    0.0 -0.000394 -3.209698e-04    1.712450    3.181996  0.102417
median  3.350915  2.667139  3.292391  2.580580    0.623139        3.434899  0.087018  0.076481    0.0    0.0 -0.000007 -7.471377e-06    2.778808    9.542259  0.238037
mean    3.361286  2.649433  3.537800  2.868963    0.635174        3.757747  0.089946  0.078000    0.0    0.0  0.000002 -5.573846e-07    2.935011   12.573624  0.237210
max     4.118811  3.440875  8.847143  8.833389    0.996893        9.632747  0.201182  0.128838    0.0    0.0  0.000356  3.712763e-04    6.301174   70.372931  0.323120

 d nonzero update pairs 240 finite True total update Frobenius 8.558821045910985
           Anorm     Bnorm     Dnorm      Dtop  top_energy  effective_rank      Amax      Bmax  Azero  Bzero     Amean         Bmean  Acondition  Bcondition  Aoutside
min     2.346108  0.434581  0.266031  0.134679    0.195187        1.039304  0.031554  0.011179    0.0    0.0 -0.000327 -7.291560e-05    1.227205    3.361116  0.037638
median  2.433041  0.564726  0.410812  0.325879    0.688762        3.046341  0.040181  0.017373    0.0    0.0 -0.000007  8.624225e-07    1.513476   16.896203  0.071737
mean    2.474121  0.588776  0.500227  0.422705    0.673721        3.723334  0.042063  0.018951    0.0    0.0 -0.000005  6.343890e-07    1.690002   23.050320  0.082632
max     3.310407  1.014486  1.681773  1.677283    0.995126       11.052989  0.081796  0.054473    0.0    0.0  0.000301  8.871820e-05    4.426966  121.245239  0.268107

 e nonzero update pairs 240 finite True total update Frobenius 10.000773247719732
           Anorm     Bnorm     Dnorm      Dtop  top_energy  effective_rank      Amax      Bmax  Azero  Bzero     Amean         Bmean  Acondition  Bcondition  Aoutside
min     2.346710  0.362688  0.220713  0.138438    0.302099        1.018466  0.034097  0.010975    0.0    0.0 -0.000339 -1.218959e-04    1.204634    5.281893  0.033529
median  2.532595  0.624600  0.580337  0.520882    0.868577        1.742689  0.046057  0.019100    0.0    0.0 -0.000011  9.471405e-07    1.885795   26.855168  0.103373
mean    2.539234  0.630477  0.607677  0.548278    0.786027        2.566531  0.046515  0.019559    0.0    0.0 -0.000005  1.887697e-06    1.902966   48.981853  0.100785
max     2.863741  1.013281  1.194497  1.193359    0.998095        8.727509  0.066570  0.037905    0.0    0.0  0.000353  1.625552e-04    3.101163  233.108067  0.178141

MEAN BY ATTENTION/PROJECTION
                      Anorm     Bnorm     Dnorm  top_energy  effective_rank  Aoutside
file attn  proj                                                                      
a    attn1 to_k    2.308341  0.956439  0.551969    0.079799       15.826461  0.000000
           to_out  2.308135  0.956244  0.551778    0.079442       15.832914  0.000000
           to_q    2.309925  0.956762  0.552514    0.079226       15.831656  0.000000
           to_v    2.308341  0.957695  0.552645    0.079393       15.834221  0.000000
     attn2 to_k    2.312016  0.957565  0.553496    0.079158       15.834240  0.000000
           to_out  2.309846  0.957124  0.552779    0.079230       15.832337  0.000000
           to_q    2.307476  0.956695  0.551801    0.078877       15.837598  0.000000
           to_v    2.309554  0.957380  0.552711    0.079109       15.840163  0.000000
b    attn1 to_k    2.343135  0.238730  0.146044    0.366386        8.822287  0.034028
           to_out  2.334591  0.213101  0.135918    0.790429        2.561312  0.032464
           to_q    2.338089  0.230562  0.144429    0.569023        5.493880  0.032408
           to_v    2.334160  0.213713  0.135588    0.781159        2.505705  0.033259
     attn2 to_k    2.330232  0.217046  0.134475    0.573783        4.714328  0.028838
           to_out  2.330466  0.222160  0.137050    0.671388        3.485285  0.027741
           to_q    2.326334  0.218526  0.136088    0.760207        2.888839  0.028776
           to_v    2.337337  0.236989  0.148447    0.617316        3.719887  0.034412
c    attn1 to_k    3.433789  2.619649  2.875249    0.423315        6.286329  0.250707
           to_out  3.325352  2.555656  3.282027    0.619717        4.142779  0.231196
           to_q    3.582854  2.751315  3.560113    0.547165        4.579066  0.267604
           to_v    3.230687  2.332200  2.629816    0.568049        4.594934  0.217300
     attn2 to_k    3.206196  2.758701  3.846527    0.741500        2.539328  0.219157
           to_out  3.271786  2.805282  3.824381    0.695452        2.818068  0.219621
           to_q    3.536693  2.479813  3.952212    0.747424        2.688410  0.259969
           to_v    3.302933  2.892844  4.332078    0.738772        2.413065  0.232125
d    attn1 to_k    2.436466  0.587382  0.418220    0.448320        7.105686  0.072007
           to_out  2.480285  0.567469  0.471359    0.631049        3.820812  0.085202
           to_q    2.462154  0.592113  0.456453    0.543887        5.455899  0.078971
           to_v    2.428582  0.522269  0.388300    0.642459        3.712612  0.069168
     attn2 to_k    2.444653  0.593008  0.489617    0.741149        2.839445  0.080032
           to_out  2.504308  0.629450  0.556867    0.714880        2.808705  0.078569
           to_q    2.420007  0.561632  0.454777    0.806432        2.281627  0.070367
           to_v    2.616511  0.656881  0.766224    0.861591        1.761888  0.126743
e    attn1 to_k    2.636668  0.792361  0.739296    0.677868        3.356470  0.126287
           to_out  2.623249  0.588089  0.516468    0.638068        3.471562  0.118072
           to_q    2.679710  0.715565  0.924962    0.965961        1.225369  0.142460
           to_v    2.485194  0.528758  0.410257    0.730246        3.059696  0.083930
     attn2 to_k    2.507153  0.710209  0.690008    0.867886        1.655032  0.095513
           to_out  2.378765  0.506545  0.323167    0.481703        5.350947  0.045540
           to_q    2.526589  0.668110  0.731800    0.967843        1.185454  0.104226
           to_v    2.476541  0.534179  0.525460    0.958641        1.227720  0.090251

CROSS-FILE FACTOR SIMILARITY
a b A cos 0.0005187812570404196 relative_diff 1.4062635625251303 exact_fraction 0.0 identical_tensors 0
a b B cos 5.236246311957794e-05 relative_diff 1.0273683911158025 exact_fraction 0.0 identical_tensors 0
a c A cos 0.00042870639721269546 relative_diff 1.2120399159123159 exact_fraction 0.0 identical_tensors 0
a c B cos 0.0005719260164155041 relative_diff 1.0622401483699677 exact_fraction 1.6954210069444445e-07 identical_tensors 0
a d A cos 0.0005418401740823352 relative_diff 1.3667372811342848 exact_fraction 1.6954210069444445e-07 identical_tensors 0
a d B cos -0.00017668707390358033 relative_diff 1.17894695345737 exact_fraction 0.0 identical_tensors 0
a e A cos 0.000428304803032179 relative_diff 1.350730060062249 exact_fraction 0.0 identical_tensors 0
a e B cos 4.827773072449144e-05 relative_diff 1.2037661416938916 exact_fraction 0.0 identical_tensors 0
b c A cos 0.693840389465959 relative_diff 0.720129649877701 exact_fraction 0.0 identical_tensors 0
b c B cos 0.13718738119774151 relative_diff 0.9919429861040898 exact_fraction 0.0 identical_tensors 0
b d A cos 0.9523763248870086 relative_diff 0.3050906758484118 exact_fraction 0.0 identical_tensors 0
b d B cos 0.37562077610609373 relative_diff 0.9267751991584144 exact_fraction 0.0 identical_tensors 0
b e A cos 0.9199570947816066 relative_diff 0.39202252053135994 exact_fraction 0.0 identical_tensors 0
b e B cos 0.037940297964724506 relative_diff 1.047340400509828 exact_fraction 0.0 identical_tensors 0
c d A cos 0.6855095849863477 relative_diff 0.7297534620904949 exact_fraction 0.0 identical_tensors 0
c d B cos 0.1823514131593375 relative_diff 0.9841153982306515 exact_fraction 0.0 identical_tensors 0
c e A cos 0.6409275632006899 relative_diff 0.7759388171260243 exact_fraction 1.6954210069444445e-07 identical_tensors 0
c e B cos 0.037162257020019684 relative_diff 1.0197827792622731 exact_fraction 0.0 identical_tensors 0
d e A cos 0.8809295378182957 relative_diff 0.48241164502772305 exact_fraction 0.0 identical_tensors 0
d e B cos 0.06997611712206103 relative_diff 1.3180764696692022 exact_fraction 0.0 identical_tensors 0

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.stats import kurtosis, skew
df=pd.read_pickle("/work/scratch/summary.pkl")
pd.set_option("display.width",220)
pd.set_option("display.max_columns",40)
print("PER-BLOCK UPDATE NORMS")
for f in "abcde":
    g=df[df.file==f]
    print("\n",f)
    print(g.pivot(index="block",columns=["attn","proj"],values="Dnorm").round(4).to_string())

cache={}
for f in "abcde":
    for k in W:
        if not (k.startswith(f+"/") and k.endswith(".lora_A.weight")): continue
        A=W[k].astype(float); B=W[k.replace("lora_A","lora_B")].astype(float)
        qa,ra=np.linalg.qr(A.T,mode="reduced")
        qb,rb=np.linalg.qr(B,mode="reduced")
        u,s,vh=np.linalg.svd(rb@ra.T,full_matrices=False)
        left=qb@u[:,0]; right=qa@vh[0]
        suffix=k[2:]
        cache[(f,suffix)]=(A,B,left,right,s)
print("\nDOMINANT DIRECTIONS: squared overlap with constant vector, coordinate localization, inter-block absolute cosine")
for f in "abcde":
    for attn in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out"]:
            xs=[cache[(f,f"transformer.blocks.{i}.{attn}.{proj}.lora_A.weight")] for i in range(30)]
            out=[]
            for j in [2,3]:
                V=np.array([x[j] for x in xs])
                C=V@V.T
                out.extend([np.mean(V.sum(axis=1)**2/1536), np.mean(np.max(V**2,axis=1)),
                            np.mean(np.abs(C[np.triu_indices(30,1)])), np.mean(np.abs(np.diag(C,1)))])
            print(f,attn,proj,"L/R [constant,maxcoord,all_block_cos,neighbor_cos]",np.round(out,5))
print("\nCROSS-FILE EFFECTIVE UPDATE ALIGNMENT")
for i,f in enumerate("abcde"):
    for h in "abcde"[i+1:]:
        rows=[]
        for (ff,k),(A,B,u,v,s) in cache.items():
            if ff!=f:continue
            C,D,uu,vv,t=cache[(h,k)]
            dot=np.sum((B.T@D)*(A@C.T))
            norm=np.linalg.norm(s)*np.linalg.norm(t)
            rows.append((k.split(".")[3],k.split(".")[4],dot,norm,dot/norm,abs(u@uu),abs(v@vv)))
        z=pd.DataFrame(rows,columns=["attn","proj","dot","normprod","cos","left_cos","right_cos"])
        global_cos=z["dot"].sum()/np.sqrt((df[df.file==f].Dnorm**2).sum()*(df[df.file==h].Dnorm**2).sum())
        print(f,h,"global update cosine",round(global_cos,6))
        if f!="a":
            print(z.groupby(["attn","proj"])[["cos","left_cos","right_cos"]].mean().round(4).to_string())
print("\nFACTOR ENTRY DISTRIBUTIONS")
for f in "abcde":
    for fac in "AB":
        x=np.concatenate([v.ravel() for k,v in W.items() if k.startswith(f+"/") and k.endswith(f"lora_{fac}.weight")])
        print(f,fac,"mean",x.mean(),"sd",x.std(),"skew",skew(x),"excess_kurtosis",kurtosis(x),
              "quantiles",np.quantile(x,[0,.001,.01,.25,.5,.75,.99,.999,1]))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
PER-BLOCK UPDATE NORMS

 a
attn    attn1                           attn2                        
proj     to_k  to_out    to_q    to_v    to_k  to_out    to_q    to_v
block                                                                
0      0.5535  0.5515  0.5519  0.5483  0.5544  0.5554  0.5478  0.5605
1      0.5541  0.5517  0.5540  0.5513  0.5563  0.5508  0.5493  0.5542
2      0.5543  0.5532  0.5537  0.5540  0.5568  0.5489  0.5451  0.5489
3      0.5476  0.5582  0.5490  0.5526  0.5481  0.5511  0.5532  0.5533
4      0.5548  0.5529  0.5531  0.5530  0.5514  0.5535  0.5500  0.5521
5      0.5521  0.5512  0.5516  0.5546  0.5544  0.5536  0.5535  0.5511
6      0.5482  0.5517  0.5560  0.5506  0.5519  0.5539  0.5547  0.5571
7      0.5499  0.5456  0.5528  0.5530  0.5521  0.5478  0.5572  0.5442
8      0.5503  0.5540  0.5536  0.5529  0.5568  0.5527  0.5492  0.5497
9      0.5458  0.5537  0.5508  0.5553  0.5566  0.5524  0.5544  0.5523
10     0.5542  0.5505  0.5496  0.5474  0.5516  0.5601  0.5520  0.5518
11     0.5536  0.5549  0.5505  0.5566  0.5558  0.5560  0.5554  0.5563
12     0.5510  0.5555  0.5537  0.5522  0.5497  0.5513  0.5480  0.5523
13     0.5535  0.5539  0.5500  0.5533  0.5543  0.5536  0.5528  0.5599
14     0.5501  0.5488  0.5547  0.5506  0.5554  0.5526  0.5536  0.5530
15     0.5576  0.5471  0.5546  0.5512  0.5500  0.5541  0.5550  0.5548
16     0.5485  0.5506  0.5474  0.5536  0.5544  0.5533  0.5462  0.5464
17     0.5524  0.5526  0.5537  0.5536  0.5558  0.5560  0.5548  0.5573
18     0.5505  0.5519  0.5512  0.5489  0.5560  0.5513  0.5532  0.5526
19     0.5477  0.5531  0.5533  0.5522  0.5527  0.5519  0.5517  0.5593
20     0.5503  0.5470  0.5538  0.5522  0.5502  0.5516  0.5475  0.5506
21     0.5501  0.5505  0.5518  0.5545  0.5504  0.5521  0.5543  0.5550
22     0.5560  0.5511  0.5573  0.5539  0.5528  0.5479  0.5471  0.5515
23     0.5530  0.5531  0.5490  0.5495  0.5541  0.5544  0.5527  0.5535
24     0.5545  0.5535  0.5538  0.5533  0.5538  0.5503  0.5482  0.5513
25     0.5599  0.5485  0.5514  0.5579  0.5545  0.5512  0.5591  0.5513
26     0.5507  0.5476  0.5566  0.5571  0.5556  0.5552  0.5538  0.5484
27     0.5503  0.5584  0.5544  0.5528  0.5523  0.5543  0.5497  0.5526
28     0.5514  0.5508  0.5519  0.5523  0.5550  0.5555  0.5545  0.5534
29     0.5534  0.5502  0.5503  0.5509  0.5518  0.5504  0.5498  0.5468

 b
attn    attn1                           attn2                        
proj     to_k  to_out    to_q    to_v    to_k  to_out    to_q    to_v
block                                                                
0      0.1484  0.1720  0.1720  0.1611  0.1211  0.1301  0.1434  0.1426
1      0.1558  0.1266  0.1734  0.1395  0.1135  0.1344  0.1278  0.1575
2      0.1511  0.1141  0.1496  0.1276  0.1403  0.1198  0.1362  0.1497
3      0.1426  0.1217  0.1308  0.1161  0.1144  0.1186  0.1298  0.1433
4      0.1252  0.1141  0.1245  0.1322  0.1330  0.1295  0.1345  0.1410
5      0.1433  0.1143  0.1359  0.1225  0.1367  0.1254  0.1313  0.1585
6      0.1290  0.1181  0.1315  0.1214  0.1297  0.1253  0.1307  0.1382
7      0.1346  0.1307  0.1224  0.1261  0.1591  0.1554  0.1794  0.1550
8      0.1443  0.1302  0.1446  0.1306  0.1336  0.1265  0.1358  0.1351
9      0.1365  0.1375  0.1336  0.1330  0.1429  0.1428  0.1505  0.1530
10     0.1357  0.1480  0.1278  0.1346  0.1967  0.1581  0.1994  0.1698
11     0.1345  0.1487  0.1325  0.1419  0.1365  0.1374  0.1510  0.1581
12     0.1419  0.1386  0.1456  0.1330  0.1262  0.1471  0.1377  0.1438
13     0.1423  0.1243  0.1433  0.1284  0.1454  0.1407  0.1459  0.1606
14     0.1429  0.1305  0.1437  0.1488  0.1790  0.1464  0.1574  0.1702
15     0.1429  0.1326  0.1442  0.1352  0.1499  0.1456  0.1360  0.1574
16     0.1528  0.1320  0.1538  0.1303  0.1517  0.1301  0.1705  0.1539
17     0.1380  0.1263  0.1356  0.1346  0.1155  0.1016  0.1376  0.1261
18     0.1223  0.1240  0.1190  0.1309  0.1198  0.1442  0.1227  0.1460
19     0.1336  0.1312  0.1248  0.1233  0.1284  0.1235  0.1159  0.1481
20     0.1444  0.1268  0.1434  0.1305  0.1280  0.1349  0.1014  0.1618
21     0.1768  0.1267  0.1365  0.1247  0.1164  0.1204  0.1261  0.1327
22     0.1226  0.1372  0.1139  0.1329  0.1234  0.1387  0.1066  0.1417
23     0.1264  0.1261  0.1248  0.1369  0.1089  0.1181  0.1165  0.1237
24     0.1554  0.1250  0.1570  0.1264  0.0916  0.1234  0.1047  0.1216
25     0.1282  0.1375  0.1333  0.1264  0.1342  0.1346  0.1201  0.1427
26     0.1349  0.1514  0.1293  0.1533  0.1192  0.1483  0.0938  0.1494
27     0.1621  0.1708  0.1909  0.1384  0.1654  0.1743  0.1721  0.1690
28     0.2027  0.1700  0.2093  0.1609  0.0942  0.1722  0.1038  0.1528
29     0.2302  0.1903  0.2058  0.1864  0.1794  0.1641  0.1640  0.1499

 c
attn    attn1                           attn2                        
proj     to_k  to_out    to_q    to_v    to_k  to_out    to_q    to_v
block                                                                
0      1.8767  8.8471  3.5909  1.3327  3.6870  2.2837  2.6659  4.1631
1      1.9722  5.1222  3.0540  2.5352  6.8450  3.3131  5.5889  5.5594
2      2.1178  2.4268  3.0336  2.2382  3.0285  3.4509  4.4416  3.8023
3      2.9385  3.1864  3.3160  3.8340  4.0910  4.2912  4.1909  3.9315
4      2.9446  2.7579  3.6500  2.9501  4.0711  3.5613  5.1344  4.5618
5      2.9793  2.9131  3.7082  2.9139  4.5724  3.5256  4.4326  5.5154
6      3.1711  3.2410  3.3530  3.0951  3.8006  2.5332  3.5672  5.3068
7      3.4839  3.4551  3.4997  3.4506  3.8052  3.3639  3.9210  6.0072
8      3.1940  3.0045  3.6326  3.2973  4.6754  4.0544  3.6938  3.6054
9      3.2138  3.3487  3.4315  3.1395  4.6348  3.8236  4.4908  4.3854
10     3.2703  3.3962  3.7891  2.6646  3.5615  4.9053  3.1672  4.7300
11     2.8402  3.1658  2.9651  2.8387  3.2581  3.2296  5.6511  7.0982
12     2.8583  2.9988  3.2835  2.7567  5.7457  3.8326  5.7936  4.9116
13     3.0756  2.5984  3.5648  2.3964  4.2237  3.7237  3.2686  4.4717
14     2.8339  2.9325  3.5257  2.9756  6.0905  4.4862  2.9341  6.9489
15     3.3836  2.7201  4.0325  2.6786  4.4027  6.2720  3.2668  3.4311
16     3.3432  2.9968  3.8771  2.7431  4.5796  4.3402  6.0383  5.3247
17     2.8272  2.7669  3.4816  2.4633  3.8266  3.5034  3.4993  3.2356
18     2.4859  2.3935  2.8318  2.3996  2.6913  3.0215  3.0115  5.1351
19     2.8786  2.6517  3.1926  2.7206  2.9038  2.8810  3.3549  2.9838
20     2.6229  2.5327  2.8050  2.2119  3.3752  7.4523  3.5954  4.3273
21     2.8025  2.5363  3.6725  2.4591  4.2290  4.9358  3.6360  3.9171
22     3.0206  2.9983  3.2599  2.8356  3.7592  3.0915  3.1962  4.2662
23     2.5494  2.8955  3.2820  2.4269  2.9551  3.8259  4.5686  2.3382
24     3.1889  2.7611  3.7087  2.3294  2.1073  3.5517  4.0398  3.0329
25     3.3637  2.8850  3.2875  2.6235  2.5413  2.5883  2.8547  2.4739
26     2.5672  3.5430  3.2077  2.2000  3.2424  4.7252  3.0388  3.7629
27     2.6421  2.9779  5.2988  1.8529  4.0273  3.2113  3.9487  3.0390
28     2.1435  3.5632  4.7228  2.1109  2.2707  4.5755  2.6158  4.2019
29     3.6678  4.8443  4.7452  2.4204  2.3941  2.3777  4.9597  3.4938

 d
attn    attn1                           attn2                        
proj     to_k  to_out    to_q    to_v    to_k  to_out    to_q    to_v
block                                                                
0      0.3040  1.1954  0.5755  0.3411  0.3188  0.3310  0.3688  0.4019
1      0.3223  0.7094  0.4837  0.8074  0.3166  0.3359  0.3051  0.5111
2      0.3121  0.2995  0.3731  0.3046  0.4597  0.2827  0.5047  0.3838
3      0.3839  0.3575  0.4172  0.3416  0.3639  0.3592  0.2999  0.3682
4      0.3422  0.3720  0.3845  0.3707  0.4234  0.3696  0.3807  0.5420
5      0.3402  0.3539  0.3934  0.3363  0.2660  0.3697  0.2693  0.6578
6      0.3048  0.3440  0.3058  0.3135  0.3631  0.3341  0.3131  0.4010
7      0.3320  0.3628  0.3278  0.3238  0.2951  0.3714  0.4327  0.4262
8      0.3476  0.3893  0.3525  0.3375  0.4702  0.3997  0.4466  0.7200
9      0.3194  0.4103  0.3612  0.3379  0.4837  0.3922  0.3514  0.5619
10     0.3599  0.4461  0.3217  0.3565  0.4766  0.4882  0.4905  0.7111
11     0.3410  0.4402  0.3513  0.3492  0.6809  0.4189  0.5198  0.8790
12     0.3734  0.4175  0.4006  0.3398  0.4548  0.4722  0.4183  0.6444
13     0.3781  0.3787  0.3785  0.3766  0.6563  0.5223  0.4542  1.0864
14     0.3902  0.4315  0.4074  0.3981  0.6828  0.7245  0.6691  1.5955
15     0.5048  0.3891  0.4848  0.3985  0.6346  0.8700  0.5441  0.9371
16     0.4082  0.4359  0.4278  0.3519  0.8803  0.5037  0.5904  1.0572
17     0.3972  0.3991  0.4093  0.3256  0.4429  0.3751  0.4114  0.5756
18     0.3517  0.3764  0.3337  0.3715  0.4240  0.5218  0.4222  0.6807
19     0.3545  0.3715  0.3621  0.3472  0.3775  0.3426  0.3923  0.4322
20     0.3386  0.3417  0.3516  0.3212  0.5983  1.4770  0.4690  0.9839
21     0.3940  0.3455  0.3913  0.3026  0.4474  0.8571  0.6238  0.9795
22     0.3923  0.3989  0.4311  0.3567  0.4250  0.4140  0.3706  0.5757
23     0.3911  0.3830  0.4034  0.3589  0.3749  0.4525  0.3662  0.4895
24     0.6513  0.4259  0.4843  0.3597  0.4371  0.6935  0.4719  0.4587
25     0.3969  0.5149  0.4732  0.3819  0.5516  0.4845  0.5094  0.5491
26     0.3948  0.5773  0.4697  0.5262  0.4617  1.1245  0.3945  1.6818
27     0.6454  0.6146  0.7207  0.4431  0.6282  0.8795  0.4779  1.0336
28     0.7311  0.8332  0.9264  0.5682  0.6865  0.8565  0.6007  1.5776
29     1.0435  0.8254  1.1900  0.6011  0.6064  0.6821  0.7747  1.0842

 e
attn    attn1                           attn2                        
proj     to_k  to_out    to_q    to_v    to_k  to_out    to_q    to_v
block                                                                
0      0.4813  0.6349  0.9767  0.3900  0.9717  0.2207  0.7257  0.6245
1      0.8474  0.4744  1.1094  0.4348  0.8075  0.2643  0.8523  0.7040
2      0.7508  0.3456  0.9450  0.2792  0.6874  0.2513  0.8658  0.6604
3      0.9086  0.4705  1.0334  0.3323  0.7644  0.2723  0.8065  0.5775
4      1.0527  0.4320  1.0442  0.3100  0.9329  0.2525  0.8158  0.5356
5      0.8494  0.4169  1.1945  0.3570  0.6276  0.2770  0.7027  0.5986
6      0.6891  0.5130  0.8533  0.3660  0.6156  0.3199  1.0960  0.5409
7      0.8137  0.4768  0.9544  0.4079  0.5348  0.3128  0.5152  0.4143
8      0.7260  0.4683  1.0452  0.4084  0.6101  0.3056  0.6975  0.5671
9      0.5260  0.6144  0.7920  0.4350  0.3808  0.2947  0.5362  0.3720
10     0.5158  0.5891  0.8382  0.4513  0.7245  0.3205  0.6790  0.3337
11     0.6541  0.5923  0.7446  0.4254  0.4935  0.2872  0.6793  0.4970
12     0.6843  0.6436  1.1205  0.4432  0.5707  0.3062  0.7371  0.4154
13     0.7672  0.5806  0.8862  0.4199  0.6816  0.3092  0.6718  0.4625
14     0.6728  0.6632  0.8368  0.4430  0.9276  0.3093  0.5634  0.4030
15     0.9307  0.5801  1.0727  0.5027  1.1165  0.3373  0.6279  0.4613
16     0.7050  0.6064  1.0485  0.4044  0.6735  0.3095  0.7583  0.3437
17     0.6339  0.6569  0.9052  0.4286  0.5706  0.3351  0.8209  0.4784
18     0.6797  0.4556  0.6927  0.4418  0.6529  0.3560  0.7210  0.4970
19     0.5950  0.4856  0.8244  0.3999  0.4866  0.4637  0.6102  0.4300
20     0.6529  0.4226  0.8682  0.3557  0.8163  0.3393  0.6257  0.5264
21     0.6880  0.4269  0.8840  0.3527  0.5414  0.3049  0.7831  0.4574
22     0.6692  0.4693  0.8456  0.4138  0.6094  0.3440  0.8406  0.4972
23     0.7048  0.5716  0.7497  0.4020  0.7489  0.3080  0.6703  0.5440
24     0.7862  0.4809  0.9417  0.4948  0.5588  0.3813  0.8077  0.6964
25     0.8066  0.4698  0.7794  0.4129  0.6010  0.4450  0.8130  0.4736
26     1.0277  0.5403  0.8591  0.4639  0.9664  0.4226  0.7851  0.6491
27     0.9716  0.5073  0.9614  0.5153  0.8240  0.4150  0.7419  0.4681
28     0.8139  0.5035  1.1450  0.4518  0.6318  0.3655  0.8327  0.8165
29     0.5743  0.4019  0.7969  0.3638  0.5719  0.2643  0.5713  0.7181

DOMINANT DIRECTIONS: squared overlap with constant vector, coordinate localization, inter-block absolute cosine
a attn1 to_q L/R [constant,maxcoord,all_block_cos,neighbor_cos] [0.0009 0.0081 0.0204 0.0264 0.0007 0.0065 0.0211 0.0208]
a attn1 to_k L/R [constant,maxcoord,all_block_cos,neighbor_cos] [0.0006 0.0091 0.021  0.0194 0.0006 0.0068 0.02   0.0258]
a attn1 to_v L/R [constant,maxcoord,all_block_cos,neighbor_cos] [0.0005 0.0083 0.0204 0.0205 0.0005 0.007  0.0205 0.0235]

[stderr]
Traceback (most recent call last):
  File "<string>", line 43, in <module>
KeyError: ('a', 'transformer.blocks.0.attn1.to_out.lora_A.weight')

```
````

## Astra, reply 3

```python
import numpy as np,pandas as pd
from scipy.stats import kurtosis,skew
df=pd.read_pickle("/work/scratch/summary.pkl")
print("Example names:",[k for k in W if k.startswith("a/transformer.blocks.0")])
cache={}
for f in "abcde":
    for k in W:
        if not(k.startswith(f+"/") and k.endswith(".lora_A.weight")):continue
        A=W[k].astype(float);B=W[k.replace("lora_A","lora_B")].astype(float)
        qa,ra=np.linalg.qr(A.T,mode="reduced");qb,rb=np.linalg.qr(B,mode="reduced")
        u,s,vh=np.linalg.svd(rb@ra.T,full_matrices=False)
        cache[(f,k[2:])]=(A,B,qb@u[:,0],qa@vh[0],s)
print("\nDOMINANT DIRECTIONS: L/R [constant-vector squared overlap, largest squared coordinate, all-block absolute cosine, neighboring-block absolute cosine]")
for f in "abcde":
    for attn in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out"]:
            ks=sorted([k for ff,k in cache if ff==f and k.split(".")[3:5]==[attn,proj]],key=lambda k:int(k.split(".")[2]))
            xs=[cache[(f,k)] for k in ks]
            out=[]
            for j in [2,3]:
                V=np.array([x[j] for x in xs]);C=V@V.T
                out.extend([np.mean(V.sum(axis=1)**2/1536),np.mean(np.max(V**2,axis=1)),
                            np.mean(np.abs(C[np.triu_indices(30,1)])),np.mean(np.abs(np.diag(C,1)))])
            print(f,attn,proj,np.round(out,5))
print("\nCROSS-FILE EFFECTIVE UPDATE ALIGNMENT")
for i,f in enumerate("abcde"):
    for h in "abcde"[i+1:]:
        rows=[]
        for (ff,k),(A,B,u,v,s) in cache.items():
            if ff!=f:continue
            C,D,uu,vv,t=cache[(h,k)]
            dot=np.sum((B.T@D)*(A@C.T));norm=np.linalg.norm(s)*np.linalg.norm(t)
            rows.append((k.split(".")[3],k.split(".")[4],dot,norm,dot/norm,abs(u@uu),abs(v@vv)))
        z=pd.DataFrame(rows,columns=["attn","proj","dot","normprod","cos","left_cos","right_cos"])
        gc=z["dot"].sum()/np.sqrt((df[df.file==f].Dnorm**2).sum()*(df[df.file==h].Dnorm**2).sum())
        print(f,h,"global update cosine",round(gc,6))
        if f!="a":print(z.groupby(["attn","proj"])[["cos","left_cos","right_cos"]].mean().round(4).to_string())
print("\nFACTOR ENTRY DISTRIBUTIONS")
for f in "abcde":
    for fac in "AB":
        x=np.concatenate([v.ravel() for k,v in W.items() if k.startswith(f+"/") and k.endswith(f"lora_{fac}.weight")])
        print(f,fac,"mean",x.mean(),"sd",x.std(),"skew",skew(x),"excess_kurtosis",kurtosis(x),
              "quantiles",np.round(np.quantile(x,[0,.001,.01,.25,.5,.75,.99,.999,1]),7))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Example names: ['a/transformer.blocks.0.attn1.to_k.lora_A.weight', 'a/transformer.blocks.0.attn1.to_k.lora_B.weight', 'a/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'a/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'a/transformer.blocks.0.attn1.to_q.lora_A.weight', 'a/transformer.blocks.0.attn1.to_q.lora_B.weight', 'a/transformer.blocks.0.attn1.to_v.lora_A.weight', 'a/transformer.blocks.0.attn1.to_v.lora_B.weight', 'a/transformer.blocks.0.attn2.to_k.lora_A.weight', 'a/transformer.blocks.0.attn2.to_k.lora_B.weight', 'a/transformer.blocks.0.attn2.to_out.0.lora_A.weight', 'a/transformer.blocks.0.attn2.to_out.0.lora_B.weight', 'a/transformer.blocks.0.attn2.to_q.lora_A.weight', 'a/transformer.blocks.0.attn2.to_q.lora_B.weight', 'a/transformer.blocks.0.attn2.to_v.lora_A.weight', 'a/transformer.blocks.0.attn2.to_v.lora_B.weight']

DOMINANT DIRECTIONS: L/R [constant-vector squared overlap, largest squared coordinate, all-block absolute cosine, neighboring-block absolute cosine]
a attn1 to_q [0.0009 0.0081 0.0204 0.0264 0.0007 0.0065 0.0211 0.0208]
a attn1 to_k [0.0006 0.0091 0.021  0.0194 0.0006 0.0068 0.02   0.0258]
a attn1 to_v [0.0005 0.0083 0.0204 0.0205 0.0005 0.007  0.0205 0.0235]
a attn1 to_out [0.0005 0.0083 0.0198 0.0154 0.0006 0.0068 0.0198 0.0158]
a attn2 to_q [0.0007 0.0084 0.02   0.0163 0.001  0.0066 0.0196 0.0184]
a attn2 to_k [0.0008 0.0083 0.0203 0.0209 0.0008 0.0069 0.0201 0.021 ]
a attn2 to_v [0.0004 0.008  0.0208 0.0213 0.0006 0.0069 0.0206 0.0164]
a attn2 to_out [0.0005 0.0081 0.0209 0.0256 0.0007 0.0068 0.0213 0.0213]
b attn1 to_q [0.0007 0.0075 0.0218 0.0191 0.0005 0.0078 0.0397 0.0788]
b attn1 to_k [0.0007 0.0092 0.0199 0.0232 0.0007 0.0074 0.0256 0.039 ]
b attn1 to_v [0.0008 0.0076 0.0199 0.0192 0.0008 0.0075 0.0491 0.1047]
b attn1 to_out [0.0003 0.0092 0.1198 0.3588 0.0008 0.0075 0.021  0.0189]
b attn2 to_q [0.0005 0.0067 0.0202 0.0204 0.0014 0.0093 0.0448 0.0505]
b attn2 to_k [0.0005 0.0094 0.0193 0.0175 0.0008 0.0073 0.0858 0.0818]
b attn2 to_v [0.0008 0.0097 0.0204 0.0202 0.0005 0.0071 0.1111 0.1359]
b attn2 to_out [0.0004 0.0076 0.1335 0.379  0.0006 0.0076 0.02   0.0168]
c attn1 to_q [0.0006 0.0099 0.0199 0.0156 0.0004 0.0098 0.0316 0.0712]
c attn1 to_k [0.0007 0.0118 0.0198 0.0225 0.0005 0.0089 0.0306 0.0537]
c attn1 to_v [0.0007 0.0092 0.0206 0.0225 0.0008 0.0111 0.0537 0.121 ]
c attn1 to_out [0.0007 0.0105 0.0401 0.1215 0.0008 0.0101 0.0217 0.022 ]
c attn2 to_q [0.0005 0.0092 0.0197 0.0208 0.0004 0.0106 0.0326 0.059 ]
c attn2 to_k [0.0006 0.0093 0.0197 0.0239 0.0003 0.0089 0.0901 0.1123]
c attn2 to_v [0.0006 0.0108 0.0199 0.0169 0.0007 0.0085 0.1557 0.2208]
c attn2 to_out [0.0002 0.0093 0.0414 0.1045 0.0005 0.01   0.021  0.0208]
d attn1 to_q [0.0005 0.0126 0.0207 0.0188 0.0005 0.0076 0.0442 0.1125]
d attn1 to_k [0.0006 0.011  0.0186 0.019  0.0006 0.0073 0.0345 0.0888]
d attn1 to_v [0.0006 0.0087 0.0194 0.0189 0.001  0.0089 0.0538 0.1514]
d attn1 to_out [0.0008 0.0117 0.0976 0.2917 0.0008 0.0081 0.0207 0.0153]
d attn2 to_q [0.0007 0.009  0.0202 0.0219 0.0011 0.0084 0.0534 0.1017]
d attn2 to_k [0.0003 0.0118 0.0205 0.0238 0.0005 0.0065 0.1892 0.2698]
d attn2 to_v [0.0005 0.0124 0.0194 0.0212 0.0002 0.005  0.4527 0.5729]
d attn2 to_out [0.0003 0.0099 0.0713 0.2436 0.0005 0.0093 0.0192 0.0196]
e attn1 to_q [0.0006 0.0106 0.0205 0.0204 0.0003 0.0057 0.202  0.3792]
e attn1 to_k [0.0005 0.0128 0.0221 0.0271 0.0003 0.0071 0.1898 0.3395]
e attn1 to_v [0.0008 0.0092 0.0199 0.0176 0.0006 0.0081 0.0567 0.1404]
e attn1 to_out [0.0007 0.0104 0.0564 0.2493 0.0009 0.0075 0.0206 0.017 ]
e attn2 to_q [0.0008 0.0107 0.0199 0.0153 0.0018 0.0072 0.1776 0.2954]
e attn2 to_k [0.0006 0.0114 0.0202 0.0198 0.0018 0.0073 0.3601 0.4001]
e attn2 to_v [0.0004 0.0102 0.0197 0.0248 0.0006 0.0068 0.4247 0.4607]
e attn2 to_out [0.0002 0.0092 0.0762 0.2959 0.0007 0.0088 0.0198 0.0211]

CROSS-FILE EFFECTIVE UPDATE ALIGNMENT
a b global update cosine -1.2e-05
a c global update cosine -1.1e-05
a d global update cosine 2.4e-05
a e global update cosine 4.3e-05
b c global update cosine 0.069209
                 cos  left_cos  right_cos
attn  proj                               
attn1 to_k    0.0847    0.1353     0.2301
      to_out  0.0958    0.2501     0.3347
      to_q    0.0661    0.1313     0.2597
      to_v    0.0831    0.2165     0.3322
attn2 to_k    0.0448    0.1385     0.2620
      to_out  0.0665    0.1328     0.2549
      to_q    0.0398    0.1652     0.2218
      to_v    0.0796    0.1736     0.2672
b d global update cosine 0.286887
                 cos  left_cos  right_cos
attn  proj                               
attn1 to_k    0.3979    0.3873     0.6501
      to_out  0.4058    0.5327     0.7146
      to_q    0.3764    0.4342     0.6825
      to_v    0.4353    0.5477     0.7454
attn2 to_k    0.1745    0.2320     0.4533
      to_out  0.2802    0.3214     0.4976
      to_q    0.2404    0.3030     0.6740
      to_v    0.2528    0.3518     0.4953
b e global update cosine 0.026822
                 cos  left_cos  right_cos
attn  proj                               
attn1 to_k    0.0478    0.0902     0.2430
      to_out  0.0700    0.1034     0.2337
      to_q    0.0231    0.0736     0.2241
      to_v    0.0585    0.1267     0.2808
attn2 to_k    0.0062    0.0754     0.1542
      to_out  0.0118    0.0586     0.1836
      to_q    0.0079    0.0691     0.3654
      to_v    0.0045    0.0422     0.1686
c d global update cosine 0.134654
                 cos  left_cos  right_cos
attn  proj                               
attn1 to_k    0.1206    0.1870     0.2281
      to_out  0.1747    0.3088     0.3829
      to_q    0.1146    0.2288     0.2829
      to_v    0.1209    0.2228     0.3487
attn2 to_k    0.0445    0.1301     0.1658
      to_out  0.1507    0.2949     0.3178
      to_q    0.0537    0.1631     0.2115
      to_v    0.1185    0.3003     0.2502
c e global update cosine 0.018721
                 cos  left_cos  right_cos
attn  proj                               
attn1 to_k    0.0368    0.0839     0.1151
      to_out  0.0551    0.1312     0.1293
      to_q    0.0225    0.0987     0.0805
      to_v    0.0370    0.0827     0.1213
attn2 to_k    0.0021    0.0434     0.0746
      to_out  0.0093    0.0570     0.0596
      to_q    0.0027    0.0724     0.0707
      to_v    0.0037    0.0686     0.0655
d e global update cosine 0.047492
                 cos  left_cos  right_cos
attn  proj                               
attn1 to_k    0.0954    0.1348     0.2229
      to_out  0.1389    0.1825     0.2567
      to_q    0.0565    0.1564     0.2225
      to_v    0.1119    0.2171     0.2620
attn2 to_k    0.0062    0.0696     0.1234
      to_out  0.0198    0.0667     0.1561
      to_q    0.0072    0.0633     0.2571
      to_v    0.0028    0.0681     0.1219

FACTOR ENTRY DISTRIBUTIONS
a A mean -1.6405861e-06 sd 0.014730195 skew -0.00059460703 excess_kurtosis -1.2001534 quantiles [-0.0255 -0.0255 -0.025  -0.0128  0.      0.0127  0.025   0.0255  0.0255]
a B mean 2.8896825e-06 sd 0.0061045694 skew 0.0010156949 excess_kurtosis 0.0018997192 quantiles [-0.0306 -0.0189 -0.0142 -0.0041 -0.      0.0041  0.0142  0.0189  0.0321]
b A mean -3.6178326e-06 sd 0.014890356 skew 0.00041539522 excess_kurtosis -1.1647851 quantiles [-0.0398 -0.0281 -0.0261 -0.0128 -0.      0.0128  0.0261  0.0281  0.0382]
b B mean 1.3622468e-07 sd 0.0014382772 skew -0.0009205629 excess_kurtosis 0.19417334 quantiles [-0.0126 -0.0047 -0.0034 -0.001   0.      0.001   0.0034  0.0047  0.0132]
c A mean 1.9849372e-06 sd 0.021494698 skew -0.0009870313 excess_kurtosis -0.038169384 quantiles [-0.1713 -0.0664 -0.0491 -0.015   0.      0.015   0.049   0.0665  0.2012]
c B mean -5.573836e-07 sd 0.017012058 skew 0.00023852155 excess_kurtosis 0.4120109 quantiles [-0.1269 -0.0571 -0.0411 -0.0109 -0.      0.0109  0.041   0.0571  0.1288]
d A mean -4.839733e-06 sd 0.015801683 skew 0.00016217203 excess_kurtosis -0.91016793 quantiles [-0.0818 -0.0382 -0.0305 -0.0129 -0.      0.0129  0.0305  0.0381  0.0774]
d B mean 6.343894e-07 sd 0.0038108132 skew -0.00017806781 excess_kurtosis 1.30058 quantiles [-0.0545 -0.0144 -0.0093 -0.0024  0.      0.0024  0.0093  0.0143  0.0528]
e A mean -4.736451e-06 sd 0.016214956 skew -4.28666e-05 excess_kurtosis -0.8510425 quantiles [-0.0666 -0.0397 -0.0323 -0.013  -0.      0.013   0.0323  0.0396  0.064 ]
e B mean 1.8876971e-06 sd 0.0040910523 skew 0.0029269753 excess_kurtosis 1.0848808 quantiles [-0.0346 -0.0154 -0.0102 -0.0025  0.      0.0025  0.0103  0.0155  0.0379]

```
````

## Astra, reply 4

```python
import numpy as np,pandas as pd
df=pd.read_pickle("/work/scratch/summary.pkl")
print("AGGREGATE UPDATE ENERGY AND CONCENTRATION")
for f in "abcde":
    z=df[df.file==f]
    print(f,"norm",np.linalg.norm(z.Dnorm),
          "cross/self energy ratio",
          np.sum(z[z.attn=="attn2"].Dnorm**2)/np.sum(z[z.attn=="attn1"].Dnorm**2),
          "norm CV",z.Dnorm.std(ddof=0)/z.Dnorm.mean(),
          "pairs >95% leading energy",int((z.top_energy>.95).sum()),
          "pairs >99% leading energy",int((z.top_energy>.99).sum()))
print("a/d total norm relative difference",
      abs(np.linalg.norm(df[df.file=="a"].Dnorm)/np.linalg.norm(df[df.file=="d"].Dnorm)-1))

# b is the least-moved trained adapter; differences from b are only a
# proxy for training displacements, not exact differences from initialization.
print("\nA-DIFFERENCE FROM b: Frobenius norm and average leading energy fraction")
delta={}
for f in "cde":
    for attn in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out"]:
            keys=sorted([k for k in W if k.startswith(f+"/") and k.endswith("lora_A.weight")
                         and k.split(".")[3:5]==[attn,proj]],key=lambda k:int(k.split(".")[2]))
            mats=[W[k].astype(float)-W["b"+k[1:]].astype(float) for k in keys]
            delta[(f,attn,proj)]=mats
            norms=[];p=[]
            for M in mats:
                s=np.linalg.svd(M,compute_uv=False)
                norms.append(np.linalg.norm(s));p.append(s[0]**2/np.sum(s*s))
            print(f,attn,proj,"global_diff",round(np.linalg.norm(norms),5),"mean_top_fraction",round(np.mean(p),5))
print("\nPOOLED TEXT-INPUT DISPLACEMENT SUBSPACES (all cross K/V A differences)")
bases={}
for f in "cde":
    M=np.concatenate(delta[(f,"attn2","to_k")]+delta[(f,"attn2","to_v")],axis=0)
    _,s,Vh=np.linalg.svd(M,full_matrices=False)
    bases[f]=Vh
    en=s*s/np.sum(s*s)
    print(f,"energy first 1/4/16/64 directions",[round(en[:r].sum(),5) for r in [1,4,16,64]],
          "entropy effective rank",round(np.exp(-np.sum(en*np.log(np.maximum(en,1e-300)))),3))
for f,h in [("c","d"),("c","e"),("d","e")]:
    for r in [1,4,16,64]:
        C=bases[f][:r]@bases[h][:r].T
        print(f,h,"rank",r,"mean squared subspace overlap",round(np.sum(C*C)/r,6),
              "largest canonical cosine",round(np.linalg.svd(C,compute_uv=False)[0],6))

print("\nTRAINED A AND B GLOBAL NORMS")
for f in "abcde":
    g=df[df.file==f]
    print(f,"A",np.linalg.norm(g.Anorm),"B",np.linalg.norm(g.Bnorm))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
AGGREGATE UPDATE ENERGY AND CONCENTRATION
a norm 8.558820856355755 cross/self energy ratio 1.0017110428748843 norm CV 0.0053159745985015255 pairs >95% leading energy 0 pairs >99% leading energy 0
b norm 2.1884159884995524 cross/self energy ratio 0.9795273366096411 norm CV 0.147241490024939 pairs >95% leading energy 4 pairs >99% leading energy 0
c norm 57.22861674686881 cross/self energy ratio 1.6777873830288654 norm CV 0.300510538213531 pairs >95% leading energy 12 pairs >99% leading energy 2
d norm 8.558821045910985 cross/self energy ratio 1.8378126430502162 norm CV 0.4688093996442709 pairs >95% leading energy 27 pairs >99% leading energy 2
e norm 10.000773247719732 cross/self energy ratio 0.7699980962905966 norm CV 0.35850010893799356 pairs >95% leading energy 79 pairs >99% leading energy 28
a/d total norm relative difference 2.2147352951584764e-08

A-DIFFERENCE FROM b: Frobenius norm and average leading energy fraction
c attn1 to_q global_diff 14.78922 mean_top_fraction 0.35252
c attn1 to_k global_diff 13.8085 mean_top_fraction 0.26962
c attn1 to_v global_diff 12.33811 mean_top_fraction 0.38542
c attn1 to_out global_diff 12.93815 mean_top_fraction 0.41452
c attn2 to_q global_diff 14.70427 mean_top_fraction 0.5149
c attn2 to_k global_diff 12.16467 mean_top_fraction 0.48935
c attn2 to_v global_diff 12.72225 mean_top_fraction 0.51362
c attn2 to_out global_diff 12.57532 mean_top_fraction 0.44876
d attn1 to_q global_diff 3.6782 mean_top_fraction 0.48879
d attn1 to_k global_diff 3.27847 mean_top_fraction 0.41418
d attn1 to_v global_diff 3.26013 mean_top_fraction 0.59934
d attn1 to_out global_diff 3.93093 mean_top_fraction 0.59098
d attn2 to_q global_diff 3.64259 mean_top_fraction 0.74293
d attn2 to_k global_diff 3.96328 mean_top_fraction 0.65654
d attn2 to_v global_diff 6.03604 mean_top_fraction 0.82097
d attn2 to_out global_diff 4.61694 mean_top_fraction 0.63426
e attn1 to_q global_diff 7.05167 mean_top_fraction 0.83555
e attn1 to_k global_diff 6.42496 mean_top_fraction 0.54698
e attn1 to_v global_diff 4.457 mean_top_fraction 0.50626
e attn1 to_out global_diff 6.06834 mean_top_fraction 0.49838
e attn2 to_q global_diff 5.53925 mean_top_fraction 0.85863
e attn2 to_k global_diff 5.26297 mean_top_fraction 0.75958
e attn2 to_v global_diff 4.88143 mean_top_fraction 0.80152
e attn2 to_out global_diff 2.9021 mean_top_fraction 0.38337

POOLED TEXT-INPUT DISPLACEMENT SUBSPACES (all cross K/V A differences)
c energy first 1/4/16/64 directions [np.float64(0.10419), np.float64(0.25916), np.float64(0.54975), np.float64(0.83691)] entropy effective rank 82.472
d energy first 1/4/16/64 directions [np.float64(0.4822), np.float64(0.81358), np.float64(0.9117), np.float64(0.97032)] entropy effective rank 8.775
e energy first 1/4/16/64 directions [np.float64(0.41201), np.float64(0.73823), np.float64(0.9019), np.float64(0.97718)] entropy effective rank 11.007
c d rank 1 mean squared subspace overlap 0.331832 largest canonical cosine 0.576049
c d rank 4 mean squared subspace overlap 0.374227 largest canonical cosine 0.847372
c d rank 16 mean squared subspace overlap 0.412025 largest canonical cosine 0.960581
c d rank 64 mean squared subspace overlap 0.346027 largest canonical cosine 0.984534
c e rank 1 mean squared subspace overlap 0.000109 largest canonical cosine 0.010419
c e rank 4 mean squared subspace overlap 0.206972 largest canonical cosine 0.775083
c e rank 16 mean squared subspace overlap 0.266787 largest canonical cosine 0.965143
c e rank 64 mean squared subspace overlap 0.269504 largest canonical cosine 0.986517
d e rank 1 mean squared subspace overlap 0.005371 largest canonical cosine 0.07329
d e rank 4 mean squared subspace overlap 0.216045 largest canonical cosine 0.837142
d e rank 16 mean squared subspace overlap 0.279319 largest canonical cosine 0.984578
d e rank 64 mean squared subspace overlap 0.268392 largest canonical cosine 0.997088

TRAINED A AND B GLOBAL NORMS
a A 35.77418294073493 B 14.825736787263088
b A 36.163155334694494 B 3.493041908490668
c A 52.20265314390634 B 41.315980187351656
d A 38.37643116119634 B 9.255052408687794
e A 39.38011607945751 B 9.935651229360232

```
````

## Astra, reply 5

Diagnoses:
a: not trained | Apparently a synthetic random control, with nonzero random B scaled to match d’s update norm—not an untouched initialization. | 98%
b: stopped early | Likely an early checkpoint of otherwise normal learning, with small but structured updates. | 80%
c: learning rate too high | Likely overly aggressive optimization, producing much larger and more extensively altered weights. | 80%
d: healthy | Best candidate for normal character fine-tuning, although successful generation cannot be verified from weights. | 70%
e: caption problem | Likely trained with substantially different or defective text conditioning, rather than simply too briefly or too aggressively. | 60%

Evidence:

I analyzed the actual updates **BA**, including their singular values, rather than relying solely on factor magnitudes.

| Adapter | Combined update norm¹ | Mean effective rank² | A entries outside initialization bounds |
|---|---:|---:|---:|
| a | 8.558821 | 15.834 | 0% |
| b | 2.188416 | 4.274 | 3.149% |
| c | 57.228617 | 3.758 | 23.721% |
| d | 8.558821 | 3.723 | 8.263% |
| e | 10.000773 | 2.567 | 10.079% |

¹ \(\sqrt{\sum_{\text{240 projections}}\|BA\|_F^2}\).  
² Entropy-based effective rank using normalized squared singular values; maximum 16.

- **a — random control:** A has uniform-distribution excess kurtosis **−1.20015**; B has approximately Gaussian excess kurtosis **0.00190**. Update norms vary by only **0.532%** across projections, and spectra are almost flat. Its total update norm matches d within **2.21×10⁻⁸ relative error**, despite update cosine similarity only **0.000024**. This strongly indicates deliberate randomization and norm matching. Every B is nonzero, so this is **not** the specified pristine zero-B initialization.

- **b — early learning:** Its update norm is **25.6% of d’s**, while its structured spectra distinguish it from random noise. Its A-factor cosine with d is **0.9524**, and its effective-update cosine with d is **0.2869**, the highest between any two adapters. These support related learning with much less accumulated change; a lower-learning-rate run remains an alternative.

- **c — pushed too hard:** Its update norm is **6.69× d’s**. Mean A-factor norm is **3.361**, versus **2.474** for d and the initialization expectation approximately **2.309**. Changes are widespread, not one isolated broken tensor. All values remain finite: this supports aggressive training, **not proof of numerical divergence**.

- **d — normal-run candidate:** Updates are structured and differentiated across modules: cross-attention/self-attention update-energy ratio is **1.838**, versus **1.002** for the random control. Its relationship to b supports a more developed normal run, but does not establish output quality.

- **e — conditioning anomaly:** Compared with d, mean update cosines are **0.0565–0.1389** across self-attention projections, but only **0.0028–0.0198** across cross-attention projections. Using A differences from b as a displacement proxy, dominant pooled text-input directions for d and e have absolute cosine only **0.0733**. Also, **79/240** updates place over 95% of their energy in one singular direction, versus **27/240** for d. This favors altered text conditioning; a conditioning-pipeline bug remains a serious alternative.

These are best-fit diagnoses: endpoint weights cannot uniquely establish learning rate, stopping time, caption contents, or training success.

