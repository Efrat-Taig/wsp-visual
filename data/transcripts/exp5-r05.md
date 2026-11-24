> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp5-r05`

Experiment 5: pupA 3,000 vs 5,000. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T21:41:35Z to 2026-11-19T21:43:38Z (UTC).

Pre-registration: [`data/preregistrations/exp2-7_PREREG.md`](../preregistrations/exp2-7_PREREG.md). Results: [`data/results/exp2-7_results.md`](../results/exp2-7_results.md). Full logs: `logs/exp5-r05/` in the dataset release (see `ARTIFACTS.md`).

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
from collections import Counter

keys = sorted(k[2:] for k in W if k.startswith("x/"))
print("Tensor counts:", Counter(k[:2] for k in W), "matching:", all("y/"+k in W for k in keys))
print("Shapes:", Counter(W["x/"+k].shape for k in keys))
print("Finite:", all(np.isfinite(v).all() for v in W.values()))

for kind in ["lora_A", "lora_B"]:
    ks = [k for k in keys if kind in k]
    x = np.concatenate([W["x/"+k].ravel() for k in ks]).astype(np.float64)
    y = np.concatenate([W["y/"+k].ravel() for k in ks]).astype(np.float64)
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    print(kind, dict(x_norm=nx, y_norm=ny, norm_ratio=ny/nx if nx else None,
                     cosine=np.dot(x,y)/(nx*ny) if nx*ny else None,
                     difference_norm=np.linalg.norm(y-x),
                     exactly_equal_fraction=np.mean(x==y),
                     x_zero_fraction=np.mean(x==0), y_zero_fraction=np.mean(y==0),
                     x_min=x.min(), x_max=x.max(), y_min=y.min(), y_max=y.max()))
    print("Quantiles X:", np.quantile(x,[0,.001,.01,.1,.5,.9,.99,.999,1]))
    print("Quantiles Y:", np.quantile(y,[0,.001,.01,.1,.5,.9,.99,.999,1]))

print("\nPer projection aggregate:")
for attn in ["attn1","attn2"]:
    for proj in ["to_q","to_k","to_v","to_out"]:
        vals=[]
        for kind in ["lora_A","lora_B"]:
            ks=[k for k in keys if "."+attn+"."+proj+"." in k and kind in k]
            x=np.concatenate([W["x/"+k].ravel() for k in ks]).astype(np.float64)
            y=np.concatenate([W["y/"+k].ravel() for k in ks]).astype(np.float64)
            nx,ny=np.linalg.norm(x),np.linalg.norm(y)
            vals.append((kind,nx,ny,ny/nx if nx else None,np.dot(x,y)/(nx*ny) if nx*ny else None,np.linalg.norm(y-x)))
        print(attn,proj,vals)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: Counter({'x/': 480, 'y/': 480}) matching: True
Shapes: Counter({(16, 1536): 240, (1536, 16): 240})
Finite: True
lora_A {'x_norm': np.float64(38.37643116119718), 'y_norm': np.float64(38.8330296561184), 'norm_ratio': np.float64(1.0118978883941372), 'cosine': np.float64(0.9985975133524), 'difference_norm': np.float64(2.0949125050227178), 'exactly_equal_fraction': np.float64(8.477105034722222e-07), 'x_zero_fraction': np.float64(0.0), 'y_zero_fraction': np.float64(0.0), 'x_min': np.float64(-0.08179599791765213), 'x_max': np.float64(0.07739116996526718), 'y_min': np.float64(-0.08855599164962769), 'y_max': np.float64(0.08342908322811127)}
Quantiles X: [-0.0818 -0.0382 -0.0305 -0.0212 -0.      0.0211  0.0305  0.0381  0.0774]
Quantiles Y: [-0.0886 -0.0399 -0.0313 -0.0213 -0.      0.0213  0.0313  0.0398  0.0834]
lora_B {'x_norm': np.float64(9.255052408687982), 'y_norm': np.float64(9.800682594242248), 'norm_ratio': np.float64(1.0589548455762463), 'cosine': np.float64(0.9865441349546), 'difference_norm': np.float64(1.654920887014558), 'exactly_equal_fraction': np.float64(1.6954210069444445e-07), 'x_zero_fraction': np.float64(0.0), 'y_zero_fraction': np.float64(0.0), 'x_min': np.float64(-0.054472703486680984), 'x_max': np.float64(0.05276591703295708), 'y_min': np.float64(-0.056721657514572144), 'y_max': np.float64(0.055087585002183914)}
Quantiles X: [-0.0545 -0.0144 -0.0093 -0.0047  0.      0.0047  0.0093  0.0143  0.0528]
Quantiles Y: [-0.0567 -0.0156 -0.0099 -0.0049  0.      0.0049  0.0099  0.0155  0.0551]

Per projection aggregate:
attn1 to_q [('lora_A', np.float64(13.499145496802182), np.float64(13.627628527215968), np.float64(1.0095178639599243), np.float64(0.9987430294648424), np.float64(0.6920808173499546)), ('lora_B', np.float64(3.268309515301846), np.float64(3.4645277573488333), np.float64(1.060036615604586), np.float64(0.9859606811647786), np.float64(0.5970261280416811))]
attn1 to_k [('lora_A', np.float64(13.351969240344744), np.float64(13.446031100352245), np.float64(1.0070447930424586), np.float64(0.9989534491959774), np.float64(0.6201808163926245)), ('lora_B', np.float64(3.2520906726075323), np.float64(3.4381431081982283), np.float64(1.0572101009230221), np.float64(0.9860608528453488), np.float64(0.588495528067559))]
attn1 to_v [('lora_A', np.float64(13.304358041944283), np.float64(13.409183688522493), np.float64(1.0078790458169968), np.float64(0.9989421664822412), np.float64(0.6232372294580434)), ('lora_B', np.float64(2.873687610415788), np.float64(3.0163008032015437), np.float64(1.04962724280428), np.float64(0.9862817380683025), np.float64(0.5080902866225583))]
attn1 to_out [('lora_A', np.float64(13.592081254979611), np.float64(13.771854616420912), np.float64(1.0132263306898228), np.float64(0.9987141040923811), np.float64(0.7167478337769831)), ('lora_B', np.float64(3.1272682334409327), np.float64(3.3125332926819304), np.float64(1.0592418191889956), np.float64(0.9873205088760175), np.float64(0.5449967040350495))]
attn2 to_q [('lora_A', np.float64(13.257198648954287), np.float64(13.353792825025026), np.float64(1.0072861679626683), np.float64(0.9982420721622509), np.float64(0.7948308130425248)), ('lora_B', np.float64(3.1043053196772594), np.float64(3.343659864367081), np.float64(1.0771040603424622), np.float64(0.9822747188125499), np.float64(0.652118284908013))]
attn2 to_k [('lora_A', np.float64(13.394587638322612), np.float64(13.50931374634946), np.float64(1.0085651093654133), np.float64(0.9987779721041908), np.float64(0.6748467220433257)), ('lora_B', np.float64(3.2825103152595108), np.float64(3.4780782338790193), np.float64(1.0595787674178405), np.float64(0.986171066883975), np.float64(0.5949889944868456))]
attn2 to_v [('lora_A', np.float64(14.371527276851065), np.float64(14.689215009330644), np.float64(1.0221053564008673), np.float64(0.9984625880710577), np.float64(0.8660488769329562)), ('lora_B', np.float64(3.6813224892547622), np.float64(3.86548589349158), np.float64(1.0500264252247293), np.float64(0.9896837460702316), np.float64(0.5722925935917103))]
attn2 to_out [('lora_A', np.float64(13.740041881052601), np.float64(13.979542752743347), np.float64(1.0174308691170013), np.float64(0.9981040903788737), np.float64(0.8863923638423915)), ('lora_B', np.float64(3.5208587607690798), np.float64(3.7335747838128697), np.float64(1.060415948919611), np.float64(0.9874944089137695), np.float64(0.6115797884463203))]

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
threadpool_limits(limits=4)
rows=[]
for k in sorted(k[2:] for k in W if k.startswith("x/") and "lora_A" in k):
    kb=k.replace("lora_A","lora_B")
    ax=W["x/"+k].astype(np.float64); ay=W["y/"+k].astype(np.float64)
    bx=W["x/"+kb].astype(np.float64); by=W["y/"+kb].astype(np.float64)
    def inner(b,a,d,c):
        return np.sum((b.T@d)*(a@c.T))
    xx=inner(bx,ax,bx,ax); yy=inner(by,ay,by,ay); xy=inner(bx,ax,by,ay)
    d2=max(0,xx+yy-2*xy)
    sx=np.linalg.svd(np.linalg.qr(bx,mode="reduced")[1] @ np.linalg.qr(ax.T,mode="reduced")[1].T,compute_uv=False)
    sy=np.linalg.svd(np.linalg.qr(by,mode="reduced")[1] @ np.linalg.qr(ay.T,mode="reduced")[1].T,compute_uv=False)
    dax=ay-ax; dbx=by-bx
    # Exact decomposition: (By-Bx)Ax + Bx(Ay-Ax) + (By-Bx)(Ay-Ax).
    comp=[np.sqrt(max(0,inner(b,a,b,a))) for b,a in [(dbx,ax),(bx,dax),(dbx,dax)]]
    rows.append(dict(block=int(k.split(".")[2]),attn=k.split(".")[3],proj=k.split(".")[4],
        x2=xx,y2=yy,xy=xy,d2=d2,cos=xy/np.sqrt(xx*yy),ratio=np.sqrt(yy/xx),
        A_x2=np.sum(ax*ax),A_y2=np.sum(ay*ay),A_d2=np.sum(dax*dax),A_xd=np.sum(ax*dax),
        B_x2=np.sum(bx*bx),B_y2=np.sum(by*by),B_d2=np.sum(dbx*dbx),B_xd=np.sum(bx*dbx),
        top1_x=sx[0]**2/xx,top1_y=sy[0]**2/yy,top4_x=np.sum(sx[:4]**2)/xx,top4_y=np.sum(sy[:4]**2)/yy,
        stable_rank_x=xx/sx[0]**2,stable_rank_y=yy/sy[0]**2,
        change_B=comp[0],change_A=comp[1],change_interaction=comp[2]))
df=pd.DataFrame(rows)
df.to_pickle("/work/scratch/stats.pkl")
def report(g):
    s=g[["x2","y2","xy","d2","A_x2","A_y2","A_d2","B_x2","B_y2","B_d2"]].sum()
    return pd.Series(dict(X_norm=np.sqrt(s.x2),Y_norm=np.sqrt(s.y2),ratio=np.sqrt(s.y2/s.x2),
         cosine=s.xy/np.sqrt(s.x2*s.y2),change=np.sqrt(s.d2),change_over_X=np.sqrt(s.d2/s.x2),
         X_energy_share=s.x2/df.x2.sum(),change_energy_share=s.d2/df.d2.sum()))
print("Effective BA updates, overall:\n",report(df).to_string())
print("\nBy attention and projection:\n",df.groupby(["attn","proj"]).apply(report,include_groups=False).to_string())
print("\nBy block:\n",df.groupby("block").apply(report,include_groups=False).to_string())
print("\nLargest individual changes:\n",df.sort_values("d2",ascending=False).head(15)[["block","attn","proj","x2","y2","d2","cos","ratio"]].to_string(index=False))
print("\nMatrix-level distributions:\n",df[["cos","ratio","top1_x","top1_y","top4_x","top4_y","stable_rank_x","stable_rank_y"]].describe().to_string())
print("\nInitialization baseline A total squared norm:",len(df)*16/3)
print("Observed A squared norms:",df.A_x2.sum(),df.A_y2.sum())
print("A norm excess ratio:",(df.A_y2.sum()-1280)/(df.A_x2.sum()-1280))
print("B squared norm ratio:",df.B_y2.sum()/df.B_x2.sum())
print("All module growth: A",int((df.A_y2>df.A_x2).sum()),"B",int((df.B_y2>df.B_x2).sum()),"BA",int((df.y2>df.x2).sum()),"of",len(df))
for kind in ["lora_A","lora_B"]:
    x=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("x/") and kind in k]).astype(np.float64)
    y=np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("y/") and kind in k]).astype(np.float64)
    d=y-x
    slope=x@y/(x@x); r=y-slope*x
    print(kind,"Y~s*X slope:",slope,"relative residual norm:",np.linalg.norm(r)/np.linalg.norm(y),
          "delta std:",d.std(),"delta excess kurtosis:",kurtosis(d),"sign match:",np.mean(np.sign(x)==np.sign(y)))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Effective BA updates, overall:
 X_norm                 8.558821
Y_norm                 9.574503
ratio                  1.118671
cosine                 0.982351
change                 1.980947
change_over_X          0.231451
X_energy_share         1.000000
change_energy_share    1.000000

By attention and projection:
                 X_norm    Y_norm     ratio    cosine    change  change_over_X  X_energy_share  change_energy_share
attn  proj                                                                                                        
attn1 to_k    2.441994  2.670379  1.093524  0.981113  0.546343       0.223728        0.081407             0.076065
      to_out  2.781270  3.094966  1.112788  0.985601  0.588476       0.211585        0.105599             0.088249
      to_q    2.694358  2.926974  1.086334  0.982401  0.575926       0.213753        0.099102             0.084526
      to_v    2.203401  2.361601  1.071798  0.984804  0.427990       0.194241        0.066276             0.046679
attn2 to_k    2.789606  3.081153  1.104512  0.981101  0.640220       0.229502        0.106233             0.104451
      to_out  3.389424  3.874152  1.143012  0.981692  0.846032       0.249609        0.156828             0.182401
      to_q    2.567672  2.881625  1.122271  0.968783  0.748678       0.291578        0.090002             0.142838
      to_v    4.645109  5.292515  1.139374  0.986593  1.038422       0.223552        0.294553             0.274791

By block:
          X_norm    Y_norm     ratio    cosine    change  change_over_X  X_energy_share  change_energy_share
block                                                                                                      
0      1.574041  1.779202  1.130340  0.986233  0.345256       0.219344        0.033822             0.030376
1      1.435400  1.612775  1.123572  0.985555  0.313597       0.218474        0.028127             0.025061
2      1.054722  1.080863  1.024785  0.985352  0.184609       0.175031        0.015186             0.008685
3      1.026116  1.104600  1.076486  0.981962  0.216909       0.211388        0.014374             0.011990
4      1.138128  1.188041  1.043855  0.984839  0.208546       0.183236        0.017683             0.011083
5      1.105147  1.169716  1.058426  0.984577  0.209868       0.189900        0.016673             0.011224
6      0.951496  0.996267  1.047054  0.982526  0.187439       0.196994        0.012359             0.008953
7      1.023783  1.092177  1.066805  0.984445  0.198655       0.194040        0.014308             0.010057
8      1.268562  1.347342  1.062102  0.986476  0.228993       0.180514        0.021968             0.013363
9      1.158426  1.241291  1.071532  0.983920  0.230460       0.198942        0.018319             0.013535
10     1.330799  1.415613  1.063731  0.987905  0.229707       0.172608        0.024177             0.013446
11     1.495781  1.612288  1.077890  0.988539  0.262396       0.175424        0.030543             0.017546
12     1.268736  1.351830  1.065494  0.986988  0.227022       0.178936        0.021974             0.013134
13     1.631412  1.732223  1.061794  0.988393  0.275256       0.168723        0.036333             0.019308
14     2.155825  2.306334  1.069815  0.991607  0.325744       0.151099        0.063445             0.027040
15     1.770251  1.923258  1.086432  0.988500  0.318929       0.180160        0.042780             0.025920
16     1.777173  1.929632  1.085787  0.988081  0.324027       0.182327        0.043115             0.026756
17     1.194994  1.334379  1.116640  0.980951  0.283157       0.236952        0.019494             0.020432
18     1.268255  1.432451  1.129466  0.982715  0.299607       0.236235        0.021958             0.022875
19     1.056367  1.145462  1.084341  0.980296  0.235844       0.223260        0.015234             0.014174
20     2.045917  2.325507  1.136657  0.988503  0.433092       0.211686        0.057141             0.047799
21     1.674128  1.973508  1.178828  0.978084  0.484198       0.289224        0.038260             0.059745
22     1.202877  1.333168  1.108316  0.983285  0.265678       0.220869        0.019752             0.017987
23     1.144676  1.293048  1.129619  0.976766  0.301318       0.263234        0.017887             0.023137
24     1.440377  1.911217  1.326887  0.942936  0.732032       0.508222        0.028322             0.136557
25     1.375589  1.551613  1.127963  0.981763  0.329898       0.239823        0.025832             0.027734
26     2.334160  2.734595  1.171554  0.984539  0.598097       0.256236        0.074376             0.091158
27     1.993763  2.312179  1.159706  0.981341  0.522899       0.262268        0.054265             0.069677
28     2.542569  2.921772  1.149142  0.981606  0.645819       0.254003        0.088251             0.106286
29     2.481203  2.775618  1.118658  0.984936  0.542371       0.218592        0.084042             0.074963

Largest individual changes:
  block  attn   proj       x2       y2       d2      cos    ratio
    24 attn2   to_q 0.222653 0.747723 0.244680 0.889283 1.832551
    26 attn2   to_v 2.828359 4.035278 0.189590 0.987769 1.194454
    28 attn2   to_v 2.488853 3.537397 0.178918 0.985340 1.192181
    24 attn2 to_out 0.480970 0.849849 0.102161 0.960884 1.329266
    20 attn2 to_out 2.181634 2.846645 0.094271 0.989948 1.142288
    26 attn2 to_out 1.264440 1.763454 0.090938 0.983414 1.180954
    27 attn2 to_out 0.773585 1.210062 0.087465 0.979924 1.250690
    27 attn2   to_v 1.068419 1.564701 0.087178 0.984537 1.210166
     0 attn1 to_out 1.428981 1.979918 0.078329 0.990038 1.177092
    21 attn2   to_v 0.959496 1.404718 0.075617 0.985651 1.209965
    29 attn1   to_q 1.416137 1.667808 0.071045 0.980232 1.085227
    24 attn1   to_k 0.424223 0.681881 0.068662 0.964456 1.267818
    29 attn2   to_v 1.175483 1.612257 0.068283 0.987704 1.171141
    28 attn2 to_out 0.733601 1.020132 0.063640 0.976838 1.179229
    21 attn2 to_out 0.734622 1.034714 0.061818 0.979249 1.186802

Matrix-level distributions:
               cos       ratio      top1_x      top1_y      top4_x      top4_y  stable_rank_x  stable_rank_y
count  240.000000  240.000000  240.000000  240.000000  240.000000  240.000000     240.000000     240.000000
mean     0.983254    1.093183    0.673721    0.675409    0.905557    0.906808       1.679389       1.676934
std      0.008492    0.073326    0.209234    0.211313    0.092056    0.091328       0.684508       0.682043
min      0.889283    0.956431    0.195187    0.197868    0.625893    0.633964       1.004898       1.003828
25%      0.981907    1.054633    0.506395    0.506254    0.868980    0.866833       1.169469       1.158537
50%      0.984476    1.077851    0.688762    0.693207    0.936127    0.939138       1.451880       1.442570
75%      0.986868    1.108464    0.855089    0.863158    0.979846    0.982375       1.974775       1.975313
max      0.993797    1.832551    0.995126    0.996186    0.998995    0.999196       5.123295       5.053876

Initialization baseline A total squared norm: 1280.0
Observed A squared norms: 1472.7504686700427 1508.0041922729079
A norm excess ratio: 1.1828982510191133
B squared norm ratio: 1.1213853649694139
All module growth: A 236 B 238 BA 238 of 240
lora_A Y~s*X slope: 1.0104787151169 relative residual norm: 0.05294342571385941 delta std: 0.0008625904958226717 delta excess kurtosis: 5.076148358575134 sign match: 0.988134765625
lora_B Y~s*X slope: 1.0447056920849807 relative residual norm: 0.163495167471708 delta std: 0.0006814217824541404 delta excess kurtosis: 3.549542610789011 sign match: 0.9494283040364583

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd
df=pd.read_pickle("/work/scratch/stats.pkl")
for label,g in [
    ("Self-attention",df[df.attn=="attn1"]),
    ("Cross-attention",df[df.attn=="attn2"]),
    ("Blocks 0-19",df[df.block<20]),
    ("Blocks 20-29",df[df.block>=20]),
    ("Cross-attention, blocks 20-29",df[(df.attn=="attn2")&(df.block>=20)])
]:
    print(label,{
        "X_update_energy_percent":100*g.x2.sum()/df.x2.sum(),
        "Y_update_energy_percent":100*g.y2.sum()/df.y2.sum(),
        "difference_energy_percent":100*g.d2.sum()/df.d2.sum(),
        "norm_growth_percent":100*(np.sqrt(g.y2.sum()/g.x2.sum())-1)
    })

# Separate the change parallel to the old effective update from new directions.
xx,yy,xy,dd=[df[c].sum() for c in ["x2","y2","xy","d2"]]
scale=xy/xx
residual2=yy-xy*xy/xx
print("\nEffective update Y = scale * X + orthogonal residual:")
print("scale",scale,"residual norm",np.sqrt(residual2),
      "orthogonal fraction of X-to-Y difference energy",residual2/dd)
print("Mean rank-one and top-four singular-value energy fractions:",
      df[["top1_x","top1_y","top4_x","top4_y"]].mean().to_dict())
print("Energy-weighted fractions:",
      {f"top{k}_{z}":np.sum(df[f"top{k}_{z}"]*df[f"{z}2"])/df[f"{z}2"].sum()
       for k in [1,4] for z in ["x","y"]})
print("\nNorms of exact difference decomposition terms (not orthogonal):",
      {c:np.sqrt(np.sum(df[c]**2)) for c in ["change_B","change_A","change_interaction"]})

# Show how different plausible growth laws produce different step-ratio estimates.
a_excess_x=df.A_x2.sum()-1280
a_excess_y=df.A_y2.sum()-1280
ratios={"B_norm":np.sqrt(df.B_y2.sum()/df.B_x2.sum()),
        "A_initial_variance_subtracted_RMS":np.sqrt(a_excess_y/a_excess_x),
        "BA_norm":np.sqrt(yy/xx)}
print("\nIllustrative step ratios, assuming statistic proportional to steps**p (not identified):")
for stat,r in ratios.items():
    print(stat,"observed ratio",r,
          {f"p={p}":r**(1/p) for p in [1,.5,.25]})
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Self-attention {'X_update_energy_percent': np.float64(35.23840809043518), 'Y_update_energy_percent': np.float64(33.65735590402241), 'difference_energy_percent': np.float64(29.55187755481428), 'norm_growth_percent': np.float64(9.328690988190512)}
Cross-attention {'X_update_energy_percent': np.float64(64.76159190956481), 'Y_update_energy_percent': np.float64(66.3426440959776), 'difference_energy_percent': np.float64(70.4481224451857), 'norm_growth_percent': np.float64(13.22437223319759)}
Blocks 0-19 {'X_update_energy_percent': np.float64(51.18722111122307), 'Y_update_energy_percent': np.float64(47.772786118897166), 'difference_energy_percent': np.float64(34.49566059948948), 'norm_growth_percent': np.float64(8.071654359088921)}
Blocks 20-29 {'X_update_energy_percent': np.float64(48.81277888877692), 'Y_update_energy_percent': np.float64(52.227213881102855), 'difference_energy_percent': np.float64(65.50433940051052), 'norm_growth_percent': np.float64(15.713479779926566)}
Cross-attention, blocks 20-29 {'X_update_energy_percent': np.float64(31.87010194555526), 'Y_update_energy_percent': np.float64(35.94174341331384), 'difference_energy_percent': np.float64(50.35642139643222), 'norm_growth_percent': np.float64(18.79827496767339)}

Effective update Y = scale * X + orthogonal residual:
scale 1.0989273885271054 residual norm 1.7908786449607976 orthogonal fraction of X-to-Y difference energy 0.817309758426768
Mean rank-one and top-four singular-value energy fractions: {'top1_x': 0.6737207526038274, 'top1_y': 0.6754091620235414, 'top4_x': 0.9055569495662188, 'top4_y': 0.9068082546804235}
Energy-weighted fractions: {'top1_x': np.float64(0.8007170060171411), 'top1_y': np.float64(0.8105310513988843), 'top4_x': np.float64(0.9515224746654806), 'top4_y': np.float64(0.95571908389015)}

Norms of exact difference decomposition terms (not orthogonal): {'change_B': np.float64(1.458817513569288), 'change_A': np.float64(0.935694650954278), 'change_interaction': np.float64(0.2211517732209014)}

Illustrative step ratios, assuming statistic proportional to steps**p (not identified):
B_norm observed ratio 1.0589548455762474 {'p=1': np.float64(1.0589548455762474), 'p=0.5': np.float64(1.121385364969414), 'p=0.25': np.float64(1.2575051367675858)}
A_initial_variance_subtracted_RMS observed ratio 1.0876112591450648 {'p=1': np.float64(1.0876112591450648), 'p=0.5': np.float64(1.1828982510191135), 'p=0.25': np.float64(1.3992482722640773)}
BA_norm observed ratio 1.1186707715606243 {'p=1': np.float64(1.1186707715606243), 'p=0.5': np.float64(1.2514242951440426), 'p=0.25': np.float64(1.5660627664767637)}

```
````

## Astra, reply 4

Longer: Y  
Factor: approximately 1.2  
Same run: yes  
Same videos: yes  

Evidence:
These are best guesses about provenance, not uniquely recoverable facts.

- **Longer:** Y has larger B norms (9.80068 versus 9.25505) and effective-update norms, computed from \(BA\) (9.57450 versus 8.55882). Effective-update norms increase in **238/240 projections**. This favors Y being later, although magnitude is not a training clock.
- **Factor:** Approximately **1.2** is a weak estimate. Assuming squared magnitude grows proportionally to steps gives ratios of **1.121** from B, **1.183** from A’s squared norm above its expected initialization baseline, and **1.251** from BA. Different learning-rate schedules or growth laws could substantially change this estimate.
- **Same run:** Flattened X–Y cosine similarities are **0.998598 for A**, **0.986544 for B**, and **0.982351 for BA**. These strongly suggest shared initialization and closely related training history. Successive checkpoints are plausible, but separate branches from a shared checkpoint cannot be excluded.
- **Same videos:** The highly aligned learned updates favor continued training on the same data. However, **no computed statistic establishes video identity**; continuation on different videos could also produce this similarity.

Differences:
- Y mostly strengthens similar updates, but is **not merely a rescaling**: \(\|BA_Y-BA_X\|=1.98095\), or **23.15%** of X’s update norm.
- **70.45%** of squared difference lies in cross-attention; **65.50%** lies in blocks 20–29.
- Cross-attention value projections contain the largest update-energy share: **29.46%** of X’s total. Their aggregate norm grows **13.94%** in Y; cross-attention output projections grow **14.30%**.
- The standout individual change is **block 24, cross-attention to_q**: norm grows **83.26%**, with X–Y cosine **0.88928**.
- Thus the differences concentrate on late-block text conditioning, while affecting self-attention too. Specific subjects, styles, movements, or improvements cannot be identified from these weights alone.

Confidence: 55%

