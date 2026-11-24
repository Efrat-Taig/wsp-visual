> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp1-r02`

Experiment 1: noise LoRA. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T18:08:51Z to 2026-11-19T18:10:15Z (UTC).

Pre-registration: [`data/preregistrations/exp1_PREREG.md`](../preregistrations/exp1_PREREG.md). Results: [`data/results/exp1_results.md`](../results/exp1_results.md). Full logs: `logs/exp1-r02/` in the dataset release (see `ARTIFACTS.md`).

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
````

## Astra, reply 1

```python
import numpy as np
import re
from collections import defaultdict

print("Tensors:", len(W))
print("Total parameters:", sum(x.size for x in W.values()))
print("Shapes:", sorted(set(x.shape for x in W.values())))
print("Nonfinite values:", sum(np.count_nonzero(~np.isfinite(x)) for x in W.values()))

groups = defaultdict(list)
rows = []
for key in sorted(W):
    if ".lora_A.weight" not in key:
        continue
    bkey = key.replace(".lora_A.weight", ".lora_B.weight")
    A = W[key].astype(np.float64)
    B = W[bkey].astype(np.float64)
    m = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)", key)
    if not m:
        print("Unparsed:", key)
        continue
    block, attn, proj = int(m[1]), m[2], m[3]
    # ||BA||_F and its singular values, without forming the 1536 x 1536 matrix.
    _, RA = np.linalg.qr(A.T, mode="reduced")
    _, RB = np.linalg.qr(B, mode="reduced")
    s = np.linalg.svd(RB @ RA.T, compute_uv=False)
    energy = s*s
    upd = np.sqrt(energy.sum())
    row = (block, attn, proj, np.linalg.norm(A), np.linalg.norm(B), upd,
           float(s[0]), float(energy[0]/energy.sum()) if energy.sum() else 0,
           int(np.count_nonzero(B)))
    rows.append(row)
    groups[(attn, proj)].append(row)
    
print("Expected initial A norm:", np.sqrt(16/3))
bound = 1/np.sqrt(1536)
for kind in ["A", "B"]:
    xs = np.concatenate([v.ravel() for k,v in W.items() if f".lora_{kind}.weight" in k])
    print(kind, "count", xs.size, "nonzero", np.count_nonzero(xs),
          "mean", float(xs.mean()), "std", float(xs.std()),
          "min", float(xs.min()), "max", float(xs.max()),
          "norm", float(np.linalg.norm(xs.astype(np.float64))),
          "outside_initial_A_bound_fraction", float(np.mean(np.abs(xs)>bound)))

print("\nGroup summaries: group, pairs, A_norm_mean, B_norm_mean, update_norm_mean/min/max, total_update_energy, mean_top1_energy_fraction")
for g, rr in sorted(groups.items()):
    z = np.array([[r[3],r[4],r[5],r[7]] for r in rr])
    print(g, len(rr), *[round(float(x), 8) for x in
          [z[:,0].mean(), z[:,1].mean(), z[:,2].mean(), z[:,2].min(), z[:,2].max(),
           np.sum(z[:,2]**2), z[:,3].mean()]])
print("\nPer block: block, summed_update_energy, attn1_energy, attn2_energy")
for i in range(30):
    rr = [r for r in rows if r[0] == i]
    print(i, *[round(sum(r[5]**2 for r in rr if a is None or r[1]==a), 8)
               for a in [None, "attn1", "attn2"]])
print("\nTop 20 projections by update norm:")
for r in sorted(rows, key=lambda r:r[5], reverse=True)[:20]:
    print(r)
print("\nBottom 10 projections by update norm:")
for r in sorted(rows, key=lambda r:r[5])[:10]:
    print(r)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480
Total parameters: 11796480
Shapes: [(16, 1536), (1536, 16)]
Nonfinite values: 0
Expected initial A norm: 2.309401076758503
A count 5898240 nonzero 5898240 mean -1.640586106077535e-06 std 0.014730194583535194 min -0.025515515357255936 max 0.025515489280223846 norm 35.77418294073579 outside_initial_A_bound_fraction 0.0
B count 5898240 nonzero 5898240 mean 2.8896824915136676e-06 std 0.006104569416493177 min -0.03057258576154709 max 0.03214859962463379 norm 14.825736787263411 outside_initial_A_bound_fraction 2.6957194010416666e-05

Group summaries: group, pairs, A_norm_mean, B_norm_mean, update_norm_mean/min/max, total_update_energy, mean_top1_energy_fraction
('attn1', 'to_k') 30 2.30834116 0.95643931 0.55196939 0.54575728 0.55987915 9.14038274 0.07979865
('attn1', 'to_out') 30 2.30813536 0.95624358 0.55177805 0.54563079 0.55839303 9.13403218 0.07944157
('attn1', 'to_q') 30 2.30992513 0.95676198 0.55251431 0.54737548 0.55733784 9.15832039 0.07922587
('attn1', 'to_v') 30 2.30834076 0.95769509 0.55264497 0.54738445 0.55786682 9.16266376 0.07939303
('attn2', 'to_k') 30 2.31201601 0.95756517 0.55349577 0.5480807 0.55682238 9.19089232 0.07915788
('attn2', 'to_out') 30 2.30984591 0.95712401 0.55277873 0.54783712 0.56014507 9.16712501 0.07922969
('attn2', 'to_q') 30 2.30747634 0.95669452 0.55180099 0.54513866 0.55909722 9.13487363 0.07887676
('attn2', 'to_v') 30 2.30955418 0.95738042 0.55271143 0.54417093 0.56046385 9.16512442 0.07910879

Per block: block, summed_update_energy, attn1_energy, attn2_energy
0 2.44571345 1.21574401 1.22996944
1 2.44390319 1.2221237 1.22177949
2 2.43658274 1.22671758 1.20986516
3 2.43456544 1.21825038 1.21631506
4 2.44291825 1.22523073 1.21768752
5 2.44457475 1.2206035 1.22397125
6 2.44670825 1.21715117 1.22955708
7 2.42309077 1.21154869 1.21154209
8 2.4412545 1.22193914 1.21931536
9 2.44359821 1.21619646 1.22740175
10 2.43913096 1.21198069 1.22715027
11 2.46306152 1.22715476 1.23590676
12 2.43522627 1.22375826 1.211468
13 2.45449644 1.22175955 1.23273689
14 2.44074375 1.21460123 1.22614252
15 2.44694512 1.22159963 1.22534549
16 2.42050465 1.21012734 1.21037731
17 2.45980542 1.22342511 1.23638031
18 2.43728657 1.21281922 1.22446735
19 2.44414579 1.21690766 1.22723813
20 2.42345718 1.21356914 1.20988804
21 2.4406653 1.21769415 1.22297115
22 2.43973533 1.23036154 1.20937379
23 2.44130965 1.21510466 1.22620499
24 2.44043386 1.22655053 1.21388332
25 2.45723429 1.22949927 1.22773502
26 2.4475434 1.22315593 1.22438747
27 2.44727532 1.2274566 1.21981872
28 2.44741116 1.21709594 1.23031522
29 2.42409293 1.21527252 1.20882041

Top 20 projections by update norm:
(0, 'attn2', 'to_v', np.float64(2.316014945640911), np.float64(0.968265687036335), np.float64(0.560463846868937), 0.15771912833994117, 0.0791905810800185, 24576)
(10, 'attn2', 'to_out', np.float64(2.312850579224537), np.float64(0.9690356115540479), np.float64(0.5601450706456576), 0.15671175190986997, 0.0782712184326102, 24576)
(13, 'attn2', 'to_v', np.float64(2.325363672829112), np.float64(0.9627607238845626), np.float64(0.559900731931047), 0.1572639779613101, 0.07889263165911667, 24576)
(25, 'attn1', 'to_k', np.float64(2.3209837018781436), np.float64(0.9649206940317235), np.float64(0.559879153225269), 0.15959508577517548, 0.08125506364412592, 24576)
(19, 'attn2', 'to_v', np.float64(2.325585245512427), np.float64(0.9619214710312575), np.float64(0.5593451807726639), 0.15776280897470962, 0.07955169899450379, 24576)
(25, 'attn2', 'to_q', np.float64(2.315687643884903), np.float64(0.9660063402124002), np.float64(0.559097223582272), 0.15611223330209378, 0.07796491363662925, 24576)
(27, 'attn1', 'to_out', np.float64(2.3240210483284454), np.float64(0.9615774532030972), np.float64(0.5583930260114288), 0.1567073178774703, 0.07875870813576867, 24576)
(3, 'attn1', 'to_out', np.float64(2.30743358691567), np.float64(0.9669920334875203), np.float64(0.5582010223462974), 0.15594174815184372, 0.07804472269284726, 24576)
(25, 'attn1', 'to_v', np.float64(2.3129414516251416), np.float64(0.9644108966168556), np.float64(0.5578668226840832), 0.15905621605719084, 0.08129058050731794, 24576)
(15, 'attn1', 'to_k', np.float64(2.315509619167845), np.float64(0.9630372264303744), np.float64(0.5575641244015421), 0.15975958471122897, 0.08210019750725113, 24576)
(22, 'attn1', 'to_q', np.float64(2.320251825603132), np.float64(0.9608086421902986), np.float64(0.5573378403564951), 0.15710157734587843, 0.0794555119391026, 24576)
(17, 'attn2', 'to_v', np.float64(2.3093734703654616), np.float64(0.9651670421539877), np.float64(0.5572886144850162), 0.15672583213571392, 0.07908986385611243, 24576)
(7, 'attn2', 'to_q', np.float64(2.3097367017634163), np.float64(0.9648273210813776), np.float64(0.5571991578844053), 0.1549944477931818, 0.07737690948492848, 24576)
(6, 'attn2', 'to_v', np.float64(2.308125334088821), np.float64(0.9653346640690762), np.float64(0.5571471528348967), 0.1547476345219634, 0.07714507528416417, 24576)
(26, 'attn1', 'to_v', np.float64(2.3172547531339758), np.float64(0.9616961480763677), np.float64(0.5570507964975652), 0.1563041189518267, 0.07873199322921344, 24576)
(8, 'attn2', 'to_k', np.float64(2.3189827270974033), np.float64(0.9605210417293358), np.float64(0.5568223754833006), 0.1578364226205408, 0.0803491155436902, 24576)
(2, 'attn2', 'to_k', np.float64(2.3227656968746344), np.float64(0.9595502579906088), np.float64(0.5568138586366622), 0.1595603986285964, 0.08211644760596168, 24576)
(9, 'attn2', 'to_k', np.float64(2.306187049309449), np.float64(0.9656989373720118), np.float64(0.5565949956654102), 0.15891786066329341, 0.08152049825446718, 24576)
(11, 'attn1', 'to_v', np.float64(2.3129938948105164), np.float64(0.9625512539206191), np.float64(0.5565677917811781), 0.15582566586015462, 0.0783866026185275, 24576)
(26, 'attn1', 'to_q', np.float64(2.311963546896354), np.float64(0.9626213777102238), np.float64(0.5565518059233704), 0.15629452327653426, 0.07886355090516635, 24576)

Bottom 10 projections by update norm:
(7, 'attn2', 'to_v', np.float64(2.294774728930359), np.float64(0.948988591638948), np.float64(0.5441709288126196), 0.1532883752216995, 0.07935015296658994, 24576)
(2, 'attn2', 'to_q', np.float64(2.301324369355215), np.float64(0.9479063470078007), np.float64(0.5451386576281967), 0.15259679804275672, 0.07835683415231649, 24576)
(7, 'attn1', 'to_out', np.float64(2.297214438548662), np.float64(0.9498201069616764), np.float64(0.5456307923153422), 0.15385458513023578, 0.07951025459062731, 24576)
(9, 'attn1', 'to_k', np.float64(2.307777284347502), np.float64(0.9456778589773644), np.float64(0.5457572839008067), 0.15415592294776412, 0.07978501850990598, 24576)
(16, 'attn2', 'to_q', np.float64(2.2975525086835225), np.float64(0.9515660991596803), np.float64(0.5462475200916675), 0.15569557998266967, 0.0812406913575575, 24576)
(16, 'attn2', 'to_v', np.float64(2.29797497929099), np.float64(0.9510841390584382), np.float64(0.5463767469135382), 0.15343042674752952, 0.0788566947539993, 24576)
(29, 'attn2', 'to_v', np.float64(2.2993325266145295), np.float64(0.9515877874563206), np.float64(0.5468089139394787), 0.15272825716326408, 0.0780131151970378, 24576)
(20, 'attn1', 'to_out', np.float64(2.3048877298603956), np.float64(0.9499793879550866), np.float64(0.5469692996921153), 0.15049334968098307, 0.07570223747466977, 24576)
(15, 'attn1', 'to_out', np.float64(2.3078477533913246), np.float64(0.9482334899936471), np.float64(0.5470882215782249), 0.15182895936825785, 0.07701840157911785, 24576)
(22, 'attn2', 'to_q', np.float64(2.300373278944982), np.float64(0.9516257470870252), np.float64(0.5471271169835737), 0.15537253370607762, 0.08064399162930429, 24576)

```
````

## Astra, reply 2

```python
import numpy as np
from scipy import stats

keys = sorted(k for k in W if ".lora_A.weight" in k)
AA = np.stack([W[k].astype(np.float64) for k in keys])
BB = np.stack([W[k.replace(".lora_A.weight", ".lora_B.weight")].astype(np.float64) for k in keys])
a, b = AA.ravel(), BB.ravel()
bound = 1/np.sqrt(1536)
print("A vs initialization:")
print("Uniform KS:", stats.kstest((a/bound+1)/2, "uniform"))
print("Mean, variance, excess kurtosis:", a.mean(), a.var(), stats.kurtosis(a))
print("Expected variance and excess kurtosis:", 1/(3*1536), -1.2)
print("Fraction within 1e-5 of either support edge:", np.mean(bound-np.abs(a)<1e-5),
      "expected:", 1e-5/bound)

print("\nB Gaussian diagnostics:")
sd = np.sqrt(np.mean(b*b))
print("RMS:", sd, "mean z:", b.mean()/(sd/np.sqrt(b.size)))
print("Skewness, excess kurtosis:", stats.skew(b), stats.kurtosis(b))
print("Normal KS (fitted scale; descriptive p-value):", stats.kstest(b/sd, "norm"))
print("Quantiles standardized:", np.quantile(b/sd, [0.0001,.001,.01,.1,.25,.5,.75,.9,.99,.999,.9999]))
print("Tail fractions and Gaussian expectations:")
for t in [1,2,3,4,5]:
    print(t, np.mean(np.abs(b)>t*sd), 2*stats.norm.sf(t))
print("Per-tensor B RMS min/mean/max/CV:",
      np.sqrt(np.mean(BB**2, axis=(1,2))).min(),
      np.sqrt(np.mean(BB**2, axis=(1,2))).mean(),
      np.sqrt(np.mean(BB**2, axis=(1,2))).max(),
      np.std(np.sqrt(np.mean(BB**2, axis=(1,2))))/np.mean(np.sqrt(np.mean(BB**2, axis=(1,2)))))
print("IID Gaussian expected RMS CV:", 1/np.sqrt(2*1536*16))

print("\nIndependence diagnostics (correlations, nominal SE):")
bt = BB.transpose(0,2,1)
for label, x,y in [
    ("B adjacent output coordinates",BB[:,:-1,:],BB[:,1:,:]),
    ("B adjacent rank coordinates",BB[:,:,:-1],BB[:,:,1:]),
    ("B corresponding coordinates, adjacent tensors",BB[:-1],BB[1:]),
    ("A vs B transpose",AA,bt),
    ("A^2 vs B^2 transpose",AA**2,bt**2),
]:
    print(label, np.corrcoef(x.ravel(),y.ravel())[0,1], 1/np.sqrt(x.size))

def spectral_summary(A,B):
    ga = A @ A.T
    gb = B.T @ B
    L = np.linalg.cholesky(ga)
    ev = np.linalg.eigvalsh(L.T @ gb @ L)
    return np.array([np.sqrt(ev.sum()), ev[-1]/ev.sum(),
                     ev.sum()**2/(ev@ev), np.sqrt(ev[-1]/ev[0])])
actual=np.array([spectral_summary(A,B) for A,B in zip(AA,BB)])
rng=np.random.default_rng(43622)
null=np.array([spectral_summary(rng.uniform(-bound,bound,(16,1536)),
                               rng.normal(0,sd,(1536,16))) for _ in range(240)])
print("\nActual versus IID uniform-A / Gaussian-B control, 240 pairs:")
for j,name in enumerate(["update Frobenius norm","top singular energy fraction",
                         "effective rank (participation ratio)","condition number"]):
    print(name, "actual mean/std:",actual[:,j].mean(),actual[:,j].std(),
          "null mean/std:",null[:,j].mean(),null[:,j].std(),
          "two-sample KS:",stats.ks_2samp(actual[:,j],null[:,j]))
print("Total update norm:", np.linalg.norm(actual[:,0]))
print("Update entry RMS across all matrices:", np.linalg.norm(actual[:,0])/np.sqrt(240*1536**2))
print("Self vs cross energy:")
for attn in ["attn1","attn2"]:
    e=sum(actual[i,0]**2 for i,k in enumerate(keys) if "."+attn+"." in k)
    print(attn,e,e/np.sum(actual[:,0]**2))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
A vs initialization:
Uniform KS: KstestResult(statistic=np.float64(0.0002851105329754744), pvalue=np.float64(0.7236877801712822), statistic_location=np.float64(0.2171411047448023), statistic_sign=np.int8(1))
Mean, variance, excess kurtosis: -1.6405854710516135e-06 0.00021697864942795417 -1.200153501136518
Expected variance and excess kurtosis: 0.00021701388888888888 -1.2
Fraction within 1e-5 of either support edge: 0.0003936767578125 expected: 0.0003919183588453085

B Gaussian diagnostics:
RMS: 0.006104569822643046 mean z: 1.1496251247418614
Skewness, excess kurtosis: 0.0010157520371791204 0.0019000796302748313
Normal KS (fitted scale; descriptive p-value): KstestResult(statistic=np.float64(0.00039816094230044063), pvalue=np.float64(0.30700150352175914), statistic_location=np.float64(-0.4950609012899904), statistic_sign=np.int8(-1))
Quantiles standardized: [-3.7088 -3.0897 -2.3264 -1.2804 -0.6739 -0.0001  0.6746  1.2826  2.3265  3.0978  3.7151]
Tail fractions and Gaussian expectations:
1 0.31716156005859375 0.31731050786291415
2 0.04554511176215278 0.04550026389635839
3 0.0027006361219618054 0.0026997960632601866
4 6.0356987847222225e-05 6.334248366623973e-05
5 3.390842013888889e-07 5.733031437583866e-07
Per-tensor B RMS min/mean/max/CV: 0.006032365144641175 0.0061045112320945154 0.006181361434617879 0.00438131393936062
IID Gaussian expected RMS CV: 0.004510548978043952

Independence diagnostics (correlations, nominal SE):
B adjacent output coordinates -0.0006511790589722539 0.0004118890039493355
B adjacent rank coordinates 0.0004210383173415125 0.00042525863589985727
B corresponding coordinates, adjacent tensors 0.0005876646811700287 0.0004126154164217549
A vs B transpose -0.0002911590294419154 0.0004117549036677577
A^2 vs B^2 transpose -0.0003589177021143712 0.0004117549036677577

Actual versus IID uniform-A / Gaussian-B control, 240 pairs:
update Frobenius norm actual mean/std: 0.5524617045496172 0.0029368723880306177 null mean/std: 0.5525258230080374 0.002970643047054545 two-sample KS: KstestResult(statistic=np.float64(0.05833333333333335), pvalue=np.float64(0.8099318980392342), statistic_location=np.float64(0.5545364617818254), statistic_sign=np.int8(1))
top singular energy fraction actual mean/std: 0.07927903071028844 0.0021303054681092487 null mean/std: 0.07925621708317462 0.001979213894744863 two-sample KS: KstestResult(statistic=np.float64(0.0708333333333333), pvalue=np.float64(0.5847340185755053), statistic_location=np.float64(0.08048725701965277), statistic_sign=np.int8(-1))
effective rank (participation ratio) actual mean/std: 15.671830494909248 0.04045671488772222 null mean/std: 15.669706249236464 0.03937922539096211 two-sample KS: KstestResult(statistic=np.float64(0.10000000000000003), pvalue=np.float64(0.18148826881636262), statistic_location=np.float64(15.661074958992554), statistic_sign=np.int8(-1))
condition number actual mean/std: 1.285417864100465 0.02648964703819921 null mean/std: 1.287325520840436 0.02610936732920673 two-sample KS: KstestResult(statistic=np.float64(0.10833333333333328), pvalue=np.float64(0.11962891892810316), statistic_location=np.float64(1.2862236846520672), statistic_sign=np.int8(1))
Total update norm: 8.558820856355746
Update entry RMS across all matrices: 0.00035968067100519214
Self vs cross energy:
attn1 36.5953990771728 0.49957260492692646
attn2 36.65801537401731 0.5004273950730735

```
````

## Astra, reply 3

Learned: no

P(learned): 1%

Evidence: The adapter is nonzero, but closely matches a **random-noise control**, not data-dependent learning:
- All 5,898,240 A entries remain within the initialization bounds. Their distribution matches the specified uniform initialization: KS statistic **0.000285**, p = **0.724**; excess kurtosis **−1.20015**, versus **−1.2** expected.
- B is approximately independent, zero-mean Gaussian noise with standard deviation **0.00610457**. Skewness is **0.00102**, excess kurtosis **0.00190**, and the fitted-normal KS statistic is **0.000398**. Tested coordinate and A–B correlations are consistent with zero.
- Across tensors, B’s RMS coefficient of variation is **0.004381**, versus **0.004511** expected for independent Gaussian noise.
- Simulated random adapters reproduce the update spectra: mean effective rank **15.6718** observed versus **15.6697** simulated; largest singular component carries **7.9279%** versus **7.9256%** of update energy.

These are strong indications of randomized B with initialization-like A. They are not mathematical proof that no training occurred.

What was learned: nothing

Training: Most consistent with a synthetic random perturbation rather than meaningful fine-tuning. No defensible training-step count or learning rate can be recovered. The actual perturbation has combined Frobenius norm **8.5588**, with per-projection norms **0.55246 ± 0.00294** and update-entry RMS **0.00035968**. Its strength relative to the base weights or its effect on videos is unknown.

Changes are essentially uniform: self-attention receives **49.957%** of squared update norm, cross-attention **50.043%**. Block 11 has the largest summed squared norm (**2.4631**), block 16 the smallest (**2.4205**); this small spread is consistent with random variation, not selective learning.

Confidence: 99%

