> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `scal-r01`

Part 2: scaled adapter. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-24T09:04:36Z to 2026-11-24T09:05:59Z (UTC).

Pre-registration: [`data/preregistrations/damage_and_scaled_PREREG.md`](../preregistrations/damage_and_scaled_PREREG.md). Results: [`data/results/damage_and_scaled_results.md`](../results/damage_and_scaled_results.md). Full logs: `logs/scal-r01/` in the dataset release (see `ARTIFACTS.md`).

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
training)? Were they trained on the same videos? Are they the same adapter at a different strength? What differs between what they changed? Work from computations on
the weights and quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Longer: <X, Y, or same>
Factor: <how many times as many training steps the longer one had, e.g. 1.5; 1 if the same>
Same run: <yes or no>
Same videos: <yes or no>
Same adapter, different strength: <yes or no>
Evidence: <the computations and numbers that decide each of the five lines above>
Differences: <what differs between what they changed, as specifically as the weights allow>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import defaultdict

names = sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k)
print("Tensor counts:", {p: sum(k.startswith(p+"/") for k in W) for p in ("x","y")})
print("Matched projection pairs:", len(names))
print("All keys match:", {k[2:] for k in W if k.startswith("x/")} == {k[2:] for k in W if k.startswith("y/")})

stats = defaultdict(lambda: np.zeros(12, dtype=np.float64))
rows = []
for n in names:
    bn = n.replace(".lora_A.", ".lora_B.")
    ax, ay = (W[p+"/"+n].astype(np.float64) for p in ("x","y"))
    bx, by = (W[p+"/"+bn].astype(np.float64) for p in ("x","y"))
    aa = [np.sum(a*a) for a in (ax,ay)]
    bb = [np.sum(b*b) for b in (bx,by)]
    da, db = np.sum((ax-ay)**2), np.sum((bx-by)**2)
    nx = np.sum((bx.T@bx)*(ax@ax.T))
    ny = np.sum((by.T@by)*(ay@ay.T))
    dot = np.sum((bx.T@by)*(ax@ay.T))
    vals = np.array(aa+bb+[da,db,np.sum(ax*ay),np.sum(bx*by),nx,ny,dot,ax.size])
    group = ".".join(n.split(".")[3:5])
    stats["ALL"] += vals
    stats[group] += vals
    rows.append((n, np.sqrt(nx),np.sqrt(ny),dot/np.sqrt(nx*ny) if nx*ny else np.nan,
                 np.sqrt(da),np.sqrt(db),np.count_nonzero(ax!=ay),np.count_nonzero(bx!=by)))
for group, s in sorted(stats.items()):
    a,b,c,d,da,db,ad,bd,nx,ny,dot,num = s
    print(group, dict(A_norm_x=np.sqrt(a),A_norm_y=np.sqrt(b),
        B_norm_x=np.sqrt(c),B_norm_y=np.sqrt(d), A_diff=np.sqrt(da),B_diff=np.sqrt(db),
        A_cos=ad/np.sqrt(a*b) if a*b else np.nan,B_cos=bd/np.sqrt(c*d) if c*d else np.nan,
        update_norm_x=np.sqrt(nx),update_norm_y=np.sqrt(ny),
        update_cos=dot/np.sqrt(nx*ny) if nx*ny else np.nan,
        best_y_over_x=dot/nx if nx else np.nan,
        residual_y_fraction=np.sqrt(max(0,ny-dot*dot/nx)/ny) if nx*ny else np.nan))
print("Per-projection columns: name, update norms X/Y, update cosine, A/B difference norms, A/B unequal counts")
for row in rows[::10]:
    print(row)
for p in ("x","y"):
    for part in ("A","B"):
        arrays = [W[p+"/"+n.replace(".lora_A.",".lora_"+part+".")].ravel() for n in names]
        z = np.concatenate(arrays)
        print(p,part,"min/max",float(z.min()),float(z.max()),"mean/std",float(z.mean()),float(z.std()),
              "zero fraction",float(np.mean(z==0)),"quantiles",np.quantile(z,[.001,.01,.1,.5,.9,.99,.999]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensor counts: {'x': 480, 'y': 480}
Matched projection pairs: 240
All keys match: True
ALL {'A_norm_x': np.float64(38.376431161196365), 'A_norm_y': np.float64(38.376431161196365), 'B_norm_x': np.float64(9.255052408687801), 'B_norm_y': np.float64(18.510104817375602), 'A_diff': np.float64(0.0), 'B_diff': np.float64(9.255052408687801), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(8.55882104591098), 'update_norm_y': np.float64(17.11764209182196), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
attn1.to_k {'A_norm_x': np.float64(13.35196924034468), 'A_norm_y': np.float64(13.35196924034468), 'B_norm_x': np.float64(3.2520906726075216), 'B_norm_y': np.float64(6.504181345215043), 'A_diff': np.float64(0.0), 'B_diff': np.float64(3.2520906726075216), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(2.4419939304447014), 'update_norm_y': np.float64(4.883987860889403), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
attn1.to_out {'A_norm_x': np.float64(13.592081254979544), 'A_norm_y': np.float64(13.592081254979544), 'B_norm_x': np.float64(3.1272682334409225), 'B_norm_y': np.float64(6.254536466881845), 'A_diff': np.float64(0.0), 'B_diff': np.float64(3.1272682334409225), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(2.781270350511789), 'update_norm_y': np.float64(5.562540701023578), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
attn1.to_q {'A_norm_x': np.float64(13.499145496802115), 'A_norm_y': np.float64(13.499145496802115), 'B_norm_x': np.float64(3.268309515301835), 'B_norm_y': np.float64(6.53661903060367), 'A_diff': np.float64(0.0), 'B_diff': np.float64(3.268309515301835), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(2.694357992423264), 'update_norm_y': np.float64(5.388715984846528), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
attn1.to_v {'A_norm_x': np.float64(13.304358041944225), 'A_norm_y': np.float64(13.304358041944225), 'B_norm_x': np.float64(2.8736876104157796), 'B_norm_y': np.float64(5.747375220831559), 'A_diff': np.float64(0.0), 'B_diff': np.float64(2.8736876104157796), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(2.2034005894486315), 'update_norm_y': np.float64(4.406801178897263), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
attn2.to_k {'A_norm_x': np.float64(13.394587638322548), 'A_norm_y': np.float64(13.394587638322548), 'B_norm_x': np.float64(3.282510315259499), 'B_norm_y': np.float64(6.565020630518998), 'A_diff': np.float64(0.0), 'B_diff': np.float64(3.282510315259499), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(2.789606364186734), 'update_norm_y': np.float64(5.579212728373468), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
attn2.to_out {'A_norm_x': np.float64(13.740041881052537), 'A_norm_y': np.float64(13.740041881052537), 'B_norm_x': np.float64(3.5208587607690673), 'B_norm_y': np.float64(7.041717521538135), 'A_diff': np.float64(0.0), 'B_diff': np.float64(3.5208587607690673), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(3.3894243304189553), 'update_norm_y': np.float64(6.778848660837911), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(1.2434810281097026e-08)}
attn2.to_q {'A_norm_x': np.float64(13.257198648954226), 'A_norm_y': np.float64(13.257198648954226), 'B_norm_x': np.float64(3.1043053196772497), 'B_norm_y': np.float64(6.208610639354499), 'A_diff': np.float64(0.0), 'B_diff': np.float64(3.1043053196772497), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(2.5676718524805047), 'update_norm_y': np.float64(5.135343704961009), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
attn2.to_v {'A_norm_x': np.float64(14.371527276851003), 'A_norm_y': np.float64(14.371527276851003), 'B_norm_x': np.float64(3.6813224892547494), 'B_norm_y': np.float64(7.362644978509499), 'A_diff': np.float64(0.0), 'B_diff': np.float64(3.6813224892547494), 'A_cos': np.float64(1.0), 'B_cos': np.float64(1.0), 'update_norm_x': np.float64(4.645109226625195), 'update_norm_y': np.float64(9.29021845325039), 'update_cos': np.float64(1.0), 'best_y_over_x': np.float64(2.0), 'residual_y_fraction': np.float64(0.0)}
Per-projection columns: name, update norms X/Y, update cosine, A/B difference norms, A/B unequal counts
('transformer.blocks.0.attn1.to_k.lora_A.weight', np.float64(0.30398203188883494), np.float64(0.6079640637776699), np.float64(1.0), np.float64(0.0), np.float64(0.4504370168157069), np.int64(0), np.int64(24576))
('transformer.blocks.1.attn1.to_q.lora_A.weight', np.float64(0.48371620726679326), np.float64(0.9674324145335865), np.float64(1.0), np.float64(0.0), np.float64(0.5764746414877263), np.int64(0), np.int64(24576))
('transformer.blocks.10.attn2.to_k.lora_A.weight', np.float64(0.476644188243829), np.float64(0.953288376487658), np.float64(1.0), np.float64(0.0), np.float64(0.5902711101579563), np.int64(0), np.int64(24576))
('transformer.blocks.11.attn2.to_q.lora_A.weight', np.float64(0.5197622555514954), np.float64(1.0395245111029907), np.float64(1.0), np.float64(0.0), np.float64(0.580928182262245), np.int64(0), np.int64(24576))
('transformer.blocks.13.attn1.to_k.lora_A.weight', np.float64(0.37811858239396223), np.float64(0.7562371647879245), np.float64(1.0), np.float64(0.0), np.float64(0.5763978890962163), np.int64(0), np.int64(24576))
('transformer.blocks.14.attn1.to_q.lora_A.weight', np.float64(0.4074121876139337), np.float64(0.8148243752278674), np.float64(1.0), np.float64(0.0), np.float64(0.6017461909180575), np.int64(0), np.int64(24576))
('transformer.blocks.15.attn2.to_k.lora_A.weight', np.float64(0.6345731421463279), np.float64(1.2691462842926557), np.float64(1.0), np.float64(0.0), np.float64(0.687167118975649), np.int64(0), np.int64(24576))
('transformer.blocks.16.attn2.to_q.lora_A.weight', np.float64(0.590381660515032), np.float64(1.180763321030064), np.float64(1.0), np.float64(0.0), np.float64(0.6334603789482042), np.int64(0), np.int64(24576))
('transformer.blocks.18.attn1.to_k.lora_A.weight', np.float64(0.3516779363021809), np.float64(0.7033558726043618), np.float64(1.0), np.float64(0.0), np.float64(0.551980178116298), np.int64(0), np.int64(24576))
('transformer.blocks.19.attn1.to_q.lora_A.weight', np.float64(0.36210300683037716), np.float64(0.7242060136607543), np.float64(1.0), np.float64(0.0), np.float64(0.5530321935205951), np.int64(0), np.int64(24576))
('transformer.blocks.2.attn2.to_k.lora_A.weight', np.float64(0.45970692163896776), np.float64(0.9194138432779355), np.float64(1.0), np.float64(0.0), np.float64(0.5840959026421143), np.int64(0), np.int64(24576))
('transformer.blocks.20.attn2.to_q.lora_A.weight', np.float64(0.4689867303181863), np.float64(0.9379734606363725), np.float64(1.0), np.float64(0.0), np.float64(0.5961591538329494), np.int64(0), np.int64(24576))
('transformer.blocks.22.attn1.to_k.lora_A.weight', np.float64(0.39226641231981424), np.float64(0.7845328246396285), np.float64(1.0), np.float64(0.0), np.float64(0.607707950876063), np.int64(0), np.int64(24576))
('transformer.blocks.23.attn1.to_q.lora_A.weight', np.float64(0.40341584382961443), np.float64(0.8068316876592289), np.float64(1.0), np.float64(0.0), np.float64(0.6195825504490401), np.int64(0), np.int64(24576))
('transformer.blocks.24.attn2.to_k.lora_A.weight', np.float64(0.43711253066973704), np.float64(0.8742250613394741), np.float64(1.0), np.float64(0.0), np.float64(0.5217643968672591), np.int64(0), np.int64(24576))
('transformer.blocks.25.attn2.to_q.lora_A.weight', np.float64(0.5093587190635761), np.float64(1.0187174381271522), np.float64(1.0), np.float64(0.0), np.float64(0.5244124307013357), np.int64(0), np.int64(24576))
('transformer.blocks.27.attn1.to_k.lora_A.weight', np.float64(0.6454256797412937), np.float64(1.2908513594825874), np.float64(1.0), np.float64(0.0), np.float64(0.7745533834118595), np.int64(0), np.int64(24576))
('transformer.blocks.28.attn1.to_q.lora_A.weight', np.float64(0.9264292708806439), np.float64(1.8528585417612877), np.float64(1.0), np.float64(0.0), np.float64(0.874404947488044), np.int64(0), np.int64(24576))
('transformer.blocks.29.attn2.to_k.lora_A.weight', np.float64(0.6064001927862652), np.float64(1.2128003855725304), np.float64(1.0), np.float64(0.0), np.float64(0.6713184477457294), np.int64(0), np.int64(24576))
('transformer.blocks.3.attn2.to_q.lora_A.weight', np.float64(0.29992096191440304), np.float64(0.5998419238288061), np.float64(1.0), np.float64(0.0), np.float64(0.45213913253039206), np.int64(0), np.int64(24576))
('transformer.blocks.5.attn1.to_k.lora_A.weight', np.float64(0.34015610516399925), np.float64(0.6803122103279985), np.float64(1.0), np.float64(0.0), np.float64(0.5190391801562815), np.int64(0), np.int64(24576))
('transformer.blocks.6.attn1.to_q.lora_A.weight', np.float64(0.30579692070201947), np.float64(0.6115938414040389), np.float64(1.0), np.float64(0.0), np.float64(0.4964835987748509), np.int64(0), np.int64(24576))
('transformer.blocks.7.attn2.to_k.lora_A.weight', np.float64(0.29514579552572096), np.float64(0.5902915910514419), np.float64(1.0), np.float64(0.0), np.float64(0.46265128256748095), np.int64(0), np.int64(24576))
('transformer.blocks.8.attn2.to_q.lora_A.weight', np.float64(0.4466061257536726), np.float64(0.8932122515073452), np.float64(1.0), np.float64(0.0), np.float64(0.5634138445540576), np.int64(0), np.int64(24576))
x A min/max -0.08179599791765213 0.07739116996526718 mean/std -4.839732810069108e-06 0.01580168306827545 zero fraction 0.0 quantiles [-0.0382 -0.0305 -0.0212 -0.      0.0211  0.0305  0.0381]
x B min/max -0.054472703486680984 0.05276591703295708 mean/std 6.343893801386002e-07 0.003810813184827566 zero fraction 0.0 quantiles [-0.0144 -0.0093 -0.0047  0.      0.0047  0.0093  0.0143]
y A min/max -0.08179599791765213 0.07739116996526718 mean/std -4.839732810069108e-06 0.01580168306827545 zero fraction 0.0 quantiles [-0.0382 -0.0305 -0.0212 -0.      0.0211  0.0305  0.0381]
y B min/max -0.10894540697336197 0.10553183406591415 mean/std 1.2687787602772005e-06 0.007621626369655132 zero fraction 0.0 quantiles [-0.0288 -0.0186 -0.0094  0.      0.0094  0.0186  0.0286]

```
````

## Astra, reply 2

```python
import numpy as np
from collections import defaultdict

names = sorted(k[2:] for k in W if k.startswith("x/") and ".lora_A." in k)
count_A = count_B = mismatch_A = mismatch_scaled_B = 0
max_A_error = max_B_error = 0.0
outside = 0
bound = 1 / np.sqrt(1536)
energy_group = defaultdict(float)
energy_layer = defaultdict(float)
projection_energy = []
for n in names:
    bn = n.replace(".lora_A.", ".lora_B.")
    ax, ay = W["x/"+n], W["y/"+n]
    bx, by = W["x/"+bn], W["y/"+bn]
    count_A += ax.size
    count_B += bx.size
    mismatch_A += np.count_nonzero(ax != ay)
    mismatch_scaled_B += np.count_nonzero(by != np.float32(2)*bx)
    max_A_error = max(max_A_error, float(np.max(np.abs(ay.astype(float)-ax))))
    max_B_error = max(max_B_error, float(np.max(np.abs(by.astype(float)-2*bx.astype(float)))))
    outside += np.count_nonzero(np.abs(ax) > bound)
    a, b = ax.astype(float), bx.astype(float)
    energy = float(np.sum((b.T@b)*(a@a.T)))
    parts = n.split(".")
    energy_group[".".join(parts[3:5])] += energy
    energy_layer[int(parts[2])] += energy
    projection_energy.append((energy, ".".join(parts[:5])))
total = sum(energy_group.values())
print("A elements checked / mismatches:", count_A, mismatch_A)
print("B elements checked / mismatches against 2X:", count_B, mismatch_scaled_B)
print("Maximum absolute errors: A_Y-A_X, B_Y-2B_X:", max_A_error, max_B_error)
print("Initialization bound:", bound)
print("A entries outside initialization support:", outside, "fraction:", outside/count_A)
print("Total squared update norm X:", total)
print("Update energy shares (squared Frobenius norms), identical in X and Y:")
for k,v in sorted(energy_group.items()):
    print(k, "norm X", np.sqrt(v), "energy percent", 100*v/total)
print("Self/cross energy percent:",
      100*sum(v for k,v in energy_group.items() if k.startswith("attn1"))/total,
      100*sum(v for k,v in energy_group.items() if k.startswith("attn2"))/total)
print("Layer energy percentages:", [(i,round(100*energy_layer[i]/total,3)) for i in range(30)])
print("Largest individual projections:")
for e,n in sorted(projection_energy,reverse=True)[:8]:
    print(n, "norm X",np.sqrt(e),"energy percent",100*e/total)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
A elements checked / mismatches: 5898240 0
B elements checked / mismatches against 2X: 5898240 0
Maximum absolute errors: A_Y-A_X, B_Y-2B_X: 0.0 0.0
Initialization bound: 0.025515518153991442
A entries outside initialization support: 487385 fraction: 0.0826322767469618
Total squared update norm X: 73.25341769592873
Update energy shares (squared Frobenius norms), identical in X and Y:
attn1.to_k norm X 2.4419939304447014 energy percent 8.14069096554957
attn1.to_out norm X 2.781270350511789 energy percent 10.559868748712171
attn1.to_q norm X 2.694357992423264 energy percent 9.910206540081465
attn1.to_v norm X 2.2034005894486315 energy percent 6.6276418360919775
attn2.to_k norm X 2.789606364186734 energy percent 10.623263612645928
attn2.to_out norm X 3.3894243304189553 energy percent 15.682814062441311
attn2.to_q norm X 2.5676718524805047 energy percent 9.000179035178434
attn2.to_v norm X 4.645109226625195 energy percent 29.45533519929913
Self/cross energy percent: 35.23840809043518 64.76159190956481
Layer energy percentages: [(0, 3.382), (1, 2.813), (2, 1.519), (3, 1.437), (4, 1.768), (5, 1.667), (6, 1.236), (7, 1.431), (8, 2.197), (9, 1.832), (10, 2.418), (11, 3.054), (12, 2.197), (13, 3.633), (14, 6.345), (15, 4.278), (16, 4.312), (17, 1.949), (18, 2.196), (19, 1.523), (20, 5.714), (21, 3.826), (22, 1.975), (23, 1.789), (24, 2.832), (25, 2.583), (26, 7.438), (27, 5.426), (28, 8.825), (29, 8.404)]
Largest individual projections:
transformer.blocks.26.attn2.to_v norm X 1.681772646724807 energy percent 3.861061127566963
transformer.blocks.14.attn2.to_v norm X 1.5955353256042224 energy percent 3.4752412314988246
transformer.blocks.28.attn2.to_v norm X 1.5776098504215599 energy percent 3.397592792841748
transformer.blocks.20.attn2.to_out norm X 1.477035425199127 energy percent 2.978200493455497
transformer.blocks.0.attn1.to_out norm X 1.1953998208656025 energy percent 1.9507359201411487
transformer.blocks.29.attn1.to_q norm X 1.1900154340930476 energy percent 1.9332022694940694
transformer.blocks.26.attn2.to_out norm X 1.1244731208333687 energy percent 1.7261171413535434
transformer.blocks.13.attn2.to_v norm X 1.0864149348959795 energy percent 1.6112523454733412

```
````

## Astra, reply 3

Longer: same  
Factor: 1  
Same run: no  
Same videos: yes  
Same adapter, different strength: yes  

Evidence:
- Across all 240 projections, **A_Y = A_X and B_Y = 2B_X exactly**: zero mismatches among 5,898,240 entries of each factor; maximum absolute errors both zero.
- Consequently, **ΔW_Y = 2ΔW_X everywhere**. Combined update norms are **8.558821** versus **17.117642**, with cosine similarity **1** and zero scaling residual.
- The best explanation is a shared checkpoint exported at two strengths, **not twice as many training steps**. This motivates “same,” factor 1, and shared training videos. “Same run: no” uses your definition of *distinct earlier/later training checkpoints*; shared origin is strongly suggested.
- Training history and video identity are not provable from weights alone; those answers are best guesses. Neither adapter is untouched initialization: B is nonzero throughout, and **8.2632%** of A entries exceed the initialization bound **±0.0255155**.

Differences:
Only update magnitude differs: Y doubles every update, preserving all update directions, subspaces, and relative layer contributions. Both allocate **64.76%** of squared update norm to cross-attention and **35.24%** to self-attention. Cross-attention value projections account for **29.46%**, followed by cross-attention output projections at **15.68%**. These are weight-space measurements, not evidence of particular subjects, styles, or motions. Doubling updates does not guarantee doubled visual effects.

Confidence: 95%

