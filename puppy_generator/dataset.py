"""Build the dataset spec + split manifest (pure Python). Usage: python3 dataset.py [--seed 0] [--train 40] [--test 20]
Writes dataset_manifest/: dataset_spec.json (read by render.py --spec), manifest.json, <puppy>_<split>.jsonl.

A "combination" = (ordered motion list of 1-2 motions, framing, camera azimuth). Both puppies use the same combinations.
Test combinations never appear in training, and every motion, framing and azimuth value that occurs in test also occurs
in training (so test measures new combinations of seen ingredients, not new ingredients)."""
import argparse
import itertools
import json
import os
import random

import motions as M

ROOT = os.path.dirname(os.path.abspath(__file__))
FRAMINGS = ["closeup", "medium"]
AZIMUTHS = [-60, -30, 0, 30, 60]          # degrees, camera orbit; positive = at the puppy's left side
TRIGGERS = {"pupA": "pupa", "pupB": "pupb"}
# pairs that make no sense together (same body part doing two things, or both end up facing away)
BAD_PAIRS = [{"turn_left", "turn_right"}, {"body_turn_left", "body_turn_right"}, {"play_bow", "crouch"}]


def all_combos():
    lists = [[m] for m in M.MOTIONS] + [[a, b] for a, b in itertools.permutations(M.MOTIONS, 2) if {a, b} not in BAD_PAIRS
                                        and not (a.startswith("body_turn") and b.startswith("body_turn"))]
    return [(tuple(ml), f, az) for ml in lists for f in FRAMINGS for az in AZIMUTHS]


def split(seed, n_train, n_test):
    rng = random.Random(seed)
    combos = all_combos()
    for _ in range(10000):
        pick = rng.sample(combos, n_train + n_test)
        train, test = pick[:n_train], pick[n_train:]
        ing = lambda cs: ({m for c in cs for m in c[0]}, {c[1] for c in cs}, {c[2] for c in cs})
        (tm, tf, ta), (sm, sf, sa) = ing(train), ing(test)
        if tm == set(M.MOTIONS) and tf == set(FRAMINGS) and ta == set(AZIMUTHS) and sm <= tm and sf <= tf and sa <= ta:
            return train, test
    raise RuntimeError("no valid split found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--test", type=int, default=20)
    a = ap.parse_args()
    train, test = split(a.seed, a.train, a.test)
    assert not set(train) & set(test)
    spec = {"seed": a.seed, "triggers": TRIGGERS, "clips": {}}
    rows = []
    for split_name, cs in (("train", train), ("test", test)):
        for i, (ml, framing, az) in enumerate(cs):
            cid = f"{split_name}_{i:03d}"
            spec["clips"][cid] = {"name": "_".join(ml) + f"_{framing}_az{az:+d}", "camera": framing, "az": az, "az_absolute": True,
                                  "split": split_name, "motions": list(ml), "actions": M.clip_actions(list(ml)),
                                  "seed": 1000 * (split_name == "test") + i + 1}
            for char, trig in TRIGGERS.items():
                rows.append({"id": cid, "character": char, "split": split_name, "motions": list(ml), "framing": framing,
                             "azimuth_deg": az, "caption": M.caption(trig, list(ml), framing),
                             "video": f"{char}/{split_name}/{cid}/video.mp4", "mask": f"{char}/{split_name}/{cid}/mask.mp4"})
    for r in rows:
        spec["clips"][r["id"]].setdefault("captions", {})[r["character"]] = r["caption"]
    os.makedirs(os.path.join(ROOT, "dataset_manifest"), exist_ok=True)
    json.dump(spec, open(os.path.join(ROOT, "dataset_manifest", "dataset_spec.json"), "w"), indent=1)
    manifest = {"seed": a.seed, "n_train_per_character": a.train, "n_test_per_character": a.test,
                "split_rule": "test combinations (motions, framing, azimuth) never appear in training; every ingredient appears in training",
                "clips": rows}
    json.dump(manifest, open(os.path.join(ROOT, "dataset_manifest", "manifest.json"), "w"), indent=1)
    for s in ("train", "test"):          # one metadata file per puppy and split; file_name is relative to out_dataset/<puppy>/
        for char in TRIGGERS:
            with open(os.path.join(ROOT, "dataset_manifest", f"{char}_{s}.jsonl"), "w") as f:
                for r in rows:
                    if r["split"] == s and r["character"] == char:
                        f.write(json.dumps({"file_name": r["video"].split("/", 1)[1], "text": r["caption"]}) + "\n")
    print(f"{len(train)} train + {len(test)} test combinations x {len(TRIGGERS)} puppies = {len(rows)} clips")
    for s, cs in (("train", train), ("test", test)):
        print(s, "motions:", sorted({m for c in cs for m in c[0]}), "framings:", sorted({c[1] for c in cs}))


main()
