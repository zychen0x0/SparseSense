"""Build a scene-level, city-stratified subset of an AV2 info pkl (e.g. 1/4 train split for ablations).

Whole scenes are kept (never individual frames) so temporal streaming / tracking stays intact.

Usage:
    python tools/make_av2_subset.py --src data/infos/av2/av2_infos_train.pkl \
        --dst data/infos/av2/av2_infos_quarter_train.pkl --ratio 0.25 --seed 0
"""

import argparse
import random
from collections import defaultdict

import mmengine


def _city_of(info: dict) -> str:
    for key in ("city_name", "city", "map_location", "location"):
        if info.get(key):
            return str(info[key])
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = mmengine.load(args.src)
    infos = data["infos"]
    scene_frames = defaultdict(list)
    scene_city = {}
    for info in infos:
        sc = info["scene_token"]
        scene_frames[sc].append(info)
        scene_city.setdefault(sc, _city_of(info))

    by_city = defaultdict(list)
    for sc, city in scene_city.items():
        by_city[city].append(sc)

    rng = random.Random(args.seed)
    keep = set()
    for city in sorted(by_city):
        scs = sorted(by_city[city])
        rng.shuffle(scs)
        n_keep = max(1, int(round(len(scs) * args.ratio)))
        keep.update(scs[:n_keep])

    sub = [info for info in infos if info["scene_token"] in keep]
    mmengine.dump({"infos": sub, "metadata": data.get("metadata", {})}, args.dst)
    print(f"[subset] scenes {len(keep)}/{len(scene_frames)} | frames {len(sub)}/{len(infos)}")
    for city in sorted(by_city):
        n_c = sum(1 for sc in by_city[city] if sc in keep)
        print(f"  {city}: {n_c}/{len(by_city[city])}")


if __name__ == "__main__":
    main()
