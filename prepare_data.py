"""Build the one-class TrashCan-Instance dataset and audit split overlap."""

import csv
import hashlib
import json
import os
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import imagehash
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/dataset/instance_version"
DATA = ROOT / "data/prepared"
SPLIT_SEED = 670
HASH_LIMITS = (4, 6)  # maximum Hamming distances for pHash and dHash
PIXEL_LIMIT = 0.035  # mean absolute difference in [0, 1] on 32 x 32 RGB thumbnails
DATASET_URL = "https://conservancy.umn.edu/server/api/core/bitstreams/fffa78cc-3abf-42b9-b019-bc15a953a8e9/content"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"


def download_verified(url, path, algorithm, checksum):
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path if path.exists() else path.with_suffix(path.suffix + ".part")
    if not path.exists():
        print(f"Downloading {path.name} ...", flush=True)
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--connect-timeout", "20",
                        url, "-o", str(candidate)], check=True)
    with candidate.open("rb") as handle:
        digest = hashlib.file_digest(handle, algorithm).hexdigest()
    if digest != checksum:
        raise ValueError(f"Checksum mismatch for {candidate}")
    if candidate != path:
        candidate.rename(path)


def fetch_inputs():
    archive = ROOT / "data/raw/dataset.zip"
    download_verified(DATASET_URL, archive, "md5", "ef12cb7ec2fe1ae2f909c2345127bfe0")
    with ZipFile(archive) as release:
        members = [name for name in release.namelist()
                   if name.startswith("dataset/instance_version/") and not name.endswith("/")]
        missing = [name for name in members if not (archive.parent / name).is_file()]
        release.extractall(archive.parent, missing)
    download_verified(WEIGHTS_URL, ROOT / "weights/yolov8n.pt", "sha256",
                      "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36")


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_release(split):
    source = json.loads((RAW / f"instances_{split}_trashcan.json").read_text())
    litter = {c["id"]: c["name"] for c in source["categories"] if c["name"].startswith("trash_")}
    boxes = defaultdict(list)
    images = {im["id"]: im for im in source["images"]}
    dropped = 0
    seen = set()
    for ann in source["annotations"]:
        if ann["category_id"] not in litter:
            continue
        im = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(im["width"], x + w), min(im["height"], y + h)
        box = [round(v, 6) for v in (x1, y1, x2 - x1, y2 - y1)]
        key = (im["id"], *box)
        if box[2] <= 0 or box[3] <= 0 or key in seen:
            dropped += 1
            continue
        seen.add(key)
        boxes[im["id"]].append({"id": ann["id"], "image_id": im["id"], "category_id": 1,
                                 "bbox": box, "area": box[2] * box[3], "iscrowd": ann["iscrowd"]})

    frames = []
    for im in sorted(source["images"], key=lambda row: row["id"]):
        path = RAW / split / im["file_name"]
        video, frame = re.fullmatch(r"vid_(\d+)_frame(\d+)\.jpg", path.name).groups()
        with Image.open(path) as image:
            assert image.size == (im["width"], im["height"]), path
            image = image.convert("RGB")
            exact = hashlib.sha256(image.tobytes()).hexdigest()
            w, h = image.size
            # The top/bottom telemetry and watermark can dominate a full-frame hash.
            scene = image.crop((round(0.10 * w), round(0.18 * h),
                                round(0.90 * w), round(0.78 * h)))
            phash = int(str(imagehash.phash(scene)), 16)
            dhash = int(str(imagehash.dhash(scene)), 16)
            thumbnail = np.asarray(scene.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)
            means = np.asarray(image).mean(axis=(0, 1))
        frames.append({**im, "release": split, "video": video, "frame": int(frame),
                       "exact": exact, "phash": phash, "dhash": dhash, "thumbnail": thumbnail,
                       "imbalance": float(np.ptp(means) / (means.sum() + 1e-8)),
                       "boxes": boxes[im["id"]]})
    return frames, litter, dropped


def audit_pairs(frames):
    # Compare all pairs in small blocks to limit memory use.
    phashes = np.array([f["phash"] for f in frames], dtype=np.uint64)
    dhashes = np.array([f["dhash"] for f in frames], dtype=np.uint64)
    exact = np.array([f["exact"] for f in frames])
    for start in range(0, len(frames), 256):
        end = min(start + 256, len(frames))
        pd = np.bitwise_count(phashes[start:end, None] ^ phashes)
        dd = np.bitwise_count(dhashes[start:end, None] ^ dhashes)
        same = exact[start:end, None] == exact
        close = same | ((pd <= HASH_LIMITS[0]) & (dd <= HASH_LIMITS[1]))
        left, right = np.where(close & (np.arange(start, end)[:, None] < np.arange(len(frames))))
        for i, j in zip(left, right):
            a, b = frames[start + i], frames[j]
            pixel_diff = float(np.abs(a["thumbnail"] - b["thumbnail"]).mean() / 255)
            if same[i, j] or pixel_diff <= PIXEL_LIMIT:
                yield a, b, int(pd[i, j]), int(dd[i, j]), pixel_diff, bool(same[i, j])


def take_groups(groups, count):
    # Choose the prefix whose frame count comes closest to the target.
    totals = np.cumsum([0] + [len(group) for group in groups])
    cut = int(np.argmin(np.abs(totals - count)))
    return [f for g in groups[:cut] for f in g], groups[cut:]


def save_split(name, frames):
    frames = sorted(frames, key=lambda f: f["id"])
    with (DATA / f"{name}.csv").open("w", newline="") as handle:
        keys = ["id", "file_name", "release", "video", "frame", "width", "height", "imbalance"]
        writer = csv.DictWriter(handle, fieldnames=keys + ["litter_boxes"])
        writer.writeheader()
        for f in frames:
            writer.writerow({**{k: f[k] for k in keys}, "litter_boxes": len(f["boxes"])})
    if name != "excluded":
        (DATA / f"{name}.txt").write_text("".join(f"./images/{f['file_name']}\n" for f in frames))
        write_json(DATA / f"{name}_coco.json", {
            "info": {"description": f"TrashCan-Instance litter, {name}"},
            "images": [{k: f[k] for k in ("id", "file_name", "width", "height")} for f in frames],
            "annotations": [box for f in frames for box in f["boxes"]],
            "categories": [{"id": 1, "name": "litter"}],
        })
    return {"images": len(frames), "litter_boxes": sum(len(f["boxes"]) for f in frames),
            "background_images": sum(not f["boxes"] for f in frames),
            "videos": len({f["video"] for f in frames})}


def prepare():
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    (DATA / "labels").mkdir(exist_ok=True)
    train, litter, train_dropped = load_release("train")
    heldout, val_litter, val_dropped = load_release("val")
    assert litter == val_litter
    assert len({f["file_name"] for f in train + heldout}) == len(train) + len(heldout)
    # Group by source video and link any videos with visually duplicate frames.
    parents = {f["video"]: f["video"] for f in train + heldout}

    def root(video):
        while parents[video] != video:
            parents[video] = parents[parents[video]]
            video = parents[video]
        return video

    counts = defaultdict(int)
    with (DATA / "duplicate_pairs.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_a", "image_b", "release_a", "release_b", "video_a", "video_b",
                         "phash_distance", "dhash_distance", "thumbnail_pixel_mae", "exact_pixels"])
        for a, b, pd, dd, pixel_diff, same in audit_pairs(train + heldout):
            writer.writerow([a["file_name"], b["file_name"], a["release"], b["release"],
                             a["video"], b["video"], pd, dd, pixel_diff, same])
            parents[root(a["video"])] = root(b["video"])
            pair = f'{a["release"]}_{b["release"]}'
            counts[f"{pair}_exact" if same else f"{pair}_near"] += 1

    heldout_videos = {f["video"] for f in heldout}
    shared_videos = heldout_videos & {f["video"] for f in train}
    heldout_groups = {root(f["video"]) for f in heldout}
    groups = defaultdict(list)
    excluded = []
    for f in train:
        group = root(f["video"])
        if group in heldout_groups:
            excluded.append(f)
        else:
            groups[group].append(f)

    ordered_groups = list(groups.values())
    random.Random(SPLIT_SEED).shuffle(ordered_groups)
    eligible = sum(map(len, ordered_groups))
    dev, train_groups = take_groups(ordered_groups, round(eligible * 0.15))
    full = [f for group in train_groups for f in group]
    quarter, _ = take_groups(train_groups, round(len(full) * 0.25))
    assert {f["id"] for f in quarter} <= {f["id"] for f in full}
    assert {root(f["video"]) for f in dev}.isdisjoint(root(f["video"]) for f in full)
    assert heldout_groups.isdisjoint(root(f["video"]) for f in full + dev)

    for f in full + dev + heldout:
        image_path = DATA / "images" / f["file_name"]
        if not image_path.exists():
            os.link(RAW / f["release"] / f["file_name"], image_path)
        width, height = f["width"], f["height"]
        rows = []
        for ann in f["boxes"]:
            x, y, w, h = ann["bbox"]
            box = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
            rows.append("0 " + " ".join(f"{v:.9f}" for v in box) + "\n")
        (DATA / "labels" / image_path.with_suffix(".txt").name).write_text("".join(rows))

    stats = {}
    for name, frames in [("train25", quarter), ("train100", full), ("development", dev),
                         ("heldout", heldout), ("excluded", excluded)]:
        stats[name] = save_split(name, frames)
    # The training YAML points only to development and the specified training split.
    for size in (25, 100):
        config = {"train": f"train{size}.txt", "val": "development.txt", "names": {0: "litter"}}
        (DATA / f"train{size}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(DATA / "audit.json", {
        "split_seed": SPLIT_SEED, "litter_categories": litter, "splits": stats,
        "released_train_images": len(train), "released_validation_images": len(heldout),
        "released_shared_video_ids": sorted(shared_videos), "duplicate_pair_counts": dict(counts),
        "additional_train_frames_excluded_by_hash_group": sum(f["video"] not in shared_videos for f in excluded),
        "near_duplicate_crop": {"left": 0.10, "top": 0.18, "right": 0.90, "bottom": 0.78},
        "near_duplicate_limits": dict(zip(("phash", "dhash"), HASH_LIMITS)) | {
            "thumbnail_pixel_mae": PIXEL_LIMIT},
        "dropped_invalid_or_duplicate_boxes": {"train": train_dropped, "val": val_dropped},
        "development_imbalance_terciles": np.quantile([f["imbalance"] for f in dev], [1/3, 2/3]).tolist(),
    })
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    fetch_inputs()
    prepare()
