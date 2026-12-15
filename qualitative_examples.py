"""Show paired detector predictions and the learned correction on held-out frames."""

from collections import defaultdict
from itertools import product

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from analyze_experiments import ANALYSIS, input_images, load_json, read_csv, valid_region
from evaluate_baselines import MATCH_IOU, YOLO, box_iou, write_csv
from prepare_data import RAW
from train_baselines import DATA, RUNS, SEEDS, SIZES, run_name

import torch

COLORS = {"litter": "#ffe45e", "matched": "#3bffac", "false positive": "#ff6c63", "natural object": "#b785ff"}


def match_boxes(predictions, ground_truth):
    remaining = list(ground_truth)
    decisions, matched = [], {}
    for prediction in sorted(predictions, key=lambda p: p["score"], reverse=True):
        ious = box_iou(prediction["bbox"], [ann["bbox"] for ann in remaining])
        correct = len(ious) > 0 and float(ious.max()) >= MATCH_IOU
        label = "false positive"
        if correct:
            ann = remaining.pop(int(ious.argmax()))
            matched[ann["id"]] = prediction["score"]
            label = "matched"
        decisions.append((prediction, label))
    return decisions, matched


def predictions(folder):
    threshold = load_json(folder / "development_threshold.json")["confidence_threshold"]
    by_image = defaultdict(list)
    for row in load_json(folder / "heldout_predictions.json"):
        if row["score"] >= threshold:
            by_image[row["image_id"]].append(row)
    return by_image, threshold


def rectangle(axis, box, label, width=1.6, dashed=False):
    x, y, w, h = box
    axis.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=COLORS[label],
                             linewidth=width, linestyle="--" if dashed else "-"))


def select_examples(records, litter, natural):
    cases = defaultdict(list)
    for size, seed, (raw, corrected) in product(SIZES, SEEDS, ((2, 3), (4, 5))):
        left = RUNS / run_name(raw, size, seed)
        right = RUNS / run_name(corrected, size, seed)
        base, old_threshold = predictions(left)
        enhanced, new_threshold = predictions(right)
        for image_id, record in records.items():
            gt = litter[image_id]
            a, a_matches = match_boxes(base[image_id], gt)
            b, b_matches = match_boxes(enhanced[image_id], gt)
            common = {"image": record, "raw": raw, "corrected": corrected, "size": size, "seed": seed,
                      "old_threshold": old_threshold, "new_threshold": new_threshold,
                      "raw_boxes": a, "corrected_boxes": b, "folder": right}
            for ann in gt:
                key = ann["id"]
                metrics = {**common, "target": ann, "category": "litter"}
                if key in b_matches and key not in a_matches:
                    cases["Recovered litter"].append((b_matches[key], metrics))
                elif key in a_matches and key not in b_matches:
                    cases["Lost litter detection"].append((a_matches[key], metrics))
                elif key not in a_matches and key not in b_matches:
                    relative_area = ann["area"] / (int(record["width"]) * int(record["height"]))
                    if relative_area < 0.5:
                        cases["Litter missed by both"].append((relative_area, metrics))
            prior_fp = [p["bbox"] for p, label in a if label == "false positive"]
            for p, label in b:
                if label != "false positive" or (box_iou(p["bbox"], prior_fp) >= MATCH_IOU).any():
                    continue
                for ann in natural[image_id]:
                    if box_iou(p["bbox"], [ann["bbox"]])[0] >= MATCH_IOU:
                        cases["New false positive on a natural object"].append(
                            (p["score"], {**common, "target": ann, "category": "natural object"}))
                cases["New false positive"].append(
                    (p["score"], {**common, "target": p, "category": "false positive"}))
    picked, videos = [], set()
    fp = "New false positive on a natural object" if cases["New false positive on a natural object"] else "New false positive"
    preferences = ((fp, 25, 5), ("Recovered litter", 25, 5),
                   ("Lost litter detection", 100, 5), ("Litter missed by both", 100, 3))
    for key, size, setup in preferences:
        ranked = sorted(cases[key], key=lambda row: (
            row[1]["size"] != size, row[1]["corrected"] != setup, -row[0]))
        if ranked:
            winner = next((case for _, case in ranked if case["image"]["video"] not in videos), ranked[0][1])
            picked.append((key, winner))
            videos.add(winner["image"]["video"])
    return picked


def main():
    ANALYSIS.mkdir(exist_ok=True)
    manifest = read_csv(DATA / "heldout.csv")
    records = {int(row["id"]): row for row in manifest}
    targets = load_json(DATA / "heldout_coco.json")
    source = load_json(RAW / "instances_val_trashcan.json")
    category = {row["id"]: row["name"] for row in source["categories"]}
    litter, natural = defaultdict(list), defaultdict(list)
    for ann in targets["annotations"]:
        litter[ann["image_id"]].append(ann)
    for ann in source["annotations"]:
        name = category[ann["category_id"]]
        if name.startswith("animal_") or name == "plant":
            natural[ann["image_id"]].append({**ann, "name": name})
    cases = select_examples(records, litter, natural)
    assert cases
    fig, axes = plt.subplots(len(cases), 3, figsize=(12, 3.0 * len(cases) + 0.45),
                             squeeze=False, layout="constrained")
    rows = []
    for (label, case), group in zip(cases, axes):
        record = case["image"]
        name = record["file_name"]
        with Image.open(DATA / "images" / name) as original:
            image_w, image_h = original.size
        images = input_images([record])
        model = YOLO(str(case["folder"] / "weights/best.pt"))
        with torch.inference_mode():
            output = model.model.correction.eval()(images)[0].permute(1, 2, 0).numpy()
        y, x = valid_region(record)
        raw = images[0].permute(1, 2, 0).numpy()
        extent = (-0.5, image_w - 0.5, image_h - 0.5, -0.5)
        for axis in group:
            axis.axis("off")
        group[0].imshow(raw[y, x], extent=extent)
        group[1].imshow(raw[y, x], extent=extent)
        group[2].imshow(output[y, x], extent=extent)
        for ann in litter[int(record["id"])]:
            rectangle(group[0], ann["bbox"], "litter")
        for axis, key in zip(group[1:], ("raw_boxes", "corrected_boxes")):
            for pred, decision in case[key]:
                rectangle(axis, pred["bbox"], decision)
        if case["category"] == "natural object":
            rectangle(group[0], case["target"]["bbox"], "natural object", dashed=True)
        elif case["category"] == "litter":
            rectangle(group[0], case["target"]["bbox"], "litter", width=2.8)
        group[0].set_title(f"{label}\n{name}", loc="left", fontsize=10, fontweight="bold")
        group[1].set_title(f"Raw input · Setup {case['raw']}\n{case['size']}% · seed {case['seed']}", fontsize=10)
        group[2].set_title(f"Learned correction · Setup {case['corrected']}\n{case['size']}% · seed {case['seed']}", fontsize=10)
        rows.append({"case": label, "image_id": record["id"], "file_name": name,
                     "size_percent": case["size"], "seed": case["seed"],
                     "setup_raw": case["raw"], "setup_correction": case["corrected"],
                     "raw_threshold": case["old_threshold"], "correction_threshold": case["new_threshold"],
                     "target_category": case["target"].get("name", case["category"]),
                     "target_bbox_xywh": case["target"]["bbox"]})
    handles = [Line2D([], [], color=color, lw=3, label=label.capitalize()) for label, color in COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(ANALYSIS / "before_after.png", dpi=180)
    plt.close(fig)
    write_csv(ANALYSIS / "qualitative_examples.csv", rows)


if __name__ == "__main__":
    main()
