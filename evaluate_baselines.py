"""Export predictions and evaluate a selected checkpoint on TrashCan-Instance."""

import argparse
import csv
import io
import json
import time
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

# Set the local runtime environment before importing YOLO or torch.
from train_baselines import ALL_SETUPS, DATA, IMG_SIZE, RUNS, SEEDS, SETUPS, SIZES, default_device, run_name, write_json

import torch
import torchvision  # Makes Ultralytics use compiled NMS instead of its PyTorch loop.
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils import nms, ops

PREDICT = dict(imgsz=IMG_SIZE, rect=False, conf=0.001, iou=0.7, max_det=100,
               augment=False, verbose=False)
MATCH_IOU = 0.5
BENCHMARK_WARMUP = 15
BENCHMARK_IMAGES = 60


class EvaluationPredictor(DetectionPredictor):
    def postprocess(self, preds, img, orig_imgs, **kwargs):
        # Complete all images in a batch even if low-score boxes make NMS slow.
        # A timed cutoff can otherwise give the later images empty predictions.
        boxes = nms.non_max_suppression(preds, conf_thres=self.args.conf, iou_thres=self.args.iou,
                                        max_det=self.args.max_det, max_time_img=float("inf"))
        if not isinstance(orig_imgs, list):
            orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)
        return self.construct_results(boxes, img, orig_imgs)


def predict_split(model, coco, split, device):
    ids = {im["file_name"]: im["id"] for im in coco.dataset["images"]}
    manifest = str(DATA / f"{split}.txt")
    predictions = []
    seen = set()
    for result in model.predict(manifest, stream=True, batch=8, device=device,
                                predictor=EvaluationPredictor, **PREDICT):
        image_id = ids[Path(result.path).name]
        seen.add(image_id)
        for x1, y1, x2, y2, score, _ in result.boxes.data.detach().cpu().tolist():
            if x2 > x1 and y2 > y1:
                predictions.append({"image_id": image_id, "category_id": 1,
                                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
    assert seen == set(ids.values()), f"Some {split} images were skipped."
    return predictions


def coco_metrics(coco, predictions, image_ids):
    with redirect_stdout(io.StringIO()):
        # loadRes mutates the prediction objects, so copy the dictionaries.
        if predictions:
            detections = coco.loadRes([row.copy() for row in predictions])
        else:
            detections = COCO()
            detections.dataset = {**coco.dataset, "annotations": []}
            detections.createIndex()
        evaluator = COCOeval(coco, detections, "bbox")
        evaluator.params.imgIds = list(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {key: float(evaluator.stats[i]) if evaluator.stats[i] >= 0 else None
            for key, i in (("ap50_95", 0), ("ap50", 1), ("ap_small", 3))}


def box_iou(box, boxes):
    a = np.asarray(box, dtype=float)
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    upper_left = np.maximum(a[:2], b[:, :2])
    lower_right = np.minimum(a[:2] + a[2:], b[:, :2] + b[:, 2:])
    intersection = np.maximum(lower_right - upper_left, 0).prod(axis=1)
    return intersection / (a[2] * a[3] + b[:, 2:].prod(axis=1) - intersection)


def greedy_matches(coco, predictions):
    # Greedy matching in score order is independent of the final confidence cutoff.
    by_image = defaultdict(list)
    for pred in predictions:
        by_image[pred["image_id"]].append(pred)
    matches = []
    for image_id, rows in by_image.items():
        boxes = [ann["bbox"] for ann in coco.imgToAnns[image_id]]
        for pred in sorted(rows, key=lambda row: row["score"], reverse=True):
            overlaps = box_iou(pred["bbox"], boxes)
            match = len(overlaps) > 0 and overlaps.max() >= MATCH_IOU
            if match:
                boxes.pop(int(overlaps.argmax()))
            matches.append((pred["score"], image_id, bool(match)))
    return matches


def choose_threshold(coco, matches):
    # Score ties enter together. Prefer the higher threshold when F1 ties.
    ordered = sorted(matches, key=lambda row: row[0], reverse=True)
    total = len(coco.anns)
    best_score, best_f1 = 1.0, 0.0
    tp = 0
    for i, (score, _, match) in enumerate(ordered):
        tp += match
        if i + 1 < len(ordered) and ordered[i + 1][0] == score:
            continue
        f1 = 2 * tp / (i + 1 + total)
        if f1 > best_f1:
            best_score, best_f1 = score, f1
    return best_score, best_f1


def errors_by_image(coco, matches, threshold):
    rows = {im["id"]: {"image_id": im["id"], "file_name": im["file_name"],
                       "misses": len(coco.imgToAnns[im["id"]]), "true_positives": 0, "false_positives": 0}
            for im in coco.dataset["images"]}
    for score, image_id, correct in matches:
        if score >= threshold:
            row = rows[image_id]
            if correct:
                row["true_positives"] += 1
                row["misses"] -= 1
            else:
                row["false_positives"] += 1
    return list(rows.values())


def timing(model, heldout, device):
    # Use a fixed spread of held-out images and load them before timing.
    records = heldout.dataset["images"]
    indices = np.linspace(0, len(records) - 1, BENCHMARK_WARMUP + BENCHMARK_IMAGES, dtype=int)
    images = [cv2.imread(str(DATA / "images" / records[i]["file_name"])) for i in indices]
    gpu = model.predictor.device

    def sync():
        if gpu.type == "mps":
            torch.mps.synchronize()
        elif gpu.type == "cuda":
            torch.cuda.synchronize(gpu)

    times = []
    for i, image in enumerate(images):
        sync()
        start = time.perf_counter()
        result = model.predict(image, device=device, batch=1, **PREDICT)[0]
        result.boxes.data.cpu()
        sync()
        if i >= BENCHMARK_WARMUP:
            times.append(1000 * (time.perf_counter() - start))
    return {"batch_1_latency_ms_mean": mean(times), "batch_1_latency_ms_median": median(times),
            "batch_1_latency_ms_p95": float(np.quantile(times, 0.95)),
            "timing_warmup_images": BENCHMARK_WARMUP, "timed_images": len(times), "latency_ms": times}


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def evaluate_checkpoint(weights, folder, device=None):
    """Evaluate a trained detector using the shared split and metric settings."""
    device = device or default_device()
    torch.set_num_threads(4)
    with redirect_stdout(io.StringIO()):
        dev = COCO(str(DATA / "development_coco.json"))
        heldout = COCO(str(DATA / "heldout_coco.json"))
    model = YOLO(str(weights))

    dev_preds = predict_split(model, dev, "development", device)
    threshold, dev_f1 = choose_threshold(dev, greedy_matches(dev, dev_preds))
    write_json(folder / "development_predictions.json", dev_preds)
    write_json(folder / "development_threshold.json", {
        "confidence_threshold": threshold, "development_f1": dev_f1, "match_iou": MATCH_IOU,
    })

    heldout_preds = predict_split(model, heldout, "heldout", device)
    write_json(folder / "heldout_predictions.json", heldout_preds)
    metrics = coco_metrics(heldout, heldout_preds, heldout.imgs)
    errors = errors_by_image(heldout, greedy_matches(heldout, heldout_preds), threshold)
    write_csv(folder / "heldout_errors.csv", errors)
    for key in ("misses", "false_positives", "true_positives"):
        metrics[key] = sum(row[key] for row in errors)
        metrics[f"{key}_per_image"] = metrics[key] / len(errors)

    cuts = json.loads((DATA / "audit.json").read_text())["development_imbalance_terciles"]
    bins = defaultdict(list)
    with (DATA / "heldout.csv").open() as handle:
        for row in csv.DictReader(handle):
            bins[int(np.searchsorted(cuts, float(row["imbalance"]), side="right"))].append(int(row["id"]))
    bin_rows = []
    for i, label in enumerate(("low", "medium", "high")):
        image_ids = bins[i]
        selected = set(image_ids)
        subset = [row for row in heldout_preds if row["image_id"] in selected]
        scores = coco_metrics(heldout, subset, image_ids) if image_ids else dict.fromkeys(
            ("ap50_95", "ap50", "ap_small"))
        bin_rows.append({"imbalance": label, "images": len(image_ids),
                         "boxes": sum(len(heldout.imgToAnns[i]) for i in image_ids), **scores})
    write_csv(folder / "heldout_imbalance.csv", bin_rows)

    runtime = timing(model, heldout, device)
    write_json(folder / "inference_timing.json", runtime)
    metrics.update({key: value for key, value in runtime.items() if key != "latency_ms"})
    metrics.update({"evaluation_device": str(model.predictor.device), "development_f1": dev_f1,
                    "confidence_threshold": threshold, "match_iou": MATCH_IOU,
                    "image_count": len(heldout.imgs), "box_count": len(heldout.anns),
                    "prediction_confidence_floor": PREDICT["conf"], "nms_iou": PREDICT["iou"],
                    "max_detections_per_image": PREDICT["max_det"]})
    write_json(folder / "evaluation.json", metrics)
    return metrics


def evaluate_run(setup, size, seed, device=None):
    folder = RUNS / run_name(setup, size, seed)
    if not (folder / "training.json").is_file():
        raise FileNotFoundError(f"No completed training run at {folder}")
    if (folder / "evaluation.json").is_file():
        return json.loads((folder / "evaluation.json").read_text())
    training_device = json.loads((folder / "training.json").read_text())["device"]
    if device is not None and str(device).replace("cuda:", "") != training_device.replace("cuda:", ""):
        raise ValueError(f"Evaluate on training device {training_device} for comparable timings.")
    return evaluate_checkpoint(folder / "weights/best.pt", folder, training_device)


def summarize():
    rows = []
    for size in SIZES:
        for setup in SETUPS:
            for seed in SEEDS:
                folder = RUNS / run_name(setup, size, seed)
                if (folder / "evaluation.json").is_file():
                    train = json.loads((folder / "training.json").read_text())
                    evaluation = json.loads((folder / "evaluation.json").read_text())
                    rows.append({**train, **evaluation})
    if not rows:
        return
    write_csv(RUNS / "baseline_results.csv", rows)
    columns = ("ap50_95", "ap50", "ap_small", "misses_per_image", "false_positives_per_image",
               "train_seconds", "peak_memory_bytes", "batch_1_latency_ms_median")
    means, differences = [], []
    lookup = {(r["size_percent"], r["setup"], r["seed"]): r for r in rows}
    for size in SIZES:
        for setup in SETUPS:
            group = [r for r in rows if r["size_percent"] == size and r["setup"] == setup]
            if group:
                numeric = {col: [r[col] for r in group if r[col] is not None] for col in columns}
                means.append({"size_percent": size, "setup": setup, "seeds_completed": len(group),
                              **{key: mean(values) if values else None for key, values in numeric.items()}})
        for better, base in ((2, 1), (4, 2)):
            paired = []
            for seed in SEEDS:
                left, right = lookup.get((size, better, seed)), lookup.get((size, base, seed))
                if left and right:
                    paired.append({"size_percent": size, "comparison": f"{better} minus {base}", "seed": seed,
                                   "ap50_95_difference": left["ap50_95"] - right["ap50_95"]})
            if paired:
                differences.extend(paired)
                differences.append({**paired[0], "seed": "mean",
                                    "ap50_95_difference": mean(r["ap50_95_difference"] for r in paired)})
    write_csv(RUNS / "baseline_means.csv", means)
    if differences:
        write_csv(RUNS / "baseline_paired_differences.csv", differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=int, choices=ALL_SETUPS, nargs="+", default=list(ALL_SETUPS))
    parser.add_argument("--size", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    parser.add_argument("--device")
    args = parser.parse_args()
    for seed in args.seed:
        for size in args.size:
            for setup in args.setup:
                metrics = evaluate_run(setup, size, seed, args.device)
                print(run_name(setup, size, seed), "AP50:95", round(metrics["ap50_95"], 4), flush=True)
                summarize()
