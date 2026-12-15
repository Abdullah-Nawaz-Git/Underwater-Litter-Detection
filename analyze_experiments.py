"""Check the 20-run experiment and export its paired comparisons and figures."""

import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

import cv2
import matplotlib.pyplot as plt
import numpy as np

from evaluate_baselines import EvaluationPredictor, PREDICT, YOLO, timing, write_csv
from train_baselines import ALL_SETUPS, CORRECTION_SETUPS, DATA, ROOT, RUNS, SEEDS, SIZES, UPDATES, run_name

import torch
import yaml
from ultralytics.data.augment import LetterBox

ANALYSIS = ROOT / "analysis"
METRICS = ("ap50_95", "ap50", "ap_small", "misses_per_image", "false_positives_per_image",
           "train_seconds", "trainable_parameters", "total_parameters", "peak_memory_bytes",
           "batch_1_latency_ms_mean", "batch_1_latency_ms_median", "batch_1_latency_ms_p95")
COMPARISONS = {
    "color_augmentation_2_minus_1": {2: 1, 1: -1},
    "correction_tuned_3_minus_2": {3: 1, 2: -1},
    "correction_frozen_5_minus_4": {5: 1, 4: -1},
    "interaction": {5: 1, 4: -1, 3: -1, 2: 1},
    "frozen_correction_vs_tuned_5_minus_2": {5: 1, 2: -1},
    "freeze_with_color_4_minus_2": {4: 1, 2: -1},
}
BIN_NAMES = ("low", "medium", "high")
AP_METRICS = METRICS[:3]


def load_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def collect():
    runs, bins = [], []
    heldout = load_json(DATA / "heldout_coco.json")
    ids = {im["id"] for im in heldout["images"]}
    for size, setup, seed in product(SIZES, ALL_SETUPS, SEEDS):
        name = run_name(setup, size, seed)
        folder = RUNS / name
        train = load_json(folder / "training.json")
        evaluation = load_json(folder / "evaluation.json")
        assert train["optimizer_updates"] == UPDATES
        assert evaluation["image_count"] == len(ids)
        assert evaluation["box_count"] == len(heldout["annotations"])
        assert train["device"] == evaluation["evaluation_device"]
        errors = read_csv(folder / "heldout_errors.csv")
        assert {int(row["image_id"]) for row in errors} == ids
        assert sum(int(r["true_positives"]) + int(r["misses"]) for r in errors) == evaluation["box_count"]
        assert len(load_json(folder / "inference_timing.json")["latency_ms"]) == 60
        predictions = load_json(folder / "heldout_predictions.json")
        assert all(p["image_id"] in ids and p["category_id"] == 1 and min(p["bbox"][2:]) > 0 for p in predictions)
        assert (folder / "weights/best.pt").is_file()
        check = {}
        if setup in CORRECTION_SETUPS:
            check = load_json(folder / "correction_check.json")
            assert check["identity_max_abs_error"] < 1e-6 and check["parameters"] < 20_000
            for key in ("head_gradient_update_1", "cnn_gradient_update_3", "head_max_weight_change", "cnn_max_weight_change"):
                assert np.isfinite(check[key]) and check[key] > 0
            base = RUNS / run_name(setup - 1, size, seed)
            expected = load_json(base / "training.json")
            assert train["initial_model_sha256"] == expected["initial_model_sha256"]
            assert train["total_parameters"] - expected["total_parameters"] == check["parameters"]
            assert train["trainable_parameters"] - expected["trainable_parameters"] == check["parameters"]
            # Paths changed when the local folder was renamed. Compare the
            # filenames and hyperparameters used by the matched training cells.
            settings = [yaml.safe_load((p / "args.yaml").read_text()) for p in (folder, base)]
            for config in settings:
                for key in ("model", "data"):
                    config[key] = Path(config[key]).name
                for key in ("project", "name", "save_dir"):
                    config.pop(key, None)
            assert settings[0] == settings[1], (name, settings)
        if setup in (4, 5):
            frozen = load_json(folder / "freeze_check.json")
            for key in ("backbone_state_unchanged", "batch_norm_in_eval_mode", "backbone_parameters_frozen",
                        "neck_updated", "head_updated", "input_gradient_finite"):
                assert frozen[key], (name, key)
            assert frozen["input_gradient_max_abs"] > 0
        keys = ("size_percent", "setup", "seed", "optimizer_updates", "initial_model_sha256", "device")
        runs.append({"run": name, **{key: train[key] for key in keys},
                     **{key: (train | evaluation)[key] for key in METRICS},
                     "confidence_threshold": evaluation["confidence_threshold"],
                     "development_f1": evaluation["development_f1"],
                     "misses": evaluation["misses"], "false_positives": evaluation["false_positives"],
                     "true_positives": evaluation["true_positives"], "correction_parameters": check.get("parameters", 0)})
        for row in read_csv(folder / "heldout_imbalance.csv"):
            bins.append({"size_percent": size, "setup": setup, "seed": seed, "imbalance": row["imbalance"],
                         "images": int(row["images"]), "boxes": int(row["boxes"]),
                         **{key: float(row[key]) if row[key] else None for key in AP_METRICS}})
    for seed in SEEDS:
        assert len({r["initial_model_sha256"] for r in runs if r["seed"] == seed}) == 1
    assert len(runs) == 20
    return runs, bins


def means(rows, keys, columns):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for group, samples in groups.items():
        record = dict(zip(keys, group)) | {"n_seeds": len(samples)}
        for key in columns:
            values = [s[key] for s in samples if s[key] is not None]
            record[key] = mean(values) if values else None
        result.append(record)
    return result


def pairs(rows, columns, by_bin=False):
    data = {(r["size_percent"], r["seed"], r["setup"], r.get("imbalance")): r for r in rows}
    result = []
    for size, seed, bin_name in product(SIZES, SEEDS, BIN_NAMES if by_bin else (None,)):
        for name, weights in COMPARISONS.items():
            record = {"size_percent": size, "seed": seed, "comparison": name}
            if by_bin:
                record["imbalance"] = bin_name
                for key in ("images", "boxes"):
                    record[key] = data[size, seed, 1, bin_name][key]
            cases = {setup: data[size, seed, setup, bin_name] for setup in weights}
            for key in columns:
                record[key] = (sum(w * cases[s][key] for s, w in weights.items())
                               if all(case[key] is not None for case in cases.values()) else None)
            result.append(record)
    return result


def benchmark(runs):
    device = {row["device"] for row in runs}
    assert len(device) == 1, "Choose one GPU for latency comparisons."
    device = device.pop()
    from pycocotools.coco import COCO
    heldout = COCO(str(DATA / "heldout_coco.json"))
    first = DATA / "images" / heldout.dataset["images"][0]["file_name"]
    samples = []
    for size, seed in product(SIZES, SEEDS):
        for setup in ALL_SETUPS:
            name = run_name(setup, size, seed)
            folder = RUNS / name
            model = YOLO(str(folder / "weights/best.pt"))
            history = read_csv(folder / "results.csv")
            scores = [float(r["metrics/mAP50-95(B)"]) for r in history]
            assert scores[model.ckpt["epoch"]] == max(scores), name
            model.predict(str(first), device=device, predictor=EvaluationPredictor, **PREDICT)
            measured = timing(model, heldout, device)
            times = measured.pop("latency_ms")
            for i, value in enumerate(times, 1):
                samples.append({"run": name, "timed_image_index": i, "latency_ms": value})
            row = next(r for r in runs if r["run"] == name)
            row.update({f"same_session_{key}": measured[key] for key in METRICS[-3:]})
            del model
    write_csv(ANALYSIS / "latency_samples.csv", samples)


def input_images(records):
    # Match the evaluator: 256-square letterbox, RGB in [0, 1], including padding.
    resizer = LetterBox((PREDICT["imgsz"], PREDICT["imgsz"]), auto=False)
    images = [resizer(image=cv2.imread(str(DATA / "images" / r["file_name"]))) for r in records]
    return torch.from_numpy(np.stack(images)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255


def valid_region(record):
    size = PREDICT["imgsz"]
    width, height = int(record["width"]), int(record["height"])
    scale = min(size / width, size / height)
    w, h = round(width * scale), round(height * scale)
    x, y = round((size - w) / 2 - 0.1), round((size - h) / 2 - 0.1)
    return slice(y, y + h), slice(x, x + w)


def color_diagnostics(runs):
    records = read_csv(DATA / "heldout.csv")
    outputs, overview = [], []
    for row in runs:
        if row["setup"] not in CORRECTION_SETUPS:
            continue
        model = YOLO(str(RUNS / row["run"] / "weights/best.pt"))
        block = model.model.correction.eval()
        channels = ("gain_r", "gain_g", "gain_b", "brightness", "contrast")
        checks = []
        for offset in range(0, len(records), 32):
            batch = records[offset:offset + 32]
            images = input_images(batch)
            with torch.inference_mode():
                gain, brightness, contrast = block.adjustments(images)
                corrected = block(images)
            values = torch.cat((gain, brightness, contrast), dim=1).numpy()
            difference = (corrected - images).abs()
            for record, vector, delta in zip(batch, values, difference):
                y, x = valid_region(record)
                checks.append({"run": row["run"], "size_percent": row["size_percent"],
                               "setup": row["setup"], "seed": row["seed"],
                               "image_id": int(record["id"]), "file_name": record["file_name"],
                               "imbalance": float(record["imbalance"]),
                               **dict(zip(channels, map(float, vector))),
                               "pixel_mae": float(delta[:, y, x].mean())})
        outputs.extend(checks)
        summary = {k: row[k] for k in ("run", "size_percent", "setup", "seed")}
        for key in (*channels, "pixel_mae"):
            vector = np.array([v[key] for v in checks])
            summary[f"{key}_mean"] = float(vector.mean())
            for stat, value in zip(("p05", "median", "p95"), np.quantile(vector, [0.05, 0.5, 0.95])):
                summary[f"{key}_{stat}"] = float(value)
            if key in channels[:3]:
                x = [v["imbalance"] for v in checks]
                summary[f"{key}_pearson_r"] = float(np.corrcoef(x, vector)[0, 1]) if vector.std() else None
        overview.append(summary)
    write_csv(ANALYSIS / "correction_per_image.csv", outputs)
    write_csv(ANALYSIS / "correction_summary.csv", overview)
    return outputs


def figures(runs, paired, bins, diagnostics):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for size, axis in zip(SIZES, axes):
        for setup in ALL_SETUPS:
            values = [100 * r["ap50_95"] for r in runs if r["size_percent"] == size and r["setup"] == setup]
            color = "#78b8b2" if setup in CORRECTION_SETUPS else "#b8c5d7"
            axis.bar(setup, mean(values), color=color, width=0.66)
            axis.scatter([setup - 0.12, setup + 0.12], values, color="#203b58", zorder=3)
        axis.set(xticks=list(ALL_SETUPS), xlabel="Setup", title=f"{size}% training split")
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Held-out AP50:95 (%)")
    fig.suptitle("Detector accuracy across the five setups")
    fig.savefig(ANALYSIS / "accuracy.png", dpi=180)
    plt.close(fig)

    comparisons = list(COMPARISONS)[1:4]
    labels = ["Tuned  3 − 2", "Frozen  5 − 4", "Interaction"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharex=True, sharey=True, layout="constrained")
    for size, axis in zip(SIZES, axes):
        for i, (name, label) in enumerate(zip(comparisons, labels)):
            values = [100 * r["ap50_95"] for r in paired if r["size_percent"] == size and r["comparison"] == name]
            axis.scatter(values, [i - 0.12, i + 0.12], color="#166c73")
            axis.scatter(mean(values), i, marker="D", color="#152d48", s=48)
        axis.axvline(0, ls="--", color="0.55")
        axis.set(yticks=range(3), yticklabels=labels, xlabel="Paired change in AP50:95 (points)", title=f"{size}% training split")
    axes[0].invert_yaxis()
    fig.suptitle("Correction gains and their interaction by backbone state")
    fig.savefig(ANALYSIS / "paired_gains.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained")
    for axis, (size, setup) in zip(axes.flat, product(SIZES, CORRECTION_SETUPS)):
        rows = [r for r in diagnostics if r["size_percent"] == size and r["setup"] == setup]
        for label, color in zip(("r", "g", "b"), ("#b8464b", "#22805e", "#3864aa")):
            axis.scatter([d["imbalance"] for d in rows], [d[f"gain_{label}"] for d in rows],
                         s=4, alpha=0.20, color=color, label=label.upper(), rasterized=True)
        axis.axhline(1, color="0.5", ls="--", lw=1)
        axis.set_title(f"{size}% training · {'tuned' if setup == 3 else 'frozen'}")
    axes[0, 0].legend(frameon=False, ncols=3, markerscale=2)
    fig.supxlabel("Raw-image RGB channel imbalance")
    fig.supylabel("Predicted channel gain")
    fig.savefig(ANALYSIS / "gains_vs_imbalance.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for size, axis in zip(SIZES, axes):
        for name, label, color in zip(comparisons[:2], labels[:2], ("#6056a5", "#1b807b")):
            values = [[100 * r["ap50_95"] for r in bins if r["size_percent"] == size
                       and r["comparison"] == name and r["imbalance"] == band] for band in BIN_NAMES]
            axis.plot(BIN_NAMES, [mean(v) for v in values], "o-", color=color, label=label)
            for i, pair in enumerate(values):
                axis.scatter([i - 0.07, i + 0.07], pair, s=15, color=color, alpha=0.6)
        axis.axhline(0, ls="--", color="0.55")
        axis.set(title=f"{size}% training split", xlabel="Channel imbalance bin")
    axes[0].set_ylabel("Change in AP50:95 (points)")
    axes[0].legend(frameon=False)
    fig.savefig(ANALYSIS / "gains_by_imbalance.png", dpi=180)
    plt.close(fig)


def main():
    ANALYSIS.mkdir(exist_ok=True)
    runs, bins = collect()
    torch.set_num_threads(4)
    benchmark(runs)
    metrics = METRICS + tuple(f"same_session_{key}" for key in METRICS[-3:])
    paired = pairs(runs, metrics)
    mean_pairs = means(paired, ("size_percent", "comparison"), metrics)
    by_bin = pairs(bins, AP_METRICS, by_bin=True)
    size_shifts = []
    for seed in SEEDS:
        for comparison in list(COMPARISONS)[1:4]:
            changes = {r["size_percent"]: r for r in paired if r["seed"] == seed and r["comparison"] == comparison}
            size_shifts.append({"seed": seed, "comparison": comparison,
                                **{key: changes[100][key] - changes[25][key] for key in AP_METRICS}})
    write_csv(ANALYSIS / "all_runs.csv", runs)
    write_csv(ANALYSIS / "setup_means.csv", means(runs, ("size_percent", "setup"), metrics))
    write_csv(ANALYSIS / "paired_by_seed.csv", paired)
    write_csv(ANALYSIS / "paired_means.csv", mean_pairs)
    write_csv(ANALYSIS / "gain_change_100_minus_25.csv", size_shifts)
    write_csv(ANALYSIS / "imbalance_by_seed.csv", bins)
    write_csv(ANALYSIS / "imbalance_means.csv",
              means(bins, ("size_percent", "setup", "imbalance"), ("images", "boxes", *AP_METRICS)))
    write_csv(ANALYSIS / "imbalance_paired.csv", by_bin)
    write_csv(ANALYSIS / "imbalance_paired_means.csv",
              means(by_bin, ("size_percent", "comparison", "imbalance"), ("images", "boxes", *AP_METRICS)))
    diagnostics = color_diagnostics(runs)
    figures(runs, paired, by_bin, diagnostics)
    print("Verified 20 training/evaluation runs and saved the combined analysis.", flush=True)


if __name__ == "__main__":
    main()
