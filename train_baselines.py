"""Train matched YOLOv8n litter detection experiments."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL_CONFIG = ROOT / ".work/ultralytics"
LOCAL_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(LOCAL_CONFIG))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from ultralytics import settings
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.models.yolo.detect import DetectionTrainer

from color_correction import BRIGHTNESS_LIMIT, CONTRAST_LIMIT, GAIN_LIMIT, CorrectionDetector
from prepare_data import DATA, write_json

BACKBONE = tuple(range(10))  # YOLOv8n layers 0–9, ending in SPPF
SEEDS = (42, 123)
SIZES = (25, 100)
SETUPS = {1: "geometry only", 2: "geometry + color", 4: "geometry + color, frozen backbone"}
CORRECTION_SETUPS = {3: "learned correction, fine-tuned backbone", 5: "learned correction, frozen backbone"}
ALL_SETUPS = dict(sorted((SETUPS | CORRECTION_SETUPS).items()))
WEIGHTS = ROOT / "weights/yolov8n.pt"
RUNS = ROOT / "runs"
IMG_SIZE = 256
BATCH = 8
EPOCHS = 4
STEPS_PER_EPOCH = 128
UPDATES = EPOCHS * STEPS_PER_EPOCH
COLOR_GAIN = 0.10
BRIGHTNESS = 0.08
CONTRAST = 0.15


def default_device():
    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_name(setup, size, seed):
    return f"setup{setup}_data{size}_seed{seed}"


class MatchedSampler(torch.utils.data.Sampler):
    """Continue shuffled passes through a split across validation boundaries."""

    def __init__(self, size, samples_per_epoch, seed):
        self.size = size
        self.samples_per_epoch = samples_per_epoch
        self.generator = torch.Generator().manual_seed(seed)
        self.order = iter(())

    def __iter__(self):
        for _ in range(self.samples_per_epoch):
            index = next(self.order, None)
            if index is None:
                self.order = iter(torch.randperm(self.size, generator=self.generator).tolist())
                index = next(self.order)
            yield index

    def __len__(self):
        return self.samples_per_epoch


def color_augment(images, generator):
    # Draw one adjustment per image. A separate RNG preserves the geometry draws.
    values = (2 * torch.rand((len(images), 5, 1, 1), generator=generator) - 1).to(images.device)
    gain = 1 + COLOR_GAIN * values[:, :3]
    brightness = BRIGHTNESS * values[:, 3:4]
    contrast = 1 + CONTRAST * values[:, 4:5]
    return ((images * gain - 0.5) * contrast + 0.5 + brightness).clamp(0, 1)


def backbone_state(model):
    return {f"{i}.{name}": value.detach().cpu().clone()
            for i in BACKBONE for name, value in model.model[i].state_dict().items()}


def has_gradient(module):
    return any(p.grad is not None and bool(p.grad.detach().abs().max() > 0)
               for p in module.parameters())


class BaselineTrainer(DetectionTrainer):
    def __init__(self, overrides, use_color, learn_correction=False, matched_initial_sha=None):
        super().__init__(overrides=overrides)
        self.use_color = use_color
        self.learn_correction = learn_correction
        self.matched_initial_sha = matched_initial_sha
        self.correction_check = {}
        self.color_rng = torch.Generator().manual_seed(self.args.seed + 1000)
        self.updates = 0
        self.peak_mps_bytes = 0
        self.freeze_check = {}
        self.add_callback("on_train_start", self.record_initial_state)
        self.add_callback("on_train_epoch_end", self.verify_frozen_state)
        self.add_callback("on_train_epoch_end", self.verify_correction_state)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if not self.learn_correction:
            return super().get_model(cfg, weights, verbose)
        model = CorrectionDetector(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        if weights:
            model.load(weights)
        return model

    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        if len(dataset) != len(Path(dataset_path).read_text().splitlines()):
            raise RuntimeError("Some listed training images failed dataset loading.")
        generator = torch.Generator().manual_seed(self.args.seed)
        sampler = MatchedSampler(len(dataset), batch_size * STEPS_PER_EPOCH, self.args.seed)
        return InfiniteDataLoader(dataset, batch_size=batch_size, sampler=sampler,
                                  collate_fn=dataset.collate_fn, num_workers=self.args.workers,
                                  worker_init_fn=seed_worker, generator=generator)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.use_color:
            batch["img"] = color_augment(batch["img"], self.color_rng)
        if self.args.freeze and self.updates == 0:
            # This is the first real training batch. A nonzero input gradient
            # verifies that a front-end module could learn through the backbone.
            self.probe_image = batch["img"].requires_grad_()
        return batch

    def record_initial_state(self, trainer):
        fingerprint = hashlib.sha256()
        for name, value in self.model.state_dict().items():
            if not name.startswith("correction."):
                fingerprint.update(value.detach().cpu().numpy().tobytes())
        self.initial_sha256 = fingerprint.hexdigest()
        if self.matched_initial_sha is not None and self.initial_sha256 != self.matched_initial_sha:
            raise RuntimeError("Detector initialization disagrees with the matched baseline.")
        if self.learn_correction:
            block = self.model.correction
            probe = torch.linspace(0, 1, 3 * 64 * 64, device=self.device).reshape(1, 3, 64, 64)
            with torch.no_grad():
                identity_error = float((block(probe) - probe).abs().max())
            self.correction_initial = {k: v.detach().cpu().clone() for k, v in block.state_dict().items()}
            self.correction_check = {"identity_max_abs_error": identity_error,
                                     "parameters": sum(p.numel() for p in block.parameters())}
            assert identity_error < 1e-6 and self.correction_check["parameters"] < 20_000
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.loop_start = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.args.freeze:
            self.frozen_initial = backbone_state(self.model)
            self.neck_initial = self.model.model[12].cv1.conv.weight.detach().cpu().clone()
            self.head_initial = self.model.model[-1].cv2[0][-1].weight.detach().cpu().clone()

    def optimizer_step(self):
        if self.device.type == "mps":
            self.peak_mps_bytes = max(self.peak_mps_bytes, torch.mps.driver_allocated_memory())
        if self.learn_correction and self.updates in (0, 2):
            block = self.model.correction
            # The zero-initialized head learns first. The thumbnail CNN then
            # starts seeing gradients once the head weights have moved.
            # Warm-up gives the head weights zero LR at the first update.
            module = block.head if self.updates == 0 else block.features
            gradients = [p.grad for p in module.parameters() if p.grad is not None]
            key = "head_gradient_update_1" if self.updates == 0 else "cnn_gradient_update_3"
            value = max(float(g.abs().max()) for g in gradients)
            assert value > 0 and all(bool(torch.isfinite(g).all()) for g in gradients)
            self.correction_check[key] = value
        if self.args.freeze and self.updates == 0:
            backbone = [self.model.model[i] for i in BACKBONE]
            bn = [m for layer in backbone for m in layer.modules() if isinstance(m, torch.nn.BatchNorm2d)]
            grad = self.probe_image.grad
            self.freeze_check = {
                "backbone_layers": list(BACKBONE),
                "batch_norm_layers": len(bn),
                "batch_norm_in_eval_mode": bool(bn) and all(not m.training for m in bn),
                "backbone_parameters_frozen": all(not p.requires_grad and p.grad is None
                                                   for layer in backbone for p in layer.parameters()),
                "neck_received_gradient": has_gradient(self.model.model[12]),
                "head_received_gradient": has_gradient(self.model.model[-1]),
                "input_gradient_max_abs": float(grad.abs().max()) if grad is not None else 0.0,
                "input_gradient_finite": grad is not None and bool(torch.isfinite(grad).all()),
            }
            check = self.freeze_check
            assert check["input_gradient_max_abs"] > 0 and all(check[k] for k in (
                "batch_norm_in_eval_mode", "backbone_parameters_frozen", "neck_received_gradient",
                "head_received_gradient", "input_gradient_finite"))
            del self.probe_image
        super().optimizer_step()
        self.updates += 1

    def verify_frozen_state(self, trainer):
        if not self.args.freeze:
            return
        self.freeze_check["compared_backbone_tensors"] = len(self.frozen_initial)
        current = backbone_state(self.model)
        unchanged = all(torch.equal(value, self.frozen_initial[name]) for name, value in current.items())
        self.freeze_check["backbone_state_unchanged"] = unchanged
        self.freeze_check["neck_updated"] = not torch.equal(
            self.neck_initial, self.model.model[12].cv1.conv.weight.detach().cpu())
        self.freeze_check["head_updated"] = not torch.equal(
            self.head_initial, self.model.model[-1].cv2[0][-1].weight.detach().cpu())
        assert unchanged and self.freeze_check["neck_updated"] and self.freeze_check["head_updated"]
        write_json(self.save_dir / "freeze_check.json", self.freeze_check)

    def verify_correction_state(self, trainer):
        if self.learn_correction:
            changes = {k: float((v.detach().cpu() - self.correction_initial[k]).abs().max())
                       for k, v in self.model.correction.state_dict().items()}
            self.correction_check["head_max_weight_change"] = max(v for k, v in changes.items() if k.startswith("head."))
            self.correction_check["cnn_max_weight_change"] = max(v for k, v in changes.items() if k.startswith("features."))
            assert self.correction_check["head_max_weight_change"] > 0
            assert self.correction_check["cnn_max_weight_change"] > 0
            write_json(self.save_dir / "correction_check.json", self.correction_check)

    def final_eval(self):
        # Every epoch already uses development AP50:95 to select the best EMA weights.
        self.loop_seconds = time.perf_counter() - self.loop_start


def training_config(setup, size, seed, device=None):
    """Settings to use for a matched baseline or correction run."""
    return dict(model=str(WEIGHTS), data=str(DATA / f"train{size}.yaml"), task="detect",
                  project=str(RUNS), name=run_name(setup, size, seed), exist_ok=True, device=device or default_device(),
                  seed=seed, deterministic=False, imgsz=IMG_SIZE, batch=BATCH, nbs=BATCH,
                  epochs=EPOCHS, patience=0, workers=0, amp=False,
                  optimizer="AdamW", lr0=0.001, lrf=0.10, cos_lr=True, momentum=0.9,
                  weight_decay=0.0005, warmup_epochs=0.5, warmup_bias_lr=0.001,
                  freeze=list(BACKBONE) if setup in (4, 5) else 0,
                  hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, mosaic=0.0, mixup=0.0, cutmix=0.0,
                  close_mosaic=0, degrees=0.0, translate=0.05, scale=0.15, fliplr=0.5, flipud=0.0,
                  val=True, plots=False, save=True, verbose=False, cache=False)


def train(setup, size, seed, device=None):
    folder = RUNS / run_name(setup, size, seed)
    if (folder / "training.json").is_file() and (folder / "weights/best.pt").is_file():
        print(f"Already trained: {folder.name}", flush=True)
        return folder
    if folder.exists():
        # Preserve interrupted runs without mixing their logs or checkpoints with a fresh run.
        folder.rename(folder.with_name(f"{folder.name}.incomplete-{time.time_ns()}"))
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)

    settings.update({"sync": False, "tensorboard": False})
    torch.set_num_threads(4)
    start = time.perf_counter()
    learned = setup in CORRECTION_SETUPS
    reference = RUNS / run_name(setup - 1, size, seed) / "training.json"
    matched_initial_sha = None
    if learned and reference.is_file():
        matched_initial_sha = json.loads(reference.read_text())["initial_model_sha256"]
    trainer = BaselineTrainer(training_config(setup, size, seed, device), use_color=setup != 1,
                              learn_correction=learned, matched_initial_sha=matched_initial_sha)
    trainer.train()
    if trainer.updates != UPDATES or not (folder / "weights/best.pt").is_file():
        raise RuntimeError(f"Incomplete run: {trainer.updates} of {UPDATES} updates")
    if trainer.device.type == "cuda":
        memory = torch.cuda.max_memory_allocated(trainer.device)
        memory_kind = "CUDA peak allocated tensor bytes"
    elif trainer.device.type == "mps":
        memory = trainer.peak_mps_bytes
        memory_kind = "Maximum sampled MPS driver bytes after backward, before optimizer step"
    else:
        memory = None
        memory_kind = None
    write_json(folder / "training.json", {
        "setup": setup, "size_percent": size, "seed": seed, "description": ALL_SETUPS[setup],
        "device": str(trainer.device), "image_size": IMG_SIZE, "batch_size": BATCH,
        "steps_per_epoch": STEPS_PER_EPOCH, "optimizer_updates": trainer.updates,
        "initial_model_sha256": trainer.initial_sha256, "train_seconds": trainer.loop_seconds,
        "train_wall_seconds_including_setup": time.perf_counter() - start,
        "total_parameters": trainer.parameters, "trainable_parameters": trainer.trainable,
        "peak_memory_bytes": memory, "memory_measurement": memory_kind,
        "color_limits": {"rgb_gain": COLOR_GAIN, "brightness": BRIGHTNESS, "contrast": CONTRAST}
                        if setup != 1 else None,
        **({"learned_correction_limits": {"rgb_gain": GAIN_LIMIT, "brightness": BRIGHTNESS_LIMIT,
                                          "contrast": CONTRAST_LIMIT}} if learned else {}),
    })
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=int, choices=ALL_SETUPS, nargs="+", default=list(ALL_SETUPS))
    parser.add_argument("--size", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    for seed in args.seed:
        for size in args.size:
            for setup in args.setup:
                train(setup, size, seed, args.device)
