"""Compare learned, development-mean, and bypassed color transforms on CPU."""
import csv, json
from pathlib import Path
from itertools import product
from contextlib import redirect_stdout
import io

from analyze_experiments import input_images, read_csv, ANALYSIS, DATA, RUNS
from evaluate_baselines import YOLO, predict_split, coco_metrics, COCO
import torch
from torch import nn

class FixedColor(nn.Module):
    def __init__(self, vec):
        super().__init__()
        self.register_buffer("values", vec.reshape(1, 5, 1, 1))

    def forward(self, x):
        p = self.values
        return ((x * p[:, :3] - .5) * p[:, 4:5] + .5 + p[:, 3:4]).clamp(0, 1)

@torch.inference_mode()
def mean_settings(block, dev):
    # Estimate just one vector per checkpoint using development images only.
    values = []
    for i in range(0, len(dev), 32):
        x = input_images(dev[i:i+32])
        values.append(torch.cat(block.adjustments(x), dim=1))
    return torch.cat(values).mean(0)

def main():
    torch.set_num_threads(4)
    data = DATA
    ANALYSIS.mkdir(exist_ok=True)
    dev = read_csv(data / "development.csv")
    with redirect_stdout(io.StringIO()):
        test = COCO(str(data / "heldout_coco.json"))
    assert len(dev) == 634 and len(test.imgs) == 1147
    with open(ANALYSIS / "inference_ablation.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["size", "setup", "seed", "mode", "ap", "ap50", "small", "original_ap",
                         "dev_mean_r", "dev_mean_g", "dev_mean_b", "dev_mean_brightness", "dev_mean_contrast"])
        for size, setup, seed in product([25, 100], [3, 5], [42, 123]):
            run = RUNS / f"setup{setup}_data{size}_seed{seed}"
            ref = json.loads((run / "evaluation.json").read_text())["ap50_95"]
            model = YOLO(str(run / "weights/best.pt"))
            block = model.model.correction.eval()
            vec = mean_settings(block, dev)
            for mode, module in [("learned", block), ("fixed", FixedColor(vec)), ("bypass", nn.Identity())]:
                model.model.correction = module.eval()
                counts = []
                hook = module.register_forward_hook(lambda m, args, out: counts.append(len(out)))
                pred = predict_split(model, test, "heldout", "cpu")
                hook.remove()
                assert sum(counts) >= len(test.imgs), "Correction module was not invoked on all images"
                result = coco_metrics(test, pred, test.imgs)
                ap = result["ap50_95"]
                if mode == "learned":
                    assert abs(ap - ref) < 0.002, (ap, ref)
                writer.writerow([size,setup,seed,mode,ap,result["ap50"],result["ap_small"],ref,*vec.tolist()])
                f.flush()
                print(run.name, mode, round(100*ap, 5), "original",round(100*ref,5),flush=True)
if __name__ == "__main__":
    main()
