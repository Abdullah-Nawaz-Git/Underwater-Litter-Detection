# Learning Color for Underwater Litter Detection

This experiment compares five ways to adapt YOLOv8n to one-class litter detection on TrashCan-Instance. Each setup uses 25% and 100% of the training pool with seeds 42 and 123, for 20 runs of 512 updates each.

## 1. Set up the environment

Use Python 3.12 and curl. Run the commands from the folder containing this README. The commands below work on macOS and Linux.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Training automatically selects CUDA, Apple MPS, or CPU in that order. CPU training is slower. The original runs used Apple MPS. Different hardware can give slightly different scores.

## 2. Prepare the data and initial weights

~~~sh
python prepare_data.py
~~~

The first run needs internet access to download [TrashCan-Instance](https://conservancy.umn.edu/items/6dd6a960-c44a-4510-a679-efb8c82ebfb7) and the [YOLOv8n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). The script checks both downloads, merges 14 trash categories, and separates training, development, and evaluation by source video. Allow several GB of free space for data and training outputs.

If the downloads are already available, put the original TrashCan archive at `data/raw/dataset.zip` and the pretrained checkpoint at `weights/yolov8n.pt` before running the same command.

Check the printed counts. There should be 887 images in the smaller training subset, 3,613 in the full pool, 634 in development and 1,147 held out.

## 3. Run the experiments

Run these commands in order in the same environment.

~~~sh
python train_baselines.py
python evaluate_baselines.py
python analyze_experiments.py
python qualitative_examples.py
python video_cluster_sensitivity.py
python inference_ablation.py
~~~

All runs use geometric augmentation. S2 through S5 also use random RGB gains, brightness, and contrast during training.

| Setup | Detector input | Backbone |
| --- | --- | --- |
| S1 | Raw, geometry only | Fine-tuned |
| S2 | Raw | Fine-tuned |
| S3 | Learned correction | Fine-tuned |
| S4 | Raw | Frozen |
| S5 | Learned correction | Frozen |

To try a single run after data preparation, use the same settings for training and evaluation.

~~~sh
python train_baselines.py --setup 2 --size 25 --seed 42
python evaluate_baselines.py --setup 2 --size 25 --seed 42
~~~

The full training and evaluation commands skip completed runs. Use the same device for both stages. Run all 20 before starting the analysis commands. To start over, move the generated runs and analysis directories outside the project first.

## 4. Read the results

- `runs/` contains checkpoints, training histories, development thresholds, held-out predictions and error counts for each run.
- `analysis/all_runs.csv` and `analysis/setup_means.csv` contain per-run scores and two-seed averages. Multiply fractional AP by 100 to get points.
- `analysis/paired_by_seed.csv` compares matched runs. S3 minus S2 and S5 minus S4 isolate correction for the two backbone choices.
- `analysis/before_after.png` illustrates detections, misses and false alarms.
- `analysis/video_cluster_sensitivity.csv` and `analysis/size_sensitivity.csv` give AP differences in points across 800 paired resamples of the held-out videos.
- `analysis/inference_ablation.csv` compares the learned, fixed and bypassed transforms for the same eight correction checkpoints on CPU. This step does not retrain the detector.
