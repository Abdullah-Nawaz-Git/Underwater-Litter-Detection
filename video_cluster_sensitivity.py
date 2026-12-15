"""Bootstrap paired AP differences by video for all objects and small objects."""
import csv, io, json
from pathlib import Path
from contextlib import redirect_stdout
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'analysis'
# Use the project bootstrap procedure for the same video draws.
N_RESAMPLES, RNG_SEED = 800, 670

def average_precision(mask_tp, mask_fp, copies, total_gt, recall_grid):
    # Repeating a video repeats all its detections and ground truths. Each
    # per-image match stays the same and tied scores keep their original order.
    tp = np.cumsum(copies * mask_tp)
    fp = np.cumsum(copies * mask_fp)
    recall = tp / total_gt
    precision = tp / (tp + fp + np.spacing(1))
    interpolated = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, recall_grid)
    found = indices < len(tp)
    return interpolated[indices[found]].sum() / len(recall_grid)


def model_samples(matches, video_draws):
    videos, true_pos, false_pos, gt_count, recall_grid = matches
    values = []
    for draw in video_draws:
        copies = draw[videos]
        total_gt = draw @ gt_count
        values.append(np.mean([average_precision(tp, fp, copies, total_gt, recall_grid)
                               for tp, fp in zip(true_pos, false_pos)]))
    return np.array(values)

def matches(gt, predictions, vid, small):
    with redirect_stdout(io.StringIO()):
        evaluator = COCOeval(gt, gt.loadRes(predictions), 'bbox')
        idx = 1 if small else 0
        evaluator.params.areaRng = [evaluator.params.areaRng[idx]]
        evaluator.params.areaRngLbl = ['small' if small else 'all']
        evaluator.evaluate()
    images = [im for im in evaluator.evalImgs if im is not None]
    scores = np.concatenate([im['dtScores'] for im in images])
    rank = np.argsort(-scores, kind='stable')
    video = np.repeat([vid[im['image_id']] for im in images], [len(im['dtScores']) for im in images])[rank]
    matched = np.concatenate([im['dtMatches'] for im in images], axis=1)[:,rank] != 0
    ignore = np.concatenate([im['dtIgnore'] for im in images], axis=1)[:,rank]
    gt_counts = np.bincount([vid[im['image_id']] for im in images],
                            weights=[np.count_nonzero(im['gtIgnore'] == 0) for im in images],
                            minlength=len(set(vid.values())))
    return video, matched & ~ignore, ~matched & ~ignore, gt_counts, evaluator.params.recThrs

def main():
    OUTPUT.mkdir(exist_ok=True)
    data = ROOT / 'data/prepared'
    with open(data/'heldout.csv') as fd:
        records = list(csv.DictReader(fd))
    ids = {v:i for i,v in enumerate(sorted(set(r['video'] for r in records)))}
    vid = {int(r['id']):ids[r['video']] for r in records}
    n=len(ids)
    draws = np.random.default_rng(RNG_SEED).multinomial(n, np.full(n,1/n), size=N_RESAMPLES)
    draws = np.vstack((np.ones(n,dtype=int),draws))
    with redirect_stdout(io.StringIO()):
        gt = COCO(str(data/'heldout_coco.json'))
    with open(OUTPUT / 'size_sensitivity.csv','w',newline='') as fd:
        out = csv.writer(fd)
        out.writerow(['metric','contrast','size','points','p2.5','p97.5'])
        for small in [False,True]:
            metric = 'ap_small' if small else 'ap50_95'
            d={}
            for size in (25,100):
                ap = {}
                for s in (1,2,3,4,5):
                    by_seed=[]
                    for seed in (42,123):
                        run=ROOT / 'runs'/f'setup{s}_data{size}_seed{seed}'
                        pred=json.loads((run/'heldout_predictions.json').read_text())
                        a=model_samples(matches(gt,pred,vid,small),draws)
                        expected=json.loads((run/'evaluation.json').read_text())[metric]
                        assert abs(a[0]-expected)<1e-10 and np.isfinite(a).all()
                        by_seed.append(a)
                    ap[s]=100*np.mean(by_seed,axis=0)
                    print(metric,size,s,round(ap[s][0],4),flush=True)
                d[size]={'tuned':ap[3]-ap[2], 'frozen':ap[5]-ap[4], 'freeze_raw':ap[4]-ap[2]}
                d[size]['interaction']=d[size]['frozen']-d[size]['tuned']
                d[size]['augmentation']=ap[2]-ap[1]
                d[size]['frozen_correction_vs_tuned']=ap[5]-ap[2]
            d['100 minus 25']={k:d[100][k]-d[25][k] for k in d[25]}
            for size,vals in d.items():
                for k,v in vals.items():
                    out.writerow([metric,k,size,v[0],*np.quantile(v[1:],[.025,.975])])
            fd.flush()
    # Also export the six overall AP comparisons by training size.
    with open(OUTPUT / 'size_sensitivity.csv') as stream:
        rows = list(csv.DictReader(stream))
    with open(OUTPUT / 'video_cluster_sensitivity.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['data_percent','contrast','ap_points','p02_5','p97_5','video_clusters','resamples'])
        for size in ('25','100'):
            for source,label in [('augmentation','2 - 1'), ('tuned','3 - 2'), ('frozen','5 - 4'),
                                 ('interaction','interaction'), ('freeze_raw','4 - 2'), ('frozen_correction_vs_tuned','5 - 2')]:
                r = next(t for t in rows if t['size']==size and t['metric']=='ap50_95' and t['contrast']==source)
                writer.writerow([size,label,r['points'],r['p2.5'],r['p97.5'],n,N_RESAMPLES])

if __name__=='__main__':
    main()
