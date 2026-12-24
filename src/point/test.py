import argparse
import datetime
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from tqdm import tqdm

from point.data_utils.test_dataset import TestDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model(args):
    if args.model == 'point_transformer':
        from point.models.point_transformer import SegmentationModel
        model = SegmentationModel(part_num=2, normal_channel=True, nsample_list=args.nsample_list)
    else:
        model = importlib.import_module(f'point.models.{args.model}').get_model(part_num=2, normal_channel=True)
    model = model.to(device)
    ckpt = torch.load(args.model_path, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


@torch.no_grad()
def run_inference(model, loader):
    preds = []
    for batch_idx, (points, _, seg) in enumerate(tqdm(loader, desc='inference')):
        points = points.float().to(device)
        label = torch.zeros(points.size(0), dtype=torch.long).to(device)
        seg_pred, _ = model(points.transpose(2, 1), label)
        for i in range(points.size(0)):
            k = batch_idx * loader.batch_size + i
            preds.append({'sample_id': Path(loader.dataset.datapath[k]).stem,
                          'points': points[i].cpu().numpy(),
                          'true_labels': seg[i].numpy(),
                          'pred_labels': seg_pred[i].max(1)[1].cpu().numpy(),
                          'pred_probs': torch.softmax(seg_pred[i], dim=1)[:, 1].cpu().numpy()})
    return preds


def metrics(true, pred, prob):
    dice = {}
    for cls_idx, name in [(0, 'vessel'), (1, 'aneurysm')]:
        p, t = pred == cls_idx, true == cls_idx
        dice[name] = float(2.0 * np.logical_and(p, t).sum() / (p.sum() + t.sum() + 1e-10))
    try:
        auc = roc_auc_score(true, prob)
    except ValueError:
        auc = 0.0
    cm = confusion_matrix(true, pred, labels=[0, 1])
    return {'dice_aneurysm': dice['aneurysm'], 'dice_vessel': dice['vessel'],
            'precision': float(precision_score(true, pred, zero_division=0)),
            'recall': float(recall_score(true, pred, zero_division=0)),
            'f1_score': float(f1_score(true, pred, zero_division=0)),
            'accuracy': float(np.mean(true == pred)), 'auc_score': float(auc),
            'confusion_matrix': {'tn': int(cm[0, 0]), 'fp': int(cm[0, 1]), 'fn': int(cm[1, 0]), 'tp': int(cm[1, 1])},
            'num_points': int(len(true))}


def save_prediction_txt(p, path):
    with open(path, 'w') as f:
        f.write('# x y z nx ny nz true_label pred_label pred_prob\n')
        for pt, t, l, q in zip(p['points'], p['true_labels'], p['pred_labels'], p['pred_probs']):
            f.write(' '.join(f'{v:.6f}' for v in pt[:6]) + f' {t} {l} {q:.6f}\n')


def evaluate(model, name, dataset, out_dir, args):
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.num_workers, drop_last=False)
    preds = run_inference(model, loader)
    per_sample = [{'sample_id': p['sample_id'], **metrics(p['true_labels'], p['pred_labels'], p['pred_probs'])}
                  for p in preds]
    pooled = metrics(*(np.concatenate([p[k] for p in preds]) for k in ('true_labels', 'pred_labels', 'pred_probs')))
    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / 'per_sample_metrics.json').write_text(json.dumps(per_sample, indent=2))
    (d / 'pooled_metrics.json').write_text(json.dumps(pooled, indent=2))
    if args.save_predictions:
        (d / 'predictions').mkdir(exist_ok=True)
        for p in preds:
            save_prediction_txt(p, d / 'predictions' / f"{p['sample_id']}.txt")
    mean_dice = np.mean([s['dice_aneurysm'] for s in per_sample])
    print(f'{name}: {len(per_sample)} fragments, mean aneurysm Dice {mean_dice:.4f}')


def main():
    p = argparse.ArgumentParser('Point-based aneurysm segmentation test')
    p.add_argument('--model', type=str, required=True, choices=['pointnet2', 'pointnext', 'point_transformer'])
    p.add_argument('--model_path', type=str, required=True, help='best_dice_model.pth')
    p.add_argument('--nsample_list', type=int, nargs='+', default=[16, 32])
    p.add_argument('--point_index', type=str, required=True, help='fixed test points (make_test_points.py)')
    p.add_argument('--internal_root', type=str, default=None, help='internal test set root (contains test/)')
    p.add_argument('--rbwh_root', type=str, default=None, help='external test set root (contains test/)')
    p.add_argument('--output_dir', type=str, default='outputs/point_test')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--save_predictions', action='store_true', help='write per-point predictions')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if not (args.internal_root or args.rbwh_root):
        p.error('give --internal_root and/or --rbwh_root')

    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.output_dir) / args.model / f'{Path(args.model_path).parent.parent.name}_{stamp}'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'args.json').write_text(json.dumps(vars(args), indent=2))
    set_seed(args.seed)
    model = load_model(args)
    if args.internal_root:
        evaluate(model, 'internal', TestDataset(args.internal_root, args.point_index, has_global_id=True), out_dir, args)
    if args.rbwh_root:
        evaluate(model, 'rbwh', TestDataset(args.rbwh_root, args.point_index, has_global_id=False, shuffle_seed=42), out_dir, args)
    print(f'results in {out_dir}')


if __name__ == '__main__':
    main()
