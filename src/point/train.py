import argparse
import datetime
import importlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from point import augmentation
from point.data_utils import folds
from point.data_utils.train_dataset import InternalDataset


class SegLoss(torch.nn.Module):
    def __init__(self, npoint, reg_scale=0.0, smooth=1.0):
        super().__init__()
        self.npoint, self.reg_scale, self.smooth = npoint, reg_scale, smooth

    def forward(self, pred, target, trans_feat=None):
        # CE + DICE
        ce = torch.nn.functional.nll_loss(pred, target)
        p = pred.exp()[:, 1].view(-1, self.npoint)
        g = (target == 1).float().view(-1, self.npoint)
        dice = 1.0 - (2.0 * (p * g).sum(1) + self.smooth) / (p.sum(1) + g.sum(1) + self.smooth)
        loss = ce + dice.mean()
        if self.reg_scale and trans_feat is not None:
            from point.models.pointnet2 import feature_transform_regularizer
            loss = loss + self.reg_scale * feature_transform_regularizer(trans_feat)
        return loss


def parse_args():
    p = argparse.ArgumentParser('Point-based aneurysm segmentation training')
    p.add_argument('--internal_root', type=str, required=True, help='dataset root (train/, test/, fold json)')
    p.add_argument('--fold_json', type=str, default=None, help='default: the fold json in --internal_root')
    p.add_argument('--output_dir', type=str, default='outputs/point')
    p.add_argument('--model', type=str, required=True, choices=['pointnet2', 'pointnext', 'point_transformer'])
    p.add_argument('--fold_idx', type=int, default=0)
    p.add_argument('--num_folds', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--npoint', type=int, default=2048)
    p.add_argument('--nsample_list', type=int, nargs='+', default=[16, 32], help='Point Transformer neighbourhoods')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--eta_min', type=float, default=1e-5, help='cosine schedule floor')
    p.add_argument('--early_stop', type=int, default=50, help='epochs without a new best val Dice (0 = off)')
    p.add_argument('--aug', type=str, nargs='*', default=[], choices=['flip', 'transpose', 'rotation', 'jitter'])
    p.add_argument('--no_scale_shift', action='store_true', help='disable random scaling + translation')
    return p.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True


def setup_logger(log_dir):
    log_dir.mkdir(exist_ok=True, parents=True)
    logger = logging.getLogger('train')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(str(log_dir / 'training.log'))
    fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)
    logger.addHandler(logging.StreamHandler())
    logger.propagate = False
    return logger


def create_model(args, device):
    if args.model == 'point_transformer':
        from point.models.point_transformer import SegmentationModel
        model = SegmentationModel(part_num=2, normal_channel=True, nsample_list=args.nsample_list)
    else:
        model = importlib.import_module(f'point.models.{args.model}').get_model(part_num=2, normal_channel=True)
    model = model.to(device)
    criterion = SegLoss(args.npoint, reg_scale=0.001 if args.model == 'pointnet2' else 0.0)
    return model, criterion


def augment(points, args):
    # Augmentation
    points = points.numpy()
    if 'flip' in args.aug or 'transpose' in args.aug:
        points = augmentation.flip_transpose(points, flip='flip' in args.aug, transpose='transpose' in args.aug)
    if not args.no_scale_shift:
        points[:, :, 0:3] = augmentation.random_scale(points[:, :, 0:3])
        points[:, :, 0:3] = augmentation.random_shift(points[:, :, 0:3])
    if 'rotation' in args.aug:
        points = augmentation.random_rotation(points)
    if 'jitter' in args.aug:
        points[:, :, 0:3] = augmentation.jitter(points[:, :, 0:3])
    return torch.Tensor(points)


def run_epoch(model, loader, criterion, device, optimizer=None, args=None):
    train = optimizer is not None
    model.train(train)
    loss_sum, total, tp, fp, fn = 0.0, 0, 0, 0, 0
    with torch.set_grad_enabled(train):
        for points, _, seg in tqdm(loader, leave=False):
            if train:
                points = augment(points, args)
            points, seg = points.float().to(device), seg.long().to(device)
            points = points.transpose(2, 1)
            if train:
                optimizer.zero_grad()
            label = torch.zeros(points.size(0), dtype=torch.long).to(device)
            seg_pred, trans_feat = model(points, label)
            seg_pred = seg_pred.contiguous().view(-1, 2)
            seg = seg.view(-1)
            loss = criterion(seg_pred, seg, trans_feat)
            if train:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * seg.numel()
            total += seg.numel()
            pred = seg_pred.max(dim=1)[1]
            tp += ((pred == 1) & (seg == 1)).sum().item()
            fp += ((pred == 1) & (seg == 0)).sum().item()
            fn += ((pred == 0) & (seg == 1)).sum().item()
    dice = 2.0 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
    return loss_sum / total, dice


def train(args, out_dir, device, logger):
    datasets = {split: InternalDataset(args.internal_root, npoints=args.npoint, fold_idx=args.fold_idx,
                                   num_folds=args.num_folds, mode=split, fold_json=args.fold_json)
                for split in ('train', 'val')}
    train_loader = torch.utils.data.DataLoader(datasets['train'], batch_size=args.batch_size, shuffle=True,
                                               num_workers=args.num_workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(datasets['val'], batch_size=args.batch_size, shuffle=False,
                                             num_workers=args.num_workers, drop_last=False)
    logger.info(f"train {len(datasets['train'])}, val {len(datasets['val'])} fragments")

    model, criterion = create_model(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)

    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    history = {'args': vars(args),
               'fold_json_md5': folds.md5(datasets['train'].fold_json),
               'train_files': [Path(p).name for p in datasets['train'].datapath],
               'val_files': [Path(p).name for p in datasets['val'].datapath],
               'epochs': []}
    best_dice, best_epoch = 0.0, 0

    def save(name, epoch, val):
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_dice': best_dice, **val,
                    'seed': args.seed, 'model_arch': args.model}, ckpt_dir / name)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_dice = run_epoch(model, train_loader, criterion, device, optimizer, args)
        val_loss, val_dice = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        val = {'val_loss': val_loss, 'val_dice': val_dice}
        history['epochs'].append({'epoch': epoch, 'lr': scheduler.get_last_lr()[0],
                                  'train_loss': train_loss, 'train_dice': train_dice, **val})
        (out_dir / 'history.json').write_text(json.dumps(history, indent=2))
        logger.info(f"epoch {epoch}/{args.epochs}  train loss {train_loss:.4f} dice {train_dice:.4f}  "
                    f"val loss {val_loss:.4f} dice {val_dice:.4f}")

        # Save best val Dice
        if val_dice > best_dice:
            best_dice, best_epoch = val_dice, epoch
            save('best_dice_model.pth', epoch, val)
            logger.info(f"  new best val Dice {val_dice:.4f}")
        if epoch == args.epochs:
            save('last_model.pth', epoch, val)

        if args.early_stop and epoch - best_epoch >= args.early_stop:
            logger.info(f"early stop at epoch {epoch}")
            break

    result = {'best_val_dice': best_dice, 'best_dice_epoch': best_epoch, 'epochs_run': epoch}
    (out_dir / 'result.json').write_text(json.dumps(result, indent=2))
    logger.info(f"done: best val Dice {best_dice:.4f} at epoch {best_epoch}")


def main():
    args = parse_args()
    set_seed(args.seed)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = Path(args.output_dir) / args.model / f'fold_{args.fold_idx}_{stamp}'
    logger = setup_logger(out_dir)
    logger.info(f'args: {vars(args)}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(args, out_dir, device, logger)


if __name__ == '__main__':
    main()
