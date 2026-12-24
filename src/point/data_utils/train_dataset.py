import numpy as np
from torch.utils.data import Dataset

from point.data_utils.folds import internal_files, resolve_fold_json


def pc_normalize(pc):
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
    pc = pc / m
    return pc


class InternalDataset(Dataset):
    def __init__(self, root, npoints=2048, fold_idx=0, num_folds=5, mode='train', fold_json=None):
        self.npoints = npoints
        # Keep seed
        np.random.seed(42)
        self.fold_json = None if mode == 'test' else resolve_fold_json(root, fold_json)
        self.datapath = internal_files(root, mode, fold_idx, num_folds, fold_json)
        print(f"InternalDataset: {mode}, {len(self.datapath)} fragments (fold {fold_idx}/{num_folds})")
        self.cache = {}
        self.cache_size = 20000

    def __getitem__(self, index):
        if index in self.cache:
            point_set, cls, seg = self.cache[index]
        else:
            data = np.loadtxt(self.datapath[index]).astype(np.float32)[:, 1:]
            point_set = data[:, 0:6]
            seg = data[:, -1].astype(np.int32)
            cls = np.array([1]).astype(np.int32)
            if len(self.cache) < self.cache_size:
                self.cache[index] = (point_set, cls, seg)

        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

        # Pad small fragments
        if len(seg) < 1000:
            additional_choice = np.random.choice(len(seg), 1000 - len(seg), replace=True)
            point_set = np.vstack([point_set, point_set[additional_choice]])
            seg = np.hstack([seg, seg[additional_choice]])
        choice = np.random.choice(len(seg), self.npoints, replace=len(seg) < self.npoints)
        point_set = point_set[choice, :]
        seg = seg[choice]
        return point_set, cls, seg

    def __len__(self):
        return len(self.datapath)
