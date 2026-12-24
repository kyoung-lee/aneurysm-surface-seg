import os

import numpy as np
from torch.utils.data import Dataset

from point.data_utils.train_dataset import pc_normalize


class TestDataset(Dataset):
    def __init__(self, root, point_index, has_global_id, shuffle_seed=None):
        test_dir = os.path.join(root, 'test')
        files = sorted(f for f in os.listdir(test_dir) if f.endswith('.txt'))
        if not files:
            raise FileNotFoundError(f'no .txt in {test_dir}')
        # Keep original order
        if shuffle_seed is not None:
            order = np.arange(len(files))
            np.random.RandomState(shuffle_seed).shuffle(order)
            files = [files[i] for i in order]
        self.datapath = [os.path.join(test_dir, f) for f in files]
        self.has_global_id = has_global_id
        z = np.load(point_index, allow_pickle=False)
        self.index = {str(k): (int(n), idx) for k, n, idx in zip(z['names'], z['n_rows'], z['idx'])}
        print(f'TestDataset: {len(self.datapath)} fragments in {test_dir}')

    def __getitem__(self, i):
        fn = self.datapath[i]
        data = np.loadtxt(fn).astype(np.float32)
        if self.has_global_id:
            data = data[:, 1:]
        point_set = data[:, 0:6]
        seg = np.where(data[:, -1] > 0, 1, 0)
        point_set[:, 0:3] = pc_normalize(point_set[:, 0:3])

        name = os.path.basename(fn)
        if name not in self.index:
            raise KeyError(f'point index has no entry for {name}')
        n, idx = self.index[name]
        if n != len(seg):
            raise ValueError(f'{name}: index made for {n} rows, file has {len(seg)}')
        return point_set[idx, :], np.array([1], dtype=np.int32), seg[idx]

    def __len__(self):
        return len(self.datapath)
