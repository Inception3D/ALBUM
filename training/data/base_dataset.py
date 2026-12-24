from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset


class BaseDataset(Dataset):

    def __init__(self, common_conf) -> None:
        super().__init__()
        self.img_size = int(common_conf.img_size)
        self.patch_size = int(common_conf.patch_size)

    def __getitem__(self, index: tuple[int, int, float]):
        sample_index, n_views, aspect_ratio = index[:3]
        return self.get_data(
            seq_index=sample_index,
            img_per_seq=n_views,
            aspect_ratio=aspect_ratio,
            **({'num_instances': int(index[3])} if len(index) == 4 else {}),
        )

    def get_data(self, **kwargs):
        raise NotImplementedError

    def get_target_shape(self, aspect_ratio: float) -> np.ndarray:
        short_size = int(self.img_size * aspect_ratio)
        short_size = short_size // self.patch_size * self.patch_size
        return np.array([short_size, self.img_size])
