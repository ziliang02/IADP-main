import random
from collections import defaultdict

import numpy as np
from torch.utils.data import Sampler


class RandomIdentitySampler(Sampler):
    """
    经典的 ReID batch 构造方式：每个 mini-batch 包含若干个身份，每个身份采样 num_instance 个样本。
    data_source: 数据列表，索引 0 位置为 pid
    """

    def __init__(self, data_source, batch_size, num_instance):
        if batch_size % num_instance != 0:
            raise ValueError("batch_size 应该能被 num_instance 整除")
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instance = num_instance
        self.num_identities = batch_size // num_instance

        self.index_dic = defaultdict(list)
        for index, data in enumerate(data_source):
            pid = data[0]
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

    def __iter__(self):
        batch_idxs_dict = {pid: idxs.copy() for pid, idxs in self.index_dic.items()}
        avai_pids = self.pids.copy()
        final_idxs = []

        while len(avai_pids) >= self.num_identities:
            selected_pids = random.sample(avai_pids, self.num_identities)
            for pid in selected_pids:
                idxs = batch_idxs_dict[pid]
                if len(idxs) < self.num_instance:
                    idxs = np.random.choice(self.index_dic[pid], size=self.num_instance, replace=True).tolist()
                else:
                    idxs = random.sample(idxs, self.num_instance)
                final_idxs.extend(idxs)

                # 移除已使用的索引
                batch_idxs_dict[pid] = [idx for idx in batch_idxs_dict[pid] if idx not in idxs]
                if len(batch_idxs_dict[pid]) < self.num_instance:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return len(self.data_source)

