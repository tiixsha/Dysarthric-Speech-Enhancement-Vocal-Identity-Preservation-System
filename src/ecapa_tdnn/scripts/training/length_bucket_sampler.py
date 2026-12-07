# length_bucket_sampler.py
import numpy as np
import torch
from torch.utils.data import Sampler

class LengthBucketSampler(Sampler):
    """
    Groups samples into batches of similar audio duration so a batch
    is never forced to pad short clips up to one long outlier.
    """
    def __init__(self, lengths, batch_size, bucket_size_multiplier=50, shuffle=True):
        self.lengths = np.array(lengths)          # length (in samples) of each clip
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket_size = batch_size * bucket_size_multiplier

    def __iter__(self):
        indices = np.arange(len(self.lengths))
        if self.shuffle:
            np.random.shuffle(indices)

        # chop shuffled indices into large-ish buckets, sort each bucket by length,
        # then slice into batches — this keeps randomness across epochs while
        # ensuring each individual batch is length-similar
        batches = []
        for start in range(0, len(indices), self.bucket_size):
            bucket = indices[start:start + self.bucket_size]
            bucket = bucket[np.argsort(self.lengths[bucket])]
            for i in range(0, len(bucket), self.batch_size):
                batches.append(bucket[i:i + self.batch_size].tolist())

        if self.shuffle:
            np.random.shuffle(batches)

        for batch in batches:
            yield batch

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

# import pandas as pd
# df = pd.read_csv("manifests/split_manifest.csv")
# print(df.columns.tolist())
# print(df.head())