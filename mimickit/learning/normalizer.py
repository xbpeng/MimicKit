import numpy as np
import torch

import util.mp_util as mp_util
from util.logger import Logger

class Normalizer(torch.nn.Module):
    def __init__(self, shape, device, init_mean=None, init_std=None, min_std=1e-4, clip=np.inf, dtype=torch.float):
        super().__init__()
        
        self._min_var = min_std * min_std
        self._clip = clip
        self.dtype = dtype
        self._build_params(shape, device, init_mean, init_std)
        return

    @torch.no_grad()
    def record(self, x):
        shape = self.get_shape()
        assert len(x.shape) > len(shape), \
            "Normalizer expecting input with more than {:d} dims, but got shape {}".format(len(shape), tuple(x.shape))
        assert x.shape[len(x.shape) - len(shape):] == shape, \
            "Normalizer shape mismatch, expecting trailing dims {}, but got input shape {}".format(tuple(shape), tuple(x.shape))

        x = x.flatten(start_dim=0, end_dim=len(x.shape) - len(shape) - 1)
        batch_count = x.shape[0]

        if (batch_count > 0):
            batch_var, batch_mean = torch.var_mean(x, dim=0, correction=0)

            merge_count, merge_mean, merge_var = self._merge_stats(self._new_count, self._new_mean, self._new_var,
                                                             batch_count, batch_mean, batch_var)

            self._new_count = merge_count
            self._new_mean[:] = merge_mean
            self._new_var[:] = merge_var
        return

    @torch.no_grad()
    def update(self):
        global_count = mp_util.reduce_sum(self._new_count)
        if (global_count > 0):
            w_local = self._new_count / global_count
            global_mean = mp_util.reduce_sum(w_local * self._new_mean)
            global_var = mp_util.reduce_sum(w_local * (self._new_var + torch.square(self._new_mean - global_mean)))

            merge_count, merge_mean, merge_var = self._merge_stats(self._count[0].double(), self._mean, torch.square(self._std),
                                                             global_count, global_mean, global_var)
            merge_std = torch.sqrt(torch.clamp_min(merge_var, self._min_var))

            self._count[:] = merge_count
            self._mean[:] = merge_mean
            self._std[:] = merge_std

            self._new_count = 0
            self._new_mean.zero_()
            self._new_var.zero_()
        return

    def get_shape(self):
        return self._mean.shape

    def get_count(self):
        return self._count

    def get_mean(self):
        return self._mean

    def get_std(self):
        return self._std

    def set_mean_std(self, mean, std):
        shape = self.get_shape()
        
        assert mean.shape == shape and std.shape == shape, \
            "Normalizer shape mismatch, expecting {}, but got {} and {}".format(tuple(shape), tuple(mean.shape), tuple(std.shape))
        
        self._mean[:] = mean
        self._std[:] = std
        return

    def normalize(self, x):
        norm_x = (x - self._mean) / self._std
        norm_x = torch.clamp(norm_x, -self._clip, self._clip)
        return norm_x.type(self.dtype)

    def unnormalize(self, norm_x):
        x = norm_x * self._std + self._mean
        return x.type(self.dtype)
    
    def _build_params(self, shape, device, init_mean, init_std):
        self._count = torch.nn.Parameter(torch.zeros([1], device=device, requires_grad=False, dtype=torch.long), requires_grad=False)
        self._mean = torch.nn.Parameter(torch.zeros(shape, device=device, requires_grad=False, dtype=self.dtype), requires_grad=False)
        self._std = torch.nn.Parameter(torch.ones(shape, device=device, requires_grad=False, dtype=self.dtype), requires_grad=False)
        
        if init_mean is not None:
            assert init_mean.shape == shape, \
                "Normalizer init mean shape mismatch, expecting {}, but got {}".format(tuple(shape), tuple(init_mean.shape))
            self._mean[:] = init_mean

        if init_std is not None:
            assert init_std.shape == shape, \
                "Normalizer init std shape mismatch, expecting {}, but got {}".format(tuple(shape), tuple(init_std.shape))
            self._std[:] = init_std
        
        self._new_count = 0
        self._new_mean = torch.zeros_like(self._mean)
        self._new_var = torch.zeros_like(self._mean)
        return

    def _merge_stats(self, old_count, old_mean, old_var, new_count, new_mean, new_var):
        merge_count = old_count + new_count
        w = new_count / merge_count
        delta = new_mean - old_mean

        merge_mean = old_mean + w * delta
        merge_var = (1.0 - w) * old_var + w * new_var + w * (1.0 - w) * torch.square(delta)
        return merge_count, merge_mean, merge_var