import numpy as np
import torch

import util.mp_util as mp_util
from util.logger import Logger

class Normalizer(torch.nn.Module):
    def __init__(self, shape, device, init_mean=None, init_std=None, min_std=1e-4, clip=np.inf, dtype=torch.float, std_clip=None):
        super().__init__()
        
        self._min_var = min_std * min_std
        self._clip = clip
        self.dtype = dtype
        self.std_clip = std_clip
        self._build_params(shape, device, init_mean, init_std)
        return

    def record(self, x):
        shape = self.get_shape()
        assert len(x.shape) > len(shape)

        x = x.flatten(start_dim=0, end_dim=len(x.shape) - len(shape) - 1)

        batch_count = x.shape[0]
        if (batch_count == 0):
            return

        # reduce in the input's precision, then promote only the reduced statistics
        batch_var, batch_mean = torch.var_mean(x, dim=0, correction=0)
        batch_mean = batch_mean.type(torch.float64)
        batch_var = batch_var.type(torch.float64)

        self._new_count, self._new_mean, self._new_var = self._merge_stats(
            self._new_count, self._new_mean, self._new_var,
            batch_count, batch_mean, batch_var)
        return

    def update(self):
        # workers without local samples must still participate in every reduction
        new_count = mp_util.reduce_sum(self._new_count)
        if (new_count == 0):
            return

        if (self._running_mean is None):
            self._sync_running_stats()

        w_local = self._new_count / new_count
        new_mean = mp_util.reduce_sum(w_local * self._new_mean)
        new_var = mp_util.reduce_sum(w_local * (self._new_var + torch.square(self._new_mean - new_mean)))

        new_total, self._running_mean, self._running_var = self._merge_stats(
            self._count.item(), self._running_mean, self._running_var,
            new_count, new_mean, new_var)

        self._count[:] = new_total
        self._mean[:] = self._running_mean
        self._std[:] = self._calc_std(self._running_var)
        if self.std_clip is not None:
            self._std.data.clamp_(min=self.std_clip)

        self._clear_new_stats()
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
            Logger.print("Normalizer shape mismatch, expecting size {:d}, but got {:d} and {:d}".format(shape, mean.shape, std.shape))
        
        self._mean[:] = mean
        self._std[:] = std
        self._sync_running_stats()
        return

    def normalize(self, x):
        norm_x = (x - self._mean) / self._std
        norm_x = torch.clamp(norm_x, -self._clip, self._clip)
        return norm_x.type(self.dtype)

    def unnormalize(self, norm_x):
        x = norm_x * self._std + self._mean
        return x.type(self.dtype)
    
    def _calc_std(self, var):
        var = torch.clamp_min(var, self._min_var)
        std = torch.sqrt(var)
        std = std.type(self.dtype)
        return std

    def _merge_stats(self, count, mean, var, batch_count, batch_mean, batch_var):
        # Chan's centered merge of two groups, avoids the cancellation in E[x^2] - E[x]^2
        new_count = count + batch_count
        w = batch_count / new_count
        delta = batch_mean - mean

        new_mean = mean + w * delta
        new_var = (1.0 - w) * var + w * batch_var + w * (1.0 - w) * torch.square(delta)
        return new_count, new_mean, new_var

    def _sync_running_stats(self):
        self._running_mean = self._mean.detach().clone().type(torch.float64)
        self._running_var = torch.square(self._std.detach().type(torch.float64))
        return

    def _clear_new_stats(self):
        self._new_count = 0
        self._new_mean = torch.zeros_like(self._mean, dtype=torch.float64)
        self._new_var = torch.zeros_like(self._mean, dtype=torch.float64)
        return

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)

        # rebuild the running statistics from the loaded parameters on the next update
        self._running_mean = None
        self._running_var = None
        self._clear_new_stats()
        return

    def _build_params(self, shape, device, init_mean, init_std):
        self._count = torch.nn.Parameter(torch.zeros([1], device=device, requires_grad=False, dtype=torch.long), requires_grad=False)
        self._mean = torch.nn.Parameter(torch.zeros(shape, device=device, requires_grad=False, dtype=self.dtype), requires_grad=False)
        self._std = torch.nn.Parameter(torch.ones(shape, device=device, requires_grad=False, dtype=self.dtype), requires_grad=False)

        # FP64 statistics are kept as plain tensors so that they are not added to the state_dict
        self._running_mean = None
        self._running_var = None
        
        if init_mean is not None:
            assert init_mean.shape == shape, \
            Logger.print('Normalizer init mean shape mismatch, expecting {:d}, but got {:d}'.shape(shape, init_mean.shape))
            self._mean[:] = init_mean

        if init_std is not None:
            assert init_std.shape == shape, \
            Logger.print('Normalizer init std shape mismatch, expecting {:d}, but got {:d}'.format(shape, init_std.shape))
            self._std[:] = init_std
        
        self._clear_new_stats()
        return