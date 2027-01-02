import torch

class StatsTracker():
    def __init__(self, n, device):
        self._count = torch.zeros([1], device=device, dtype=torch.long)

        self._mean = torch.zeros([n], device=device, dtype=torch.float32)
        self._std = torch.zeros([n], device=device, dtype=torch.float32)
        return

    def get_mean(self):
        return self._mean

    def get_std(self):
        return self._std

    def get_count(self):
        return self._count.item()

    def reset(self):
        self._count.zero_()
        self._mean.zero_()
        self._std.zero_()
        return

    @torch.no_grad()
    def update(self, xs):
        assert(xs.shape[1] == self._mean.shape[0])

        batch_count = xs.shape[0]
        if (batch_count > 0):
            batch_var, batch_mean = torch.var_mean(xs, dim=0, correction=0)

            merge_count, merge_mean, merge_var = self._merge_stats(self._count[0].double(), self._mean, torch.square(self._std),
                                                             batch_count, batch_mean, batch_var)
            merge_std = torch.sqrt(merge_var)

            self._count[:] = merge_count
            self._mean[:] = merge_mean
            self._std[:] = merge_std
        return

    def _merge_stats(self, old_count, old_mean, old_var, new_count, new_mean, new_var):
        merge_count = old_count + new_count
        w = new_count / merge_count
        delta = new_mean - old_mean

        merge_mean = old_mean + w * delta
        merge_var = (1.0 - w) * old_var + w * new_var + w * (1.0 - w) * torch.square(delta)
        return merge_count, merge_mean, merge_var
