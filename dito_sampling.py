"""Shared velocity sampler for the study's latent DiT and matched DiTo evaluation."""
import torch


def integrate(net_v, z, labels, classes, steps, cfg, interval, method='heun'):
    grid = torch.linspace(0., 1., steps+1).tolist()
    low, high = interval

    def velocity(x, t):
        time = torch.full((len(x),), t, device=x.device)
        if cfg == 1 or not (t < high and (low == 0 or t > low)):
            return net_v(x, time, labels).float()
        both = torch.cat((labels, torch.full_like(labels, classes)))
        cond, null = net_v(torch.cat((x,x)), torch.cat((time,time)), both).float().chunk(2)
        return null + cfg*(cond-null)

    for i, (t, end) in enumerate(zip(grid, grid[1:])):
        v = velocity(z, t)
        if method == 'heun' and i < steps-1:
            v = .5*(v + velocity(z + (end-t)*v, end))
        z = z + (end-t)*v
    return z


class PairedBatches:
    """One prefetch worker. Its place in the queue never determines the flip draw."""
    def __init__(self, data, seed, batch, rows):
        import numpy as np
        self.data, self.seed, self.batch = data, seed, batch
        self.rows = np.arange(len(data)) if rows is None else rows
        self.per = len(self.rows)//batch
        self.epoch = -1

    def __call__(self, step):
        import numpy as np
        epoch, i = divmod(step, self.per)
        if epoch != self.epoch:
            self.order = np.random.default_rng([self.seed, epoch, 1]).permutation(self.rows)
            self.epoch = epoch
        idx = self.order[i*self.batch:(i+1)*self.batch]
        return self.data.get(idx, flip=True, rng=np.random.default_rng([self.seed, step, 2]))
