"""Compare CUDA EWMA implementations on synthetic inputs, excluding transfers."""

import json
import statistics
import time


import torch

from mlquant.data.synthetic import SyntheticConfig, make_synthetic_panel
from mlquant.features import ewma


def bench(x, m, *, scan):
    for _ in range(3):
        ewma(x, m, 0.05, scan=scan)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(10):
        t = time.perf_counter()
        ewma(x, m, 0.05, scan=scan)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t) * 1000)
    return [
        round(statistics.mean(samples), 4),
        round(statistics.stdev(samples), 4),
        round((torch.cuda.max_memory_allocated() - base) / 1048576, 2),
        samples,
    ]


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sizes = [(8, 1000), (750, 1000), (1500, 3000), (3000, 5000), (5000, 10000)]
    for i, (n, w) in enumerate(sizes + [sizes[1]]):
        if n == 750:
            panel = make_synthetic_panel(
                SyntheticConfig(n_dates=n, n_stocks=w, device="cuda", seed=42)
            )
            x, m = panel.close, panel.mask
        else:
            torch.manual_seed(42)
            x = torch.randn(n, w, device="cuda")
            m = torch.rand_like(x) > 0.15
        a, b = ewma(x, m, 0.05)[0], ewma(x, m, 0.05, scan=True)[0]
        torch.testing.assert_close(a, b)
        err = (a - b).abs().max().item()
        del a, b
        order = (True, False) if i == len(sizes) else (False, True)
        times = {flag: bench(x, m, scan=flag) for flag in order}
        print(
            json.dumps(
                dict(dates=n, stocks=w, max_abs=err, sequential=times[False], scan=times[True])
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
