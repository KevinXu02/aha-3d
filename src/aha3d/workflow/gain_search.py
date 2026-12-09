"""Brightness-gain search of appearance_fit.albedo_gains on a GPU, for all targets at once.

The same algorithm and cost as the CPU search (appearance_fit.gain_search_cpu): robust display-space error of
other + g * diffuse in float64; the wide grid decides reliability, the bounded grid the starting bracket, and a
bracketed minimization (golden section here, Brent's method there, same tolerance) the gain inside it. Sums run
in another order than numpy's and the minimizer differs, so costs and gains can differ from the CPU search in the
last digits; for a fixed input the result is reproducible.

GpuSearch starts the child process early (``--serve``), so that it imports torch while the caller still renders
its passes; the child takes the GPU lock only while it computes.

    python -m aha3d.workflow.gain_search --serve      (reads one JSON job line on stdin)
    python -m aha3d.workflow.gain_search --input ITEMS.npz --out FIELDS.json --bounds LO HI   (one visible GPU)
ITEMS.npz: d, o, s (the pixels of all targets, stacked), offsets (target i is rows offsets[i]:offsets[i+1]),
wide, narrow.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HUBER = .05  # appearance_fit._huber scale
SRGB_KNEE = .0031308
XATOL = 1e-7  # as the CPU search's minimize_scalar(..., options=dict(xatol=1e-7))


def _huber_srgb(torch, x, S):
    x = x.clamp_(0, 1)
    x = torch.where(x <= SRGB_KNEE, 12.92 * x, 1.055 * x.pow(1 / 2.4) - .055)
    a = (x - S).abs_()
    return torch.where(a <= HUBER, .5 * a * a, HUBER * (a - .5 * HUBER))


def _grid(torch, D, O, S, gains, budget):
    """Mean cost of one target's pixels at every gain of GAINS."""
    count, n = len(gains), D.shape[0]
    total = torch.zeros(count, dtype=torch.float64, device=D.device)
    step = max(1, int(budget // (count * 3)))
    for i in range(0, n, step):
        x = torch.addcmul(O[None, i:i + step], gains.view(count, 1, 1), D[None, i:i + step])
        total += _huber_srgb(torch, x, S[None, i:i + step]).sum(dim=(1, 2))
    return total / (n * 3)


def search_torch(d, o, s, offsets, wide, narrow, bounds, device='cuda', budget=1e8, xatol=XATOL):
    """albedo_gains fields (status, raw_gain, gain, clamped, cost_at_1, cost_at_gain) of every target."""
    import torch
    from aha3d.workflow.appearance_fit import GAIN_SEARCH
    as64 = lambda a: torch.as_tensor(np.asarray(a), device=device).to(torch.float64)
    D, O, S = as64(d), as64(o), as64(s)
    offsets = [int(x) for x in offsets]
    count = len(offsets) - 1
    if not count:
        return []
    lengths = torch.as_tensor(np.diff(offsets), device=device)
    segment = torch.repeat_interleave(torch.arange(count, device=device), lengths)

    def cost(gains):  # mean cost of every target at its own gain
        x = torch.addcmul(O, gains[segment].unsqueeze(1), D)
        per_pixel = _huber_srgb(torch, x, S).sum(dim=1)
        return torch.segment_reduce(per_pixel, 'sum', lengths=lengths) / (lengths * 3)

    grids = [as64(g) for g in (wide, narrow)]
    wide_costs, narrow_costs = (torch.stack([_grid(torch, D[a:b], O[a:b], S[a:b], g, budget)
                                             for a, b in zip(offsets, offsets[1:])]).cpu().numpy() for g in grids)
    best = np.argmin(wide_costs, axis=1)
    k = np.argmin(narrow_costs, axis=1)
    at_grid = narrow_costs[np.arange(count), k]
    # Golden-section search between the grid neighbours of each bounded optimum, all targets together.
    a = as64(np.asarray(narrow)[np.maximum(k - 1, 0)]); b = as64(np.asarray(narrow)[np.minimum(k + 1, len(narrow) - 1)])
    ratio = (math.sqrt(5) - 1) / 2
    c, e = b - ratio * (b - a), a + ratio * (b - a)
    fc, fe = cost(c), cost(e)
    sqrt_eps = math.sqrt(2.2e-16)
    for _ in range(200):
        active = (b - a) > 2 * (sqrt_eps * (.5 * (a + b)).abs() + xatol / 3)
        if not bool(active.any()):
            break
        left = (fc < fe) & active
        right = ~(fc < fe) & active
        b = torch.where(left, e, b); a = torch.where(right, c, a)
        e_new, c_new = torch.where(left, c, e), torch.where(right, e, c)
        fe_new, fc_new = torch.where(left, fc, fe), torch.where(right, fe, fc)
        probe = torch.where(left, b - ratio * (b - a), a + ratio * (b - a))
        fp = cost(probe)
        c = torch.where(left, probe, c_new); fc = torch.where(left, fp, fc_new)
        e = torch.where(right, probe, e_new); fe = torch.where(right, fp, fe_new)
    x = torch.where(fc < fe, c, e)
    fx = torch.minimum(fc, fe)
    x, fx = x.cpu().numpy(), fx.cpu().numpy()
    gain = np.where(fx <= at_grid, x, np.asarray(narrow)[k])
    at_one = cost(torch.ones(count, dtype=torch.float64, device=device)).cpu().numpy()
    at_gain = cost(as64(gain)).cpu().numpy()
    fields = []
    for t in range(count):
        raw = float(wide[best[t]])
        if best[t] in (0, len(wide) - 1):
            fields.append(dict(status='unreliable: optimum outside %g..%g' % GAIN_SEARCH, raw_gain=raw))
        else:
            fields.append(dict(status='fitted', raw_gain=raw, gain=float(gain[t]), clamped=not bounds[0] <= raw <= bounds[1],
                               cost_at_1=float(at_one[t]), cost_at_gain=float(min(at_gain[t], at_grid[t]))))
    return fields


def write_items(path, items, wide, narrow):
    offsets = np.cumsum([0] + [len(d) for d, _, _ in items])
    stack = lambda k: np.concatenate([item[k] for item in items])
    np.savez(path, d=stack(0), o=stack(1), s=stack(2), offsets=offsets, wide=wide, narrow=narrow)


def _solve(source, out, bounds, device='cuda'):
    with np.load(source) as data:
        fields = search_torch(data['d'], data['o'], data['s'], data['offsets'], data['wide'], data['narrow'], bounds, device)
    with open(out, 'w') as stream:
        json.dump(fields, stream)


class GpuSearch:
    """A `search` for appearance_fit.albedo_gains that runs search_torch in a child process on one free GPU of
    GPUS (holding its LOCK like a render), falling back to the CPU search if that fails. Create it before the
    inputs are ready: the child imports torch meanwhile. `used` records what ran; close() ends the child."""

    def __init__(self, lock, gpus, code_root, python=None, timeout=1800):
        self.lock, self.gpus, self.timeout, self.used = lock, [int(g) for g in gpus], timeout, None
        self.folder = tempfile.TemporaryDirectory(prefix='aha3d_gain_search_')
        self.log = Path(self.folder.name) / 'child.log'
        env = dict(os.environ, PYTHONPATH=str(Path(code_root) / 'src'), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   CUDA_VISIBLE_DEVICES=','.join(map(str, self.gpus)))
        try:
            with open(self.log, 'w') as log:
                self.child = subprocess.Popen([python or sys.executable, '-m', 'aha3d.workflow.gain_search', '--serve'],
                                              stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True, env=env)
        except OSError as exc:
            self.child, self.start_error = None, str(exc)

    def __call__(self, items, wide, narrow, bounds):
        from aha3d.workflow import appearance_fit as fit
        start = time.time()
        try:
            if self.child is None:
                raise RuntimeError('child not started: ' + self.start_error)
            source, out = Path(self.folder.name) / 'items.npz', Path(self.folder.name) / 'fields.json'
            write_items(source, items, wide, narrow)
            self.child.stdin.write(json.dumps(dict(input=str(source), out=str(out), lock=self.lock, gpus=self.gpus,
                                                   bounds=list(bounds))) + '\n')
            self.child.stdin.close()
            code = self.child.wait(timeout=self.timeout)
            if code:
                raise RuntimeError('exit %d: %s' % (code, self.log.read_text(errors='replace')[-800:]))
            result = json.loads(out.read_text())
            if len(result['fields']) != len(items):
                raise RuntimeError('%d results for %d targets' % (len(result['fields']), len(items)))
            self.used = dict(device='gpu %d' % result['gpu'], waited_seconds=result['waited_seconds'],
                             gpu_seconds=result['seconds'], seconds=round(time.time() - start, 1))
            return result['fields']
        except Exception as exc:  # the CPU search gives the same fit, only slower
            self.close()
            self.used = dict(device='cpu', gpu_failure=str(exc)[-800:])
            return fit.gain_search_cpu(items, wide, narrow, bounds)

    def close(self):
        if self.child is not None and self.child.poll() is None:
            self.child.kill(); self.child.wait()
        self.folder.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def serve():
    import torch  # noqa: F401  (imported before the job arrives)
    line = sys.stdin.readline()
    if not line:
        return
    job = json.loads(line)
    from aha3d.runtime import gpu_slot
    asked = time.time()
    with gpu_slot(job['lock'], job['gpus']) as gpu:
        got = time.time()
        _solve(job['input'], job['out'] + '.fields', tuple(job['bounds']), 'cuda:%d' % job['gpus'].index(gpu))
    fields = json.loads(Path(job['out'] + '.fields').read_text())
    Path(job['out']).write_text(json.dumps(dict(fields=fields, gpu=gpu, waited_seconds=round(got - asked, 1),
                                                seconds=round(time.time() - got, 1))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--serve', action='store_true')
    p.add_argument('--input'); p.add_argument('--out'); p.add_argument('--bounds', nargs=2, type=float)
    a = p.parse_args(argv)
    if a.serve:
        serve()
    else:
        _solve(a.input, a.out, tuple(a.bounds))


if __name__ == '__main__':
    main()
