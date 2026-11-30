"""Run the paired inference graphs and score the note removed at each step."""

import numpy as np
import onnxruntime as ort

from .encoding import DURATION, NPITCH, PITCH, TIME, TPQ, Limits
from .model_files import read_manifest
from .sampling import uniform_draws


def reconstruction_inputs(rows, order, times, target_quarters):
    pending = [sorted(order[step + 1 :]) for step in times]
    width = 1 + max(map(len, pending))
    context = np.zeros((len(times), width, rows.shape[-1]), dtype=np.int64)
    visible = np.zeros((len(times), width), dtype=bool)
    target = np.empty((len(times), 4), dtype=np.int64)
    for i, (step, keep) in enumerate(zip(times, pending, strict=True)):
        remaining = rows[keep]
        anchor = remaining[0].copy()
        anchor[PITCH], anchor[DURATION] = NPITCH, 0
        context[i, 0] = anchor
        context[i, 1 : len(keep) + 1] = remaining
        visible[i, : len(keep) + 1] = True
        removed = rows[order[step]]
        coarse, fine = divmod(int(removed[TIME] - anchor[TIME]), TPQ)
        target[i] = (coarse + target_quarters, fine, removed[PITCH], removed[DURATION] - 1)
    return context, visible, target


class Inference:
    def __init__(self, directory):
        self.directory, self.manifest = read_manifest(directory)
        self.limits = Limits(**self.manifest["limits"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.actor = ort.InferenceSession(str(self.directory / "actor.onnx"), options, providers=providers)
        self.reconstruction = ort.InferenceSession(
            str(self.directory / "reconstruction.onnx"), options, providers=providers,
        )

    def trajectory(self, rows, state):
        rows = np.asarray(rows, dtype=np.int64)
        count = len(rows)
        valid = np.ones((1, count), dtype=bool)
        retained = valid.copy()
        draws = uniform_draws(state)
        order = []
        for _ in range(count - 1):
            probabilities, = self.actor.run(None, {"rows": rows[None], "valid": valid, "retained": retained})
            candidates = np.flatnonzero(retained[0])
            cumulative = np.cumsum(probabilities[0, candidates], dtype=np.float64)
            if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
                raise ValueError("The deletion model produced invalid action probabilities.")
            chosen = int(candidates[cumulative.searchsorted(next(draws) * cumulative[-1], side="right")])
            order.append(chosen)
            retained[0, chosen] = False
        order.append(int(np.flatnonzero(retained[0])[0]))
        return order, self.score(rows, order)

    def score(self, rows, order):
        losses = []
        step = 0
        while step < len(order) - 1:
            remaining = len(order) - step
            # Keep the usual batch for typical windows and shrink it for dense ones.
            batch_size = max(1, min(8, 8 * self.limits.notes**2 // remaining**2))
            stop = min(step + batch_size, len(order) - 1)
            times = range(step, stop)
            context, valid, target = reconstruction_inputs(rows, order, times, self.limits.target_quarters)
            ce, = self.reconstruction.run(None, {"rows": context, "valid": valid, "target": target})
            if not np.all(np.isfinite(ce) & (ce >= 0)):
                raise ValueError("The reconstruction model returned invalid cross-entropies.")
            losses.extend(float(value) for value in ce)
            step = stop
        return [*losses, None]
