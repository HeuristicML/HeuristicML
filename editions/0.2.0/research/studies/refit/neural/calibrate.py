"""Independent event cutoffs for the seven-output radar control, fit on dev only."""
import numpy as np
import torch


def best_ratio(hist):
    """Maximize pooled CSI for one event using one cutoff per lead.

    hist[lead, actual_positive, bin] counts all pixels. An event is forecast
    if bin > cutoff index. The last bin is forced by a higher-level decision.
    At ratio r, maximizing hits - r * union separates by lead (Dinkelbach).
    Use CSI's 1e-4 denominator offset exactly. Tie-break toward larger cutoffs.
    """
    hist = np.asarray(hist, dtype=np.int64)
    if hist.ndim != 3 or hist.shape[1] != 2 or hist.shape[2] < 3 or (hist < 0).any():
        raise ValueError("Invalid event histogram")
    sizes = hist.sum(axis=(1, 2))
    # Each lead has at most 32*384**2 pixels. Bound both integer products.
    if int(sizes.max()) * (10000 * int(sizes.sum()) + 1) > np.iinfo(np.int64).max:
        raise ValueError("Development set exceeds the exact integer range")
    # Count from the highest possible cut. The last bin always fires.
    suffix = np.cumsum(hist[:, :, :0:-1], axis=2)
    hits = suffix[:, 1]
    union = suffix[:, 0] + hist[:, 1].sum(1, keepdims=True)
    rows = np.arange(len(hist))
    num, den = 0, 1
    while True:
        choice = (hits * den - union * num).argmax(axis=1)
        new_num = 10000 * int(hits[rows, choice].sum())
        new_den = 10000 * int(union[rows, choice].sum()) + 1
        if new_num * den == num * new_den:
            return hits.shape[1] - 1 - choice
        if new_num * den < num * new_den:
            raise ArithmeticError("Non-monotone ratio search")
        num, den = new_num, new_den


@torch.inference_mode()
def calibrate(scores, truth, thresholds, steps=1000):
    """Greedy by event from high to low, exact across leads within each event."""
    if (scores.shape[:-1] != truth.shape or scores.shape[-1] != len(thresholds)
            or truth.ndim != 4 or scores.dtype != torch.float32 or steps < 1):
        raise ValueError("Expected float32 [batch, lead, row, column, event] scores")
    n_leads = truth.shape[1]
    grid = torch.as_tensor(np.arange(steps + 1) / steps, device=scores.device, dtype=scores.dtype)
    forced = torch.zeros_like(truth, dtype=torch.bool)
    cuts = np.empty((n_leads, len(thresholds)), dtype=np.int64)
    for i in reversed(range(len(thresholds))):
        values = scores[..., i].clamp(0, 1)
        bins = torch.bucketize(values.contiguous(), grid, right=False)
        bins.masked_fill_(forced, steps + 1)
        bins += (truth >= thresholds[i]).long() * (steps + 2)
        ids = bins.transpose(0, 1).reshape(n_leads, -1)
        hist = torch.zeros((n_leads, 2 * (steps + 2)), dtype=torch.int32, device=scores.device)
        hist.scatter_add_(1, ids, torch.ones_like(ids, dtype=hist.dtype))
        cuts[:, i] = best_ratio(hist.cpu().numpy().reshape(n_leads, 2, steps + 2))
        chosen = grid[torch.as_tensor(cuts[:, i], device=scores.device)]
        forced |= values > chosen[None, :, None, None]
    return (cuts / steps).tolist()


def forecast(output, thresholds, cuts):
    """Move the rounded mean the shortest distance into the highest selected band."""
    limits = torch.tensor([0, *thresholds, 256], device=output.device)
    cut = output.new_tensor(cuts)[None, :, None, None, :]
    idx = torch.arange(1, len(thresholds) + 1, dtype=torch.int32, device=output.device)
    band = ((output[..., :-1].clamp(0, 1) > cut) * idx).amax(-1)
    mean = (255 * output[..., -1]).clamp(0, 255).round()
    return mean.clamp(limits[band], limits[band + 1] - 1)
