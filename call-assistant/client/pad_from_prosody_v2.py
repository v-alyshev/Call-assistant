"""Stage 1: robust baseline. Acoustic extraction is not changed yet."""
import numpy as np


def robust_stats(values, min_scale):
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError('Expected nonempty finite values')
    if not np.isfinite(min_scale) or min_scale <= 0:
        raise ValueError('min_scale must be positive and finite')
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    return center, max(1.4826 * mad, min_scale)


def valid_value(value):
    return value is not None and np.isfinite(value) and value > 0


class ProsodyBaseline:
    def __init__(self, min_scales=(5.0, 0.5, 0.005)):
        self.min_scales = dict(zip(('f0', 'tempo', 'energy'), min_scales))
        if len(min_scales) != 3 or not all(valid_value(v) for v in min_scales):
            raise ValueError('Expected three positive scale floors')
        self.values = {key: [] for key in self.min_scales}
        self.stats = {}
        self.calibrated = False

    def add_chunk(self, f0, tempo, energy):
        # Stage 1: only complete, positive feature triples are accepted.
        if self.calibrated:
            return False
        features = dict(f0=f0, tempo=tempo, energy=energy)
        if not all(valid_value(v) for v in features.values()):
            return False
        for key, value in features.items():
            self.values[key].append(float(value))
        return True

    def calibrate(self, min_chunks=3):
        if min_chunks < 3:
            raise ValueError('At least three valid chunks required')
        if self.calibrated:
            return True
        if len(self.values['f0']) < min_chunks:
            return False
        self.stats = {key: robust_stats(values, self.min_scales[key])
                      for key, values in self.values.items()}
        self.calibrated = True
        return True


def compute_arousal(features, baseline, weights=(0.4, 0.35, 0.25)):
    if not baseline.calibrated:
        raise ValueError('Baseline is not calibrated')
    keys = ('f0', 'tempo', 'energy')
    if not all(valid_value(features.get(k)) for k in keys):
        return None, {}  # unavailable, not neutral
    z = {}
    for key in keys:
        center, scale = baseline.stats[key]
        z['z_' + key] = float(np.clip((features[key] - center) / scale, -4, 4))
    raw = sum(w * z['z_' + k] for w, k in zip(weights, keys))
    return float(np.tanh(raw / 2)), z
