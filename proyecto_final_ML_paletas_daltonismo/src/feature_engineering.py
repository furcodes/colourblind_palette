"""
Feature engineering for 4-colour palettes.

Everything here is computed from the palette as seen with NORMAL vision.
No colour-vision-deficiency (CVD) simulation is used, because the labels were
produced by simulating CVD: using it as a feature would hand the model the answer.

Three feature sets (chosen with GridSearchCV, see training.py):
    "lab"        - 12 CIELAB values, colours sorted darkest -> lightest (same as src/features.py)
    "engineered" - RGB / HSV / luminance / opponent axes per colour, all 6 colour pairs
                   (each pair metric kept for every pair, sorted) and palette-level spread
    "all"        - engineered + lab + normal-vision CIEDE2000 / a* / b* gaps for all 6 pairs

The palette is judged as a whole: a palette fails as soon as ANY of its 6 pairs becomes
confusable, so every pair is kept (sorted smallest -> largest gap) instead of only a summary.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.base import BaseEstimator, TransformerMixin

N_COLOURS = 4
COLOUR_COLS = [f"c{i}" for i in range(1, N_COLOURS + 1)]
RGB_COLS = [f"c{i}_{ch}" for i in range(1, N_COLOURS + 1) for ch in "RGB"]
PAIRS = list(combinations(range(N_COLOURS), 2))


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_colour(value):
    """(r, g, b) tuple/list/array, '#rrggbb' or '(r, g, b)' string -> tuple of 3 ints."""
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("(") or "," in s:
            parts = [int(float(p)) for p in s.strip("()[] ").split(",")]
        else:
            h = s.lstrip("#")
            parts = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        parts = [int(round(v * 255)) if isinstance(v, float) and v <= 1.0 else int(v) for v in value]
    return tuple(int(np.clip(p, 0, 255)) for p in parts)


def to_hex(rgb):
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def palettes_to_array(X):
    """DataFrame with c1..c4 (colours) or c1_R..c4_B (ints), or an array -> (n, 4, 3) float."""
    if isinstance(X, pd.DataFrame):
        if all(c in X.columns for c in RGB_COLS):
            return X[RGB_COLS].to_numpy(float).reshape(-1, N_COLOURS, 3)
        if all(c in X.columns for c in COLOUR_COLS):
            return np.array([[parse_colour(v) for v in row]
                             for row in X[COLOUR_COLS].itertuples(index=False)], float)
        raise ValueError(f"Expected columns {COLOUR_COLS} or {RGB_COLS}")
    arr = np.asarray(X, float)
    return arr.reshape(-1, N_COLOURS, 3)


# --------------------------------------------------------------------------- #
# Colour maths
# --------------------------------------------------------------------------- #
def relative_luminance(rgb):
    c = rgb / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722])


def rgb_to_hsv(rgb):
    c = rgb / 255.0
    mx, mn = c.max(-1), c.min(-1)
    d = mx - mn
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.select([d == 0, mx == r, mx == g],
                      [0.0, ((g - b) / d) % 6, (b - r) / d + 2], (r - g) / d + 4) * 60.0
        s = np.where(mx == 0, 0.0, d / mx)
    return np.nan_to_num(h), s, mx


def to_lab(rgb):
    """(n, 4, 3) RGB 0-255 -> (n, 4, 3) CIELAB (D65)."""
    return rgb2lab(rgb / 255.0)


def sort_dark_to_light(rgb, lab):
    """Order colours by L* so that palette order does not change the features."""
    order = np.argsort(lab[:, :, 0], axis=1, kind="stable")
    idx = order[:, :, None].repeat(3, axis=2)
    return np.take_along_axis(rgb, idx, 1), np.take_along_axis(lab, idx, 1)


# --------------------------------------------------------------------------- #
# Feature builders
# --------------------------------------------------------------------------- #
def lab_features(lab):
    cols = {}
    for i in range(N_COLOURS):
        for j, ch in enumerate(["L", "a", "b"]):
            cols[f"c{i + 1}_{ch}*"] = lab[:, i, j]
    return cols


def engineered_features(rgb):
    cols = {}
    lum = relative_luminance(rgb)
    h, s, v = rgb_to_hsv(rgb)
    rg = (rgb[..., 0] - rgb[..., 1]) / 255                       # red-green opponent axis
    by = (rgb[..., 2] - (rgb[..., 0] + rgb[..., 1]) / 2) / 255   # blue-yellow opponent axis

    for i in range(N_COLOURS):
        k = f"c{i + 1}"
        for j, ch in enumerate("RGB"):
            cols[f"{k}_{ch}_norm"] = rgb[:, i, j] / 255
        cols[f"{k}_hue_sin"] = np.sin(np.radians(h[:, i]))
        cols[f"{k}_hue_cos"] = np.cos(np.radians(h[:, i]))
        cols[f"{k}_sat"] = s[:, i]
        cols[f"{k}_val"] = v[:, i]
        cols[f"{k}_lum"] = lum[:, i]
        cols[f"{k}_rg"] = rg[:, i]
        cols[f"{k}_by"] = by[:, i]

    pair = {k: [] for k in ("d_rgb", "contrast", "d_rg", "d_by", "d_hue", "d_lum")}
    for a, b in PAIRS:
        pair["d_rgb"].append(np.linalg.norm(rgb[:, a] - rgb[:, b], axis=1) / 441.673)
        hi, lo = np.maximum(lum[:, a], lum[:, b]), np.minimum(lum[:, a], lum[:, b])
        pair["contrast"].append((hi + 0.05) / (lo + 0.05))
        pair["d_rg"].append(np.abs(rg[:, a] - rg[:, b]))
        pair["d_by"].append(np.abs(by[:, a] - by[:, b]))
        dh = np.abs(h[:, a] - h[:, b]) % 360
        pair["d_hue"].append(np.minimum(dh, 360 - dh) / 180)
        pair["d_lum"].append(np.abs(lum[:, a] - lum[:, b]))
    for k, vals in pair.items():
        cols.update(whole_palette_pairs(k, np.stack(vals, axis=1)))

    # palette-level spread (all 4 colours at once)
    cols["lum_range"] = lum.max(1) - lum.min(1)
    cols["lum_std"] = lum.std(1)
    cols["rg_range"] = rg.max(1) - rg.min(1)
    cols["by_range"] = by.max(1) - by.min(1)
    ang = np.radians(h)
    cols["hue_circ_variance"] = 1 - np.hypot(np.cos(ang).mean(1), np.sin(ang).mean(1))
    cols["sat_mean"] = s.mean(1)
    return cols


def whole_palette_pairs(name, m):
    """m: (n, 6) values for the 6 colour pairs. Keep ALL six, sorted smallest -> largest
    (so palette order doesn't matter), plus mean and std of the six."""
    m_sorted = np.sort(m, axis=1)
    out = {f"{name}_pair{r + 1}": m_sorted[:, r] for r in range(m.shape[1])}
    out[f"{name}_mean"] = m.mean(1)
    out[f"{name}_std"] = m.std(1)
    return out


def normal_gap_features(lab):
    """CIEDE2000 and a*/b* gaps for all 6 pairs + palette-level Lab spread, normal vision only."""
    gaps = np.stack([deltaE_ciede2000(lab[:, a], lab[:, b]) for a, b in PAIRS], axis=1)
    da = np.stack([np.abs(lab[:, a, 1] - lab[:, b, 1]) for a, b in PAIRS], axis=1)
    db = np.stack([np.abs(lab[:, a, 2] - lab[:, b, 2]) for a, b in PAIRS], axis=1)
    cols = {**whole_palette_pairs("de2000", gaps), **whole_palette_pairs("d_a*", da),
            **whole_palette_pairs("d_b*", db)}
    cols["n_pairs_de2000_below_20"] = (gaps < 20).sum(1)
    centroid = lab.mean(1, keepdims=True)
    cols["lab_spread"] = np.linalg.norm(lab - centroid, axis=2).mean(1)
    cols["a*_range"] = np.ptp(lab[:, :, 1], axis=1)
    cols["b*_range"] = np.ptp(lab[:, :, 2], axis=1)
    return cols


def build_features(X, feature_set="engineered"):
    rgb = palettes_to_array(X)
    lab = to_lab(rgb)
    rgb, lab = sort_dark_to_light(rgb, lab)
    if feature_set == "lab":
        cols = lab_features(lab)
    elif feature_set == "engineered":
        cols = engineered_features(rgb)
    elif feature_set == "all":
        cols = {**engineered_features(rgb), **lab_features(lab), **normal_gap_features(lab)}
    else:
        raise ValueError(f"Unknown feature_set {feature_set!r}")
    return pd.DataFrame(cols)


class PaletteFeaturizer(BaseEstimator, TransformerMixin):
    """sklearn transformer: raw palettes -> feature matrix. First step of every pipeline."""

    def __init__(self, feature_set="engineered"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        self.feature_names_out_ = build_features(palettes_to_array(X)[:1],
                                                 self.feature_set).columns.to_numpy()
        return self

    def transform(self, X):
        return build_features(X, self.feature_set).to_numpy()

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_
