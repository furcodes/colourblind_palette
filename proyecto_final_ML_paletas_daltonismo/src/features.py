#features
from daltonlens import simulate
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

SIMULATOR = simulate.Simulator_Brettel1997()


def get_feature_names():
  """Returns 12 clean feature names: 4 colors x 3 CIELAB channels (L*, a*, b*)."""
  names = []
  for color_num in range(1,5):
    for channel in ["L*", "a*", "b*"]:
      names.append(f"C{color_num}_{channel}")
  return names


def parse_colors(color_list):
  """Takes 4 colors (RGB lists/tuples or HEX strings) and returns a (4, 3) uint8 array."""
  clean_rgb = []
  for color in color_list:
    if isinstance(color, (list, tuple, np.ndarray)):
      rgb = [
          int(round(v * 255)) if isinstance(v, float) and v <= 1.0 else int(v)
          for v in color
      ]
      clean_rgb.append(rgb)
    elif isinstance(color, str):
      hex_str = color.strip().lstrip("#")
      r = int(hex_str[0:2], 16)
      g = int(hex_str[2:4], 16)
      b = int(hex_str[4:6], 16)
      clean_rgb.append([r, g, b])

  return np.clip(np.array(clean_rgb, dtype=np.uint8), 0, 255)


def get_smallest_color_gap(lab_colors):
  """Finds the smallest visual gap (Delta E) among all 6 pairs of the 4 colors."""
  smallest_gap = 999.0
  for i in range(4):
    for j in range(i + 1, 4):
      gap = float(deltaE_ciede2000(lab_colors[i], lab_colors[j]))
      if gap < smallest_gap:
        smallest_gap = gap
  return smallest_gap


def extract_features(rgb_colors):
  """Returns:

  - features_12: 12 Normal-vision CIELAB numbers (sorted darkest to lightest)
  - extra_info: Ground-truth CVD scores and simulated images for labeling & UI
  """
  image_3d = rgb_colors[np.newaxis, :, :]  # (1, 4, 3) for daltonlens
  lab_normal = rgb2lab(image_3d / 255.0).squeeze(0)  # Squeeze back to (4, 3)

  # Sort colors darkest to lightest so color order does not affect predictions
  dark_to_light = np.argsort(lab_normal[:, 0])
  features_12 = lab_normal[dark_to_light].flatten().astype(np.float32)

  # Simulate CVD views strictly for ground-truth labeling & Streamlit visual display
  normal_gap = get_smallest_color_gap(lab_normal)
  cvd_gaps = {}
  simulated_images = {}

  deficiency_types = {
      "deutan": simulate.Deficiency.DEUTAN,
      "protan": simulate.Deficiency.PROTAN,
      "tritan": simulate.Deficiency.TRITAN,
  }

  for name, deficiency in deficiency_types.items():
    sim_rgb = SIMULATOR.simulate_cvd(image_3d, deficiency, severity=1.0).squeeze(0)
    simulated_images[name] = sim_rgb
    lab_sim = rgb2lab(sim_rgb / 255.0)
    cvd_gaps[name] = get_smallest_color_gap(lab_sim)

  extra_info = {
      "normal_min_de": normal_gap,
      "cvd_min_de": cvd_gaps,
      "worst_cvd_de": min(cvd_gaps.values()),
      "simulations": simulated_images,
  }
  return features_12, extra_info