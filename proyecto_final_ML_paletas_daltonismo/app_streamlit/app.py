"""
Colour-blind palette checker - Streamlit demo of the final model.

Run from the repository root:
    pip install -r app_streamlit/requirements.txt
    streamlit run app_streamlit/app.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the pickled pipelines import src.feature_engineering

from src.feature_engineering import RGB_COLS, to_hex  # noqa: E402

MODELS = ROOT / "models"
CLASSES = ["friendly", "prota_unsafe", "deuta_unsafe", "trita_unsafe"]
VERDICT = {
    "friendly": ("✅ Colour-blind friendly", "All 4 colours should stay distinguishable for the three main types of colour blindness."),
    "prota_unsafe": ("⚠️ Unsafe for protanopia", "People without red cones (protanopia) will likely confuse at least two of these colours."),
    "deuta_unsafe": ("⚠️ Unsafe for deuteranopia", "People without green cones (deuteranopia, the most common type) will likely confuse at least two of these colours."),
    "trita_unsafe": ("⚠️ Unsafe for tritanopia", "People without blue cones (tritanopia) will likely confuse at least two of these colours."),
}
EXAMPLES = {
    "Default (blue, orange, green, red)": [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)],
    "Okabe-Ito (4 of its colours)": [(0, 114, 178), (230, 159, 0), (0, 158, 115), (204, 121, 167)],
    "Traffic light + blue": [(220, 30, 30), (240, 200, 0), (40, 170, 60), (30, 90, 200)],
    "Pastels": [(251, 180, 174), (179, 205, 227), (204, 235, 197), (222, 203, 228)],
}

st.set_page_config(page_title="Colour-blind palette checker", page_icon="🎨", layout="wide")


# --------------------------------------------------------------------------- #
# Model + simulation
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_models():
    final = joblib.load(MODELS / "final_model.pkl")
    index = pd.read_csv(MODELS / "model_index.csv")
    others = {r.model: joblib.load(MODELS / r.file) for r in index.itertuples()
              if r.file != "final_model.pkl" and r.type == "supervised"}
    final_name = index.loc[index.file == "final_model.pkl", "model"].iloc[0]
    return final, final_name, others


def simulate(palette):
    """Palette as seen with each deficiency. Uses DaltonLens (Brettel 1997, same model as the
    labels) when installed, otherwise the Machado 2009 matrices. Display only."""
    rgb = np.array(palette, dtype=np.uint8)[None]
    try:
        from daltonlens import simulate as dl
        sim = dl.Simulator_Brettel1997()
        kinds = {"Protanopia": dl.Deficiency.PROTAN, "Deuteranopia": dl.Deficiency.DEUTAN,
                 "Tritanopia": dl.Deficiency.TRITAN}
        return {k: sim.simulate_cvd(rgb, d, severity=1.0)[0] for k, d in kinds.items()}, "DaltonLens (Brettel 1997)"
    except ImportError:
        mats = {
            "Protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
            "Deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
            "Tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
        }
        c = rgb[0] / 255.0
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        out = {}
        for k, m in mats.items():
            s = np.clip(lin @ np.array(m).T, 0, 1)
            out[k] = np.round(np.where(s <= 0.0031308, s * 12.92, 1.055 * s ** (1 / 2.4) - 0.055) * 255)
        return out, "Machado 2009 (install daltonlens to match the labels exactly)"


def swatches(colours, height=110, codes=True):
    blocks = ""
    for c in colours:
        rgb = tuple(int(v) for v in c)
        label = (f'<span style="background:rgba(255,255,255,.88);color:#111;border-radius:4px;'
                 f'padding:3px 7px;font:12px monospace;text-align:center">rgb{rgb}<br>{to_hex(rgb)}</span>'
                 if codes else "")
        blocks += (f'<div style="flex:1;background:{to_hex(rgb)};height:{height}px;display:flex;'
                   f'align-items:flex-end;justify-content:center;padding-bottom:8px">{label}</div>')
    st.markdown(f'<div style="display:flex;border-radius:10px;overflow:hidden;margin-bottom:6px">{blocks}</div>',
                unsafe_allow_html=True)


def to_frame(palette):
    return pd.DataFrame([[v for c in palette for v in c]], columns=RGB_COLS)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def set_palette(pal):
    for i, col in enumerate(pal):
        for j, ch in enumerate("RGB"):
            st.session_state[f"c{i}_{ch}"] = int(col[j])


def random_palette():
    set_palette(np.random.default_rng().integers(0, 256, (4, 3)))


def load_example():
    set_palette(EXAMPLES[st.session_state["example"]])


if "c0_R" not in st.session_state:
    set_palette(EXAMPLES["Default (blue, orange, green, red)"])

# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
try:
    final, final_name, others = load_models()
except FileNotFoundError:
    st.error("No trained model found. Run `python src/training.py` from the repository root first.")
    st.stop()

st.title("🎨 Colour-blind palette checker")
st.caption("Enter a 4-colour palette as RGB values (0–255). The model predicts whether it is safe "
           "for colour-blind people and, if not, which type of colour blindness it fails for.")

c1, c2, c3 = st.columns([2, 1, 1])
c1.selectbox("Example palettes", list(EXAMPLES), key="example", on_change=load_example)
c2.button("🎲 Random palette", on_click=random_palette, use_container_width=True)
c3.button("↺ Reset", on_click=set_palette, args=(EXAMPLES["Default (blue, orange, green, red)"],),
          use_container_width=True)

palette = []
for i, col in enumerate(st.columns(4)):
    with col:
        st.markdown(f"**Colour {i + 1}**")
        palette.append(tuple(st.number_input(ch, min_value=0, max_value=255, step=1, key=f"c{i}_{ch}")
                             for ch in "RGB"))

st.subheader("Your palette")
swatches(palette)

# prediction
X = to_frame(palette)
pred = final.predict(X)[0]
proba = pd.Series(final.predict_proba(X)[0], index=final.classes_).reindex(CLASSES)
title, text = VERDICT[pred]

st.subheader("Prediction")
(st.success if pred == "friendly" else st.warning)(f"### {title}\n{text}")

left, right = st.columns([3, 2])
with left:
    st.markdown("**Model scores per class**")
    st.bar_chart(proba.rename("score"), horizontal=True, height=220)
    st.caption("Scores come from a gradient-boosting model and are not calibrated probabilities: "
               "read them as a ranking. The model is right about 68% of the time on unseen palettes "
               "(4 classes, chance = 25%), and catches about 88% of unsafe palettes.")
with right:
    st.markdown("**How it looks with colour blindness**")
    sims, method = simulate(palette)
    for name, cols in sims.items():
        st.caption(name)
        swatches(cols, height=38, codes=False)
    st.caption(f"Simulation: {method}. Shown for checking by eye; the model never sees it.")

with st.expander("Compare with the other models"):
    rows = [{"model": f"{n}{' (final)' if n == final_name else ''}", "prediction": m.predict(X)[0]}
            for n, m in others.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with st.expander("About the model"):
    st.markdown(f"""
- **Final model:** {final_name.replace('_', ' ')}, chosen by 5-fold cross-validation among 5 supervised models.
- **Input:** 134 features computed from the 4 colours as seen with normal vision: per-colour values,
  all 6 colour pairs (contrast, red–green and blue–yellow gaps, CIEDE2000…) and palette spread.
  Colour order doesn't matter.
- **Training data:** 1,968 palettes labelled by simulating each colour-vision deficiency.
- **Main limitation:** protanopia and deuteranopia are often confused with each other, since both are
  red–green deficiencies.
""")
