# Project report: predicting colour-blind friendly palettes

## 1. Problem and business context

Colour is used to carry information in charts, dashboards, maps, apps and signage. About 1 in 12 men and 1 in 200 women have a colour-vision deficiency (CVD), mostly red–green. A palette that looks clear to the designer can merge two categories into one for these users.

Accessibility is also a legal and reputational issue: WCAG guidelines say colour must not be the only way to convey information, and the European Accessibility Act applies to many digital products and services in the EU since June 2025.

**Goal:** given a 4-colour palette, predict instantly whether it is safe for colour-blind people and, if not, which deficiency it fails for:

| Class | Meaning |
|---|---|
| `friendly` | All 4 colours stay distinguishable for the three deficiency types |
| `prota_unsafe` | At least two colours become confusable with protanopia (no red cones) |
| `deuta_unsafe` | Same with deuteranopia (no green cones) |
| `trita_unsafe` | Same with tritanopia (no blue cones) |

**Who would use it:** designers, data-visualisation and BI teams, front-end developers, accessibility auditors. Possible integrations: a plug-in for design tools, a check in a chart library, a step in a design-system CI pipeline.

**Business value:** catch inaccessible palettes before they ship, reduce manual accessibility review time, and lower legal and reputational risk.

## 2. Data

No public dataset labels palettes by CVD safety, so the data was **generated**:

- Palettes of 4 RGB colours, mostly random, plus some ColorBrewer palettes.
- Labels computed with `src/features.py`: each palette is simulated with protanopia, deuteranopia and tritanopia (Brettel 1997 model, `daltonlens`, full severity), and the smallest CIEDE2000 gap among the 6 colour pairs decides the class.
- 500 palettes per class (2,000 rows). Balanced on purpose: tritanopia is far rarer in people, but the rows are palettes, not people, and the model needs as many examples of each failure.

**Cleaning** (`src/data_processing.py`): no missing values, no palette with conflicting labels, **32 duplicates removed** (mostly repeated ColorBrewer palettes, which would otherwise leak between train and test). Final dataset: **1,968 palettes**, 490–495 per class, 12 RGB fields + label.

## 3. Exploratory analysis (notebook 02)

- **Raw RGB channels are uninformative:** their distributions overlap almost completely between classes. What matters is how the 4 colours relate to each other.
- **Kruskal–Wallis** test per feature (non-normal data), Benjamini–Hochberg correction for 134 tests: **122 features differ significantly** between classes, but only **11 have a medium effect size** (ε² ≥ 0.06) and none a large one. The signal is real but subtle.
- The class differences follow the biology:
  - prota/deuta-unsafe palettes have the **smallest blue–yellow (b\*) gaps**: once red–green information is lost, nothing else separates the colours;
  - trita-unsafe palettes have large b\* gaps but **small red–green gaps**;
  - friendly palettes have larger gaps on both axes and a wider lightness range.
- **Prota and deuta look alike** in every feature, as both are red–green deficiencies.
- Several features are strongly correlated (multicollinearity), relevant for linear models and for interpreting importances.
- Labelling rule, estimated from the data with an approximate simulation (Machado 2009): unsafe palettes have a smallest gap below about 11 CIEDE2000 units, friendly palettes have every gap at about 15 or above. Palettes in between appear to have been left out.

## 4. Feature engineering

Labels were made by simulating CVD, so **no simulation is used as a feature** (it would leak the answer). All features describe the palette as seen with normal vision, and colours are **sorted darkest → lightest** so that input order doesn't matter.

The palette is judged **as a whole**: it fails as soon as any of its 6 pairs becomes confusable, so every pair metric is kept for all 6 pairs (sorted by size), plus mean and standard deviation.

| Feature set | Size | Content |
|---|---|---|
| `lab` | 12 | L\*, a\*, b\* per colour (the original `features.py` approach) |
| `engineered` | 94 | per colour: RGB, hue (sin/cos), saturation, value, luminance, red–green and blue–yellow axes; for all 6 pairs: RGB distance, WCAG contrast, red–green, blue–yellow, hue and luminance gaps; palette spread |
| `all` | 134 | `engineered` + `lab` + CIEDE2000, Δa\*, Δb\* for all 6 pairs + Lab spread |

The choice between the three sets is a **hyperparameter of the GridSearch**, so it is decided by cross-validation, not by intuition.

## 5. Modelling (notebook 03, `src/training.py`)

**Protocol**

- Stratified **80/20 split**: 1,574 training palettes, 394 test palettes.
- Every supervised model is an sklearn **Pipeline** (`PaletteFeaturizer → scaler → estimator`) tuned with **GridSearchCV**, 5-fold stratified CV, scoring = **macro F1** (all classes count equally).
- The unsupervised model is a **PCA** (`PaletteFeaturizer → scaler → PCA`, 95% of the variance), fitted without labels and analysed on its own.
- Cross-validation replaces a separate validation set. All model comparison and selection use the training set only. The **test set is used once**, on the final model.

**Supervised models tried**

| Model | Type | Best feature set | CV macro F1 (mean ± std) |
|---|---|---|---|
| **HistGradientBoosting** | supervised | all | **0.634 ± 0.006** |
| Random Forest | supervised | all | 0.605 ± 0.016 |
| SVM (RBF, calibrated) | supervised | all | 0.598 ± 0.021 |
| Logistic Regression | supervised | all | 0.575 ± 0.019 |
| KNN (k = 5, distance-weighted) | supervised | lab | 0.535 ± 0.031 |

Chance level = 0.25.

**Feature sets:** `all` is best for 4 of 5 models. Against the 12 plain CIELAB values, the whole-palette features add about 4 points for HistGradientBoosting (0.596 → 0.634), 3 for Random Forest and 11 for logistic regression. KNN prefers the small `lab` set because distances degrade in 134 dimensions.

**Significance:** an exact McNemar test on out-of-fold predictions (training set) shows HistGradientBoosting is significantly better than every other model at 5%. Random Forest is the closest (p ≈ 0.01).

**Unsupervised model, PCA:**
- 27 components are needed for 90% of the variance, 39 for 95%.
- PC1 = overall colour spread, PC2 = lightness spread, PC3 = red–green spread.
- The biggest direction is not the useful one: PC1 holds 18% of the variance but barely separates the classes (Kruskal–Wallis ε² = 0.01). The most separating component, PC4 (ε² = 0.06), holds only 7%. On the 2D map the classes overlap completely.
- **Conclusion:** colour-blind safety is not the dominant structure in the data. It depends on the smallest gap on one colour axis, which PCA ranks as minor. That is why this is a supervised problem.

**Overfitting:** the tree ensembles fit the training folds perfectly (train F1 = 1.0) but still have the best validation scores. Stronger regularisation is the first improvement to try.

## 6. Results on the test set (final model, used once)

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| Accuracy | 0.680 | [0.635, 0.726] |
| Macro F1 | 0.676 | [0.629, 0.721] |
| Balanced accuracy | 0.680 | |

The CV estimate (0.634) falls inside the test interval, so the model generalises as expected.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| friendly | 0.696 | 0.808 | 0.748 |
| prota_unsafe | 0.650 | 0.525 | 0.581 |
| deuta_unsafe | 0.598 | 0.592 | 0.595 |
| trita_unsafe | 0.765 | 0.796 | 0.780 |

**Business view ("can I use this palette?"):** collapsing the 3 unsafe classes, the model catches **88% of unsafe palettes**, with a binary accuracy of 86%. 35 of 295 unsafe test palettes would be wrongly called friendly; 19 friendly palettes would be flagged unnecessarily.

**Interpretation (permutation importance):** the model relies most on the red–green position of the middle colours, the smallest CIEDE2000 gap of the palette, and blue–yellow gaps between pairs. These are exactly the colour axes the three deficiencies remove, so the model learned a meaningful rule, not an artefact.

**Main error: prota ↔ deuta.** An approximate simulation suggests about **42% of red–green-unsafe palettes fail for both** protanopia and deuteranopia, yet each carries only one label. Part of the error is built into the single-label target.

The model's probabilities are **not calibrated** (it is often 100% sure of its mistakes). The app presents them as a ranking.

## 7. Limitations

- **Synthetic labels:** the target is a deterministic rule (simulation + threshold). The model approximates that rule from normal-vision features; it is not an independent judgement of accessibility, and it is only as good as the simulation and threshold.
- **Single label:** palettes unsafe for several deficiencies are forced into one class.
- **Mostly random palettes:** real palettes (brand guides, chart libraries) look different, so performance on them may vary.
- **Small dataset** (1,968 rows) for 134 features; the CV-based selection score is slightly optimistic (nested CV would correct this).
- Full-severity deficiencies only; real CVD ranges from mild to complete.

## 8. Next steps

1. **Multi-label target**, or merge prota/deuta into "red–green unsafe", which would remove most errors.
2. **Probability calibration** and a stricter threshold for "friendly", to cut the 12% of unsafe palettes that slip through.
3. More data, especially **real-world palettes**, and palettes of other sizes (3–8 colours).
4. Regularise the boosting model; try nested CV.
5. **Scalability and integration:** prediction takes milliseconds per palette on a CPU, so it can run as an API, a design-tool plug-in or a CI check at negligible cost. The main cost is development and maintenance. The return is fewer accessibility defects reaching users and less manual review.
