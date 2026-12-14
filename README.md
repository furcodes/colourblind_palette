# 🎨 Colour-blind friendly palette classifier

**Is this 4-colour palette safe for colour-blind people?** This project trains a machine-learning model that answers instantly, and says which type of colour blindness a palette fails for:

`friendly` · `prota_unsafe` (red-blind) · `deuta_unsafe` (green-blind) · `trita_unsafe` (blue-blind)

About 1 in 12 men has a colour-vision deficiency. Charts, dashboards and interfaces that rely on colour alone can become unreadable for them, and accessibility rules (WCAG, European Accessibility Act) make this a legal issue too.

## Results

| | |
|---|---|
| **Final model** | HistGradientBoosting on 134 whole-palette features |
| **Test macro F1** | **0.676** (95% CI 0.629–0.721), accuracy 0.680, chance = 0.25 |
| **Unsafe palettes caught** | 88% (safe vs unsafe view) |
| **Best classes** | trita_unsafe (F1 0.78), friendly (0.75) |
| **Main weakness** | protanopia vs deuteranopia, both red–green deficiencies |

5 supervised models were compared with GridSearchCV (5-fold CV on the training set only):

| Model | CV macro F1 |
|---|---|
| HistGradientBoosting | 0.634 |
| Random Forest | 0.605 |
| SVM (RBF) | 0.598 |
| Logistic Regression | 0.575 |
| KNN | 0.535 |

Unsupervised: a **PCA** fitted without labels. 39 components keep 95% of the variance, but the main components barely separate the classes: colour-blind safety is not the dominant structure in the data.

Full write-up: [`docs/memoria.md`](docs/memoria.md)

## Data

1,968 palettes (500 generated per class, 32 duplicates removed), labelled by simulating each colour-vision deficiency (Brettel 1997 via `daltonlens`) and measuring the smallest CIEDE2000 gap between the 4 colours. See `notebooks/01_Fuentes.ipynb`.

## Approach

- **Features from normal vision only.** The labels come from CVD simulation, so using the simulation as input would leak the answer.
- **The palette is judged as a whole:** every metric is computed for all 6 colour pairs. Colours are sorted dark → light, so input order doesn't matter.
- **The feature set is a hyperparameter** (12 CIELAB / 94 engineered / 134 all), chosen by cross-validation.
- **Pipeline + GridSearchCV** for every supervised model. The test set is used once, on the final model.
- Statistics: Kruskal–Wallis with Benjamini–Hochberg correction and effect sizes, bootstrap confidence intervals, McNemar tests, permutation importance.

## Repository structure

```
proyecto_final_ML_paletas_daltonismo
|-- data
|   |-- raw            palettes_df.pkl (original), palettes_raw.csv
|   |-- processed      palettes_processed.csv, palettes_features.csv
|   |-- train          train.csv
|   |-- test           test.csv
|-- notebooks
|   |-- 01_Fuentes.ipynb                   data source and labels
|   |-- 02_LimpiezaEDA.ipynb               cleaning, feature engineering, EDA, statistical tests
|   |-- 03_Entrenamiento_Evaluacion.ipynb  GridSearch, model comparison, PCA, final evaluation
|-- src
|   |-- features.py             original labelling functions (CVD simulation, needs daltonlens)
|   |-- feature_engineering.py  PaletteFeaturizer (sklearn transformer)
|   |-- data_processing.py      raw -> processed
|   |-- training.py             processed -> train/test, models
|   |-- evaluation.py           final model on the test set
|-- models
|   |-- trained_model_1..5.pkl  best pipeline of each supervised model
|   |-- trained_model_6.pkl     unsupervised PCA (see model_index.csv)
|   |-- final_model.pkl
|-- app_streamlit
|   |-- app.py
|   |-- requirements.txt
|-- docs
|   |-- memoria.md
|   |-- figures/, results/
|-- README.md
```

## How to run

```bash
pip install -r app_streamlit/requirements.txt

python src/data_processing.py   # raw -> processed
python src/training.py          # ~6 min on 2 CPU cores
python src/evaluation.py        # final test-set evaluation

streamlit run app_streamlit/app.py
```

The saved models need **scikit-learn 1.9.1**. With another version, rerun `src/training.py`.

## Streamlit demo
[Live Streamlit App demo](https://appapp-dfwipa4kzzatbsyzr4sv4c.streamlit.app/)

Enter 4 colours as RGB, or pick an example or random palette. The app shows:
- the palette with RGB and hex codes;
- the prediction with a plain-language explanation;
- the model's scores per class;
- how the palette looks with each type of colour blindness;
- the other 4 supervised models' predictions for comparison.

## Limitations and next steps

- The labels are a rule (simulation + threshold), so the model approximates that rule.
- About 42% of red–green-unsafe palettes fail for both protanopia and deuteranopia but carry one label → next step: **multi-label target** or a merged "red–green unsafe" class.
- Mostly random palettes → add real-world palettes.
- Calibrate probabilities and use a stricter "friendly" threshold to catch more unsafe palettes.
