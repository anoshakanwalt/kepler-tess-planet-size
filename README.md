# Do Planet-Size Models Transfer from Kepler to TESS?

CS3072 Data Science Using Python, Fall 2026, Effat University
Instructor: Dr. Zain Balfagih
Team: Anosha Kanwal, Amira Atiah, Busra Suleymanoglu, Soundous Talha

We train a regression model to predict exoplanet radius from orbital, stellar and system properties using planets found by NASA's Kepler mission, test whether it still works on planets found by the newer TESS mission, and explain the difference with interpretable machine learning.

## Repository structure

```
data/
  raw/PSCompPars_2026.11.05_14.57.23.csv   original NASA download, never edited
  processed/planets_clean.csv              4,796 transit planets, columns we use
  splits/test_planets.csv                  frozen held-out planets (do not regenerate)
notebooks/
  01_data.ipynb            cleaning, split, description (Anosha)
  02_kepler_model.ipynb    Kepler models and tuning (Amira)
  03_transfer.ipynb        transfer test and fixes (Busra)
  04_interpretation.ipynb  importance and partial dependence (Soundous)
figures/                   interpretation figures from notebook 04
models/                    saved final model (kepler_model.joblib)
report.ipynb               final report; runs top to bottom
```

## How to run

```
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order (01 to 04), then `report.ipynb`. Do not rerun the split cell in `01_data.ipynb` after `data/splits/test_planets.csv` has been pushed.

## Data source

NASA Exoplanet Archive, Planetary Systems Composite Parameters (PSCompPars), doi:10.26133/NEA13. Downloaded 5 November 2026; 6,464 confirmed planets, 84 columns, discoveries from 1992 to 2026.

## Codebook (`data/processed/planets_clean.csv`)

| Column | Meaning | Units / values | Role |
| --- | --- | --- | --- |
| `pl_name` | Planet name | text | identifier |
| `hostname` | Host star name | text | identifier, used to group the split |
| `mission` | Mission that found the planet, derived from `disc_facility` | Kepler, TESS, K2, Other | split variable; feature only in the step 3 experiment |
| `disc_facility` | Discovery facility | text | description only |
| `disc_year` | Discovery year | year | description only |
| `pl_rade` | Planet radius | Earth radii | outcome (original scale) |
| `log_radius` | log10 of `pl_rade` | log10(Earth radii) | outcome (modeled) |
| `pl_orbper` | Orbital period | days | continuous predictor |
| `pl_orbsmax` | Orbit semi-major axis | AU | continuous predictor |
| `pl_orbeccen` | Orbital eccentricity | 0 = circular, up to 1 | continuous predictor |
| `pl_insol` | Insolation flux received by the planet | Earth flux | continuous predictor |
| `pl_eqt` | Planet equilibrium temperature | K | continuous predictor |
| `st_teff` | Star effective temperature | K | continuous predictor |
| `st_rad` | Star radius | solar radii | continuous predictor |
| `st_mass` | Star mass | solar masses | continuous predictor |
| `st_met` | Star metallicity | dex | continuous predictor |
| `st_logg` | Star surface gravity | log10(cm/s²) | continuous predictor |
| `sy_dist` | Distance to the system | parsecs | continuous predictor |
| `sy_vmag` | V-band brightness | magnitude (lower = brighter) | continuous predictor |
| `sy_kmag` | Ks-band brightness | magnitude | continuous predictor |
| `sy_gaiamag` | Gaia brightness | magnitude | continuous predictor |
| `sy_snum` | Number of stars in the system | count | discrete predictor |
| `sy_pnum` | Number of planets in the system | count | discrete predictor |
| `ttv_flag` | Transit timing variations detected | 0 = no, 1 = yes | categorical predictor |
| `star_class` | Star class derived from `st_teff` | M < 3,900 K; K 3,900–5,300 K; G 5,300–6,000 K; F 6,000–7,500 K; A+ ≥ 7,500 K | categorical predictor |

## Decisions log

- Rows: transit planets with a measured radius (4,796). Only Kepler (2,762) and TESS (1,019) are modeled.
- Outcome is modeled as log10(radius) because radius is strongly right-skewed (skewness 1.75 vs 0.72 after the log).
- Planet mass (`pl_bmasse`, `pl_bmassj`, `pl_bmassprov`) is excluded: the archive estimates it from radius for most transit planets, so it would leak the answer.
- `st_spectype` is replaced by `star_class`: spectral type is missing for 93% of Kepler planets but 54% of TESS planets, so its gaps would reveal the mission.
- `disc_year`, `disc_facility`, names, coordinates and all `err1`, `err2` and `lim` columns are not predictors.
- Split: 20% of Kepler and 30% of TESS host stars held out with `GroupShuffleSplit(random_state=42)`, grouped by `hostname`. Result: Kepler 2,222 train / 540 test, TESS 706 train / 313 test planets.
- Eccentricity: 91% of known Kepler values are exactly 0 (against 38% for TESS), suggesting many Kepler orbits were assumed circular rather than measured. Kept as a predictor, flagged as a limitation.
- Missing values: median imputation fitted on training data only, inside a scikit-learn `Pipeline`.
- Metrics: R² on the log scale; RMSE and MAE on the log scale and in Earth radii. Missions are compared with RMSE on the log scale, because R² depends on how much sizes vary in each test set.
- `random_state=42` everywhere.
