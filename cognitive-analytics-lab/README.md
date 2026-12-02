# Cognitive Analytics Lab — Preprocessing, PCA & LDA

A browser-based teaching laboratory for demonstrating the complete workflow from raw tabular data to preprocessing, Principal Component Analysis (PCA), and Linear Discriminant Analysis (LDA).

The site is a static application and is ready for GitHub Pages. It does not need a backend, Python runtime, database, or API key after deployment.

## What is included

- **10,000 synthetic participant-level rows** across 50 nationality categories (exactly 200 rows per category).
- A reproducible dataset generator (`scripts/generate_dataset.py`) using seed `20261202`.
- Ten numerical analysis features: one simulated IQ score and nine simulated cognitive-domain indicators.
- A separate two-class demonstration outcome (`demo_class`) for the supervised LDA pathway.
- Deliberate data-quality issues for teaching: blank feature cells, extreme values and 20 exact duplicate rows.
- A data-exploration view with preview, variable dictionary, missingness and duplicate counts.
- Preprocessing controls for mean/median imputation, row deletion, duplicate removal, IQR or Z-score outlier treatment, and standard/min-max/robust scaling.
- A PCA pathway with explained-variance chart, cumulative variance, component scores and loadings.
- An LDA pathway with stratified train/test split, training-only preprocessing, discriminant projection, confusion matrix, accuracy, precision, recall and F1-score.
- CSV upload and downloads for raw data, processed data, PCA scores and LDA test predictions.
- GitHub Actions workflow for automatic GitHub Pages deployment.

## Quick start

### Run locally

The app loads the CSV using `fetch`, so do not open `index.html` directly with a `file://` URL. Start a local static server from this folder:

```bash
python -m http.server 8000
```

Then open <http://localhost:8000>.

No Python packages are required to run the site. Python is only needed if you want to regenerate or validate the dataset.

### Deploy to GitHub Pages

1. Create a new GitHub repository, for example `cognitive-analytics-lab`.
2. Upload or push the complete contents of this folder to the repository's `main` branch.
3. In GitHub, open **Settings → Pages**.
4. Under **Build and deployment**, set **Source** to **GitHub Actions**.
5. The workflow in `.github/workflows/deploy-pages.yml` deploys the site after a push to `main` (or when manually triggered from the Actions tab).
6. Once the workflow succeeds, GitHub will show the published Pages URL in the workflow deployment summary and in Settings → Pages.

The workflow publishes the repository root as a static site. Keep `index.html`, `assets/`, `js/` and `data/` in the repository root structure.

## Dataset structure

`data/synthetic_cognitive_dataset.csv` contains these columns:

| Column | Role | Description |
|---|---|---|
| `participant_id` | Identifier | Synthetic ID; not a real participant identifier |
| `nationality` | Categorical metadata | One of 50 nationality labels used by the generator |
| `reference_iq_mean_lynn_becker_2019` | Reference metadata | Country-level reference value used as a simulation parameter; not an individual feature |
| `iq_score` | Numerical feature | Simulated individual score drawn around the nationality reference mean |
| `verbal_reasoning` | Numerical feature | Simulated verbal reasoning indicator, nominal 0–100 scale |
| `quantitative_reasoning` | Numerical feature | Simulated quantitative reasoning indicator, nominal 0–100 scale |
| `visuospatial_reasoning` | Numerical feature | Simulated visuospatial reasoning indicator, nominal 0–100 scale |
| `working_memory` | Numerical feature | Simulated working-memory indicator, nominal 0–100 scale |
| `processing_speed` | Numerical feature | Simulated processing-speed indicator, nominal 0–100 scale |
| `attention_control` | Numerical feature | Simulated attention-control indicator, nominal 0–100 scale |
| `executive_function` | Numerical feature | Simulated executive-function indicator, nominal 0–100 scale |
| `inductive_reasoning` | Numerical feature | Simulated inductive-reasoning indicator, nominal 0–100 scale |
| `cognitive_flexibility` | Numerical feature | Simulated cognitive-flexibility indicator, nominal 0–100 scale |
| `demo_class` | LDA target | Artificial `Group A` / `Group B` class used only to demonstrate supervised classification |

The nine cognitive-domain variables are generated from a shared latent score plus domain-specific random variation. Small artificial class-profile shifts are added to selected domains so that the LDA demonstration has a learnable signal. The domain variables are not validated psychometric scales, and the class label is not a diagnosis or clinical outcome.

### Intentional data-quality issues

The raw CSV deliberately contains approximately:

- 0.8% missing values per feature cell (randomly injected);
- 0.15% extreme values per feature column;
- 20 exact duplicate rows.

The nominal 0–100 cognitive-domain scale can be exceeded by deliberately injected outliers. This is intentional, so the learner can see how outlier detection and treatment affect the data.

## Reference-data provenance

The reference means in `data/national_iq_reference_2019.csv` are transcribed from the **NIQ column** in the 2019 Lynn–Becker national-IQ table, version 1.3.3. The table describes NIQ as the QNW+SAS+GEO estimate. The selected 50 countries are included to create a balanced teaching dataset (200 records per nationality).

Sources:

- Lynn, R. and Becker, D. (2019). *The Intelligence of Nations*. [Book PDF](https://www.intelligence-humaine.com/wp-content/uploads/2019/04/THE-INTELLIGENCE-OF-NATIONS-Richard-Lynn-David-Becker.pdf).
- [2019 national-IQ table and column description](https://akarlin.com/iq-2019/), identifying the NIQ column as QNW+SAS+GEO and the underlying Becker dataset as version 1.3.3.
- [View on IQ dataset release history](https://viewoniq.org/national-iq-dataset/).
- Warne, R. T. (2023). “National Mean IQ Estimates: Validity, Data Quality, and Recommendations.” *Evolutionary Psychological Science*, 9, 197–223. [https://doi.org/10.1007/s40806-022-00351-y](https://doi.org/10.1007/s40806-022-00351-y).

**Interpretation note:** The national estimates have documented methodological and data-quality criticisms, including concerns about sample representativeness and cross-country comparability. They are retained here as the requested simulation input, not endorsed as validated population parameters. The synthetic rows must not be interpreted as measured individual intelligence, and this dataset must not be used for clinical, educational, employment or other real-world decisions.

## Reproducibility

Regenerate the data from the project root:

```bash
python scripts/generate_dataset.py
```

The generator uses only the Python standard library. The seed, row count, reference-source version and data-quality design are also recorded in `data/dataset_manifest.json`.

Validate the generated data:

```bash
python scripts/validate_dataset.py
```

## Analysis notes

### Preprocessing

The preprocessing studio applies its selected settings to the complete dataset to make the effects visible. It supports:

- mean or median imputation;
- dropping rows with missing selected feature values;
- exact duplicate removal;
- IQR-fence winsorisation or row removal;
- Z-score capping at mean ± 3 standard deviations;
- no scaling, Z-score standardisation, min-max scaling or robust scaling.

For a real study, the correct missing-data and outlier strategy must be justified by the study design and data-generating process. Do not delete observations solely because a statistical rule flags them.

### PCA

PCA is implemented using the sample covariance matrix and a symmetric Jacobi eigen-decomposition. Components are ordered by descending eigenvalue. The interface displays the explained-variance ratio, cumulative explained variance, component scores and eigenvector coefficients (loadings).

### LDA

LDA uses a stratified train/test split and a pooled within-class covariance matrix with a small ridge regularisation term. The app fits imputation values, outlier thresholds and scaling parameters on the training split, then applies those fitted parameters to the test split. Classification metrics are calculated on the held-out test data.

The implementation is designed for teaching and exploratory demonstration. It is not a substitute for a validated statistical package or a full clinical modelling protocol.

## Uploading a thesis dataset

1. Export a de-identified CSV from SPSS, Minitab, R, Python or another statistical package.
2. Select **Explore data → Choose CSV**.
3. Inspect variable types, missing values, duplicate rows and observed ranges.
4. Select the appropriate numerical predictors in the PCA or LDA pathway.
5. For LDA, select the actual categorical target column. Do not include the target as a predictor.
6. Confirm the preprocessing choices and validation plan with the thesis supervisor or statistician.

The browser reads the uploaded file locally in the page. The app does not send uploaded CSV contents to a server. Do not upload identifiable patient information to a public GitHub repository.

## Technical details

- HTML, CSS and vanilla JavaScript.
- Plotly.js is loaded from a public CDN for interactive charts, so the browser needs an internet connection for charts.
- All dataset processing and model calculations run in the browser.
- No server-side processing, analytics endpoint, account login or API key is used.

## License

The application source code is provided under the MIT License. The national-IQ reference values retain attribution to their cited source; check source terms before reusing the reference table in another project.
