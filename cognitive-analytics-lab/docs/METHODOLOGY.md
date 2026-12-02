# Simulation and analysis methodology

## 1. Simulation design

The dataset generator creates 50 nationality groups with 200 rows per group, producing 10,000 rows before quality-issue injection. The nationality reference value is read from the package's `national_iq_reference_2019.csv` table.

For each synthetic record:

1. An individual `iq_score` is drawn from a normal distribution centred on that nationality's reference mean, with a within-group standard deviation of 15.
2. A standardised latent score is calculated as `(iq_score - 100) / 15`.
3. Each of the nine cognitive-domain scores is generated from a weighted combination of the latent score and an independent standard-normal draw.
4. The resulting domain score is mapped to a nominal 0–100 scale.
5. `demo_class` is assigned in a balanced manner within each nationality. Small artificial shifts are added to selected domain variables for Group B to create a demonstration signal for LDA.

The domain loading values are fixed in `scripts/generate_dataset.py`. They are simulation parameters, not empirical psychometric coefficients.

## 2. Data-quality injection

After record generation, the script injects:

- randomly missing feature values at approximately 0.8% per feature cell;
- extreme values at approximately 0.15% of values in each feature column;
- 20 exact duplicate rows.

These defects are deliberately included to make preprocessing decisions visible in the teaching interface.

## 3. Preprocessing methods

For each selected feature, imputation statistics are calculated from the data used to fit the preprocessing pipeline. Outlier thresholds are then calculated from the imputed values. Scaling statistics are calculated after the selected outlier operation.

- **Mean imputation:** replace missing values with the feature mean.
- **Median imputation:** replace missing values with the feature median.
- **IQR fences:** lower fence = Q1 − 1.5 × IQR; upper fence = Q3 + 1.5 × IQR.
- **Z-score cap:** values are capped at mean ± 3 standard deviations.
- **Standardisation:** `(x − mean) / SD`.
- **Min-max scaling:** `(x − minimum) / (maximum − minimum)`.
- **Robust scaling:** `(x − median) / IQR`.

The preprocessing studio fits these values on the full demonstration dataset to illustrate the transformations. The LDA workflow instead fits the preprocessing parameters on the training split only and applies them to the test split.

## 4. PCA implementation

The selected feature matrix is centred and the sample covariance matrix is calculated. A Jacobi symmetric eigen-decomposition returns eigenvalues and eigenvectors. Components are ordered from largest to smallest eigenvalue.

- Explained variance ratio = component eigenvalue / sum of all eigenvalues.
- Cumulative explained variance = running sum of the explained variance ratios.
- Component scores = centred observations multiplied by the ordered eigenvector matrix.
- The displayed loading coefficients are the entries of the eigenvectors.

PCA is run without using the demonstration class label. A label may be used to colour the score plot after fitting, but it does not enter the PCA calculation.

## 5. LDA implementation

The target must be categorical and contain at least two classes. A stratified random split is used to preserve approximate class proportions in the training and test subsets.

The pooled within-class covariance matrix is estimated from the training data and regularised by adding a small value to its diagonal. The classifier uses the standard linear discriminant score for each class:

`score_k(x) = x' Σ⁻¹ μ_k − 0.5 μ_k' Σ⁻¹ μ_k + log(π_k)`

where `Σ` is the regularised pooled covariance matrix, `μ_k` is the training mean for class k, and `π_k` is the training class prior.

The Fisher projection is obtained from the symmetric form of the generalised eigenproblem involving within-class and between-class scatter matrices. At most C−1 discriminant dimensions are available for C classes.

Performance is calculated on the held-out test split using accuracy, class-wise precision, recall, F1-score and a confusion matrix. The test set is not used to fit imputation, outlier or scaling parameters.

## 6. Intended use and limits

This package demonstrates statistical workflow mechanics. It does not validate the simulated indicators, the reference values, the class label or any clinical conclusion. For a real clinical thesis, the analysis must be based on the approved study protocol, suitable variables, a justified missing-data strategy, appropriate assumptions and a defensible validation design.
