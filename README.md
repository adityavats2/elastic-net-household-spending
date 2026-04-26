# Elastic Net Household Spending Model

This project analyzes household spending and demographic data to model the
proportion of household income spent on personal insurance and retirement-related
expenses.

The main contribution in this repository is my Part 2A work: an Elastic Net
regression pipeline for predicting insurance and retirement spending burden from
household spending and demographic features.

## My Contribution: Part 2A

The primary script is:

- `elastic_net_spending_model.py`

This file contains the cleaned and consolidated version of my Elastic Net
regression analysis. The workflow:

1. Loads household spending and demographic datasets.
2. Merges them on the shared `CODE` key.
3. Cleans the merged data by removing missing values, duplicates, and extreme
   outliers.
4. Creates the regression target:

   ```python
   target = HSEP001S / HSHNIAGG
   ```

   This represents the proportion of household income spent on personal
   insurance and retirement/pension expenses.

5. Removes direct leakage columns from the feature matrix.
6. Splits the data into training and testing sets.
7. Standardizes features for regularized regression.
8. Trains an Elastic Net model with cross-validated hyperparameter tuning.
9. Evaluates model performance using R-squared, MSE, RMSE, and bootstrap
   confidence intervals.
10. Prints the top coefficient-based features for model interpretation.
11. Saves an actual-vs-predicted plot.

Elastic Net was used because it combines L1 and L2 regularization, allowing the
model to handle a large number of correlated spending and demographic predictors
while still producing interpretable coefficients.

## Archived Group/Reference Files

The `archive/` folder contains earlier Colab-exported scripts from other parts
of the broader group project, plus the original Colab export of my Part 2A work:

- `archive/part_2a.py`: Original Colab-exported version of my Elastic Net
  regression analysis, kept for provenance.
- `archive/part_1.py`: PCA, K-Means clustering, and UMAP analysis.
- `archive/part_2b_&_2c.py`: XGBoost regression and SHAP explainability.
- `archive/untitled.py`: Additional exploratory analysis similar to Part 1.

These archived files are included for project context and provenance only. The
main contribution I am presenting in this repository is the cleaned, runnable
Elastic Net pipeline in `elastic_net_spending_model.py`. The archived files may
still contain Google Colab-specific syntax such as `!pip install` or `!gdown`.

## Data

The project uses two datasets:

- `data/HouseholdSpend.csv`: household spending and income variables.
- `data/DemoStats.csv`: demographic statistics.

The full CSV files are treated as local-only data because they are large. They
are ignored by Git and should be downloaded locally when needed.

The datasets are downloaded with:

```bash
python setup.py
```

The repository also includes lightweight sample files for demo/testing:

- `data/sample/HouseholdSpend_sample.csv`
- `data/sample/DemoStats_sample.csv`

These sample files allow the main pipeline to run without downloading the full
datasets.

## Setup

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Download the datasets:

```bash
python setup.py
```

## Running The Main Analysis

Run the lightweight sample-data demo:

```bash
python elastic_net_spending_model.py --use-sample-data --bootstrap-iterations 25
```

Run a quick local version using the full local CSVs:

```bash
python elastic_net_spending_model.py
```

By default, the script runs in `quick` mode. Quick mode reads a limited number of
rows from each CSV so the project can be tested locally without scanning the full
datasets.

You can also run it explicitly:

```bash
python elastic_net_spending_model.py --mode quick --max-rows 5000
```

For the full dataset workflow, first download the full CSVs with `setup.py`, then
run:

```bash
python elastic_net_spending_model.py --mode full
```

## Expected Outputs

The script prints a terminal summary containing:

- Run mode and input data paths.
- Rows and features used after preprocessing.
- Best Elastic Net hyperparameters.
- Cross-validated R-squared.
- Test R-squared, MSE, and RMSE.
- Bootstrap confidence interval for test R-squared.
- Top five coefficient-based features and whether they increase or decrease the
  predicted target.

It also saves the actual-vs-predicted plot to:

```text
outputs/actual_vs_predicted.png
```

Generated outputs are ignored by Git so the repository stays lightweight.

## Sample Results

The following results are from the lightweight sample-data run:

```bash
python elastic_net_spending_model.py --use-sample-data --bootstrap-iterations 25
```

This sample run used 911 rows after preprocessing and 345 model features. The
Elastic Net model selected the following hyperparameters:

- `alpha`: `0.01`
- `l1_ratio`: `0.1`
- Cross-validated R-squared: `0.3680`

Held-out test performance:

- Test R-squared: `0.3479`
- MSE: `0.00006198`
- RMSE: `0.007873`
- 95% bootstrap R-squared confidence interval: `[0.2669, 0.3973]`

Top coefficient-based features from the sample run:

| Rank | Feature | Coefficient | Direction |
| --- | --- | ---: | --- |
| 1 | `ECYMTNAVG` | `-0.003343` | Decreases target |
| 2 | `ECYHRIAVG` | `-0.002337` | Decreases target |
| 3 | `ECYPTAAVG` | `-0.001909` | Decreases target |
| 4 | `ECYHFSWC` | `+0.000426` | Increases target |
| 5 | `ECYACTPR` | `+0.000180` | Increases target |

The actual-vs-predicted plot below compares the observed spending burden against
the Elastic Net predictions on the held-out test set. Points closer to the
diagonal pattern indicate predictions that are closer to the true target value.

![Actual vs predicted Elastic Net spending burden](docs/assets/actual_vs_predicted_sample.png)

These sample results are intended to demonstrate that the pipeline runs end to
end from the versioned sample data. Final model results may differ when running
against the full datasets.
