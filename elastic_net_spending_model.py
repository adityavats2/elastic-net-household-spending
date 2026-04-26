#!/usr/bin/env python3
"""
Elastic Net Household Spending Model

This script implements the Part 2A Elastic Net regression analysis for modeling
the proportion of household income spent on personal insurance and retirement.
"""

import argparse
import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib_cache"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(os.getcwd(), ".cache"))

import pandas as pd
import numpy as np
import gc
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from tqdm import tqdm
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style('darkgrid')


def validate_data_files(household_path: str, demostats_path: str) -> None:
    """Ensure required input files exist before starting the pipeline."""
    missing_paths = [
        path for path in [household_path, demostats_path]
        if not os.path.exists(path)
    ]

    if missing_paths:
        missing = ", ".join(missing_paths)
        raise FileNotFoundError(
            f"Missing required data file(s): {missing}. "
            "Run `python setup.py` to download the datasets."
        )


def load_and_merge_data(household_path: str, demostats_path: str,
                        max_rows: int = None):
    """
    Load CSV files and merge on 'CODE' column.

    Uses Pandas for quick/demo runs with max_rows, and Dask for full runs.

    Args:
        household_path: Path to HouseholdSpend.csv
        demostats_path: Path to DemoStats.csv
        max_rows: Optional row limit for quick local execution

    Returns:
        Merged DataFrame
    """
    print("Loading data files...")

    if max_rows:
        print(f"Quick mode enabled: reading up to {max_rows:,} rows from each file")
        df_household = pd.read_csv(household_path, nrows=max_rows)
        df_demostats = pd.read_csv(demostats_path, nrows=max_rows)
    else:
        import dask.dataframe as dd

        df_household = dd.read_csv(household_path, assume_missing=True)
        df_demostats = dd.read_csv(demostats_path, assume_missing=True)

    print("Merging datasets...")
    df_merged = df_household.merge(df_demostats, on='CODE', how='inner')

    nrows = get_row_count(df_merged)
    ncols = len(df_merged.columns)
    print(f"Merged DataFrame shape: ({nrows:,}, {ncols})")

    return df_merged


def get_row_count(df) -> int:
    """Return row count for either Pandas or Dask DataFrames."""
    if df.__class__.__module__.startswith("dask."):
        return int(df.index.size.compute())
    return len(df)


def clean_data(df):
    """
    Perform initial data cleaning: drop unnecessary columns and missing values.

    Args:
        df: Input DataFrame

    Returns:
        Cleaned DataFrame
    """
    print("Cleaning data...")
    # Drop non-informative columns
    df = df.drop(columns=['CODE', 'GEO'], errors='ignore')

    # Drop rows with any missing values
    df = df.dropna()

    print(f"Shape after cleaning: ({get_row_count(df):,}, {len(df.columns)})")
    return df


def sample_data(df, frac: float = 0.1, random_state: int = 42) -> pd.DataFrame:
    """
    Sample the data and convert to Pandas DataFrame.

    Args:
        df: Input Dask DataFrame
        frac: Sampling fraction
        random_state: Random seed for reproducibility

    Returns:
        Sampled Pandas DataFrame
    """
    if df.__class__.__module__.startswith("dask."):
        print(f"Sampling {frac*100:.1f}% of data...")
        df_sample = df.sample(frac=frac, random_state=random_state).compute()
    else:
        print("Using quick-mode data without additional sampling...")
        df_sample = df.copy()

    print(f"Shape after sampling: {df_sample.shape}")
    return df_sample


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle outliers by clipping numeric columns to 1st and 99th percentiles.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with outliers clipped
    """
    print("Handling outliers via clipping...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df_clipped = df.copy()

    for col in numeric_cols:
        lower_bound = df_clipped[col].quantile(0.01)
        upper_bound = df_clipped[col].quantile(0.99)
        df_clipped[col] = df_clipped[col].clip(lower=lower_bound, upper=upper_bound)

    print(f"Shape after outlier handling: {df_clipped.shape}")
    return df_clipped


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows from DataFrame.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame without duplicates
    """
    print("Removing duplicate rows...")
    df_clean = df.drop_duplicates()
    print(f"Shape after removing duplicates: {df_clean.shape}")
    return df_clean


def remove_highly_correlated_features(df: pd.DataFrame, threshold: float = 0.9, exclude_cols: list = None) -> pd.DataFrame:
    """
    Remove highly correlated features to reduce multicollinearity.
    Excludes specified columns from being dropped.

    Args:
        df: Input DataFrame
        threshold: Correlation threshold
        exclude_cols: List of column names to exclude from dropping

    Returns:
        DataFrame with correlated features removed
    """
    if exclude_cols is None:
        exclude_cols = []

    print("Removing highly correlated features...")

    # Get numeric columns, excluding the ones we want to keep
    numeric_cols = [col for col in df.select_dtypes(include=[np.number]).columns
                   if col not in exclude_cols]

    if not numeric_cols:
        print("No numeric columns available for correlation analysis")
        return df

    corr_matrix = df[numeric_cols].corr().abs()

    # Get upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    # Find columns to drop
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    if to_drop:
        df_reduced = df.drop(columns=to_drop)
        print(f"Dropped {len(to_drop)} highly correlated features")
    else:
        df_reduced = df
        print("No highly correlated features found")

    print(f"Shape after correlation filtering: {df_reduced.shape}")
    return df_reduced


def prepare_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create target variable: proportion of income spent on insurance + retirement.

    Args:
        df: Cleaned DataFrame

    Returns:
        DataFrame with target variable
    """
    print("Preparing target variable...")

    # Validate required columns exist
    required_cols = ['HSEP001S', 'HSHNIAGG']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame")

    # Create target: insurance + pension spend / total income
    df_model = df.copy()
    df_model['target'] = df_model['HSEP001S'] / df_model['HSHNIAGG']

    # Clean invalid values
    df_model = df_model.replace([np.inf, -np.inf], np.nan)
    df_model = df_model.dropna(subset=['target'])

    print(f"Target variable created. Final shape: {df_model.shape}")
    return df_model


def prepare_features_and_split(df: pd.DataFrame, test_size: float = 0.3, random_state: int = 42):
    """
    Prepare feature matrix, split data, and standardize features.

    Args:
        df: DataFrame with target variable
        test_size: Test set proportion
        random_state: Random seed

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler)
    """
    print("Preparing features and splitting data...")

    # Define features (drop target and leakage variables)
    leakage_cols = ['target', 'HSEP001S', 'HSHNIAGG', 'GEO_x', 'GEO_y']
    X = df.drop(columns=leakage_cols, errors='ignore')
    y = df['target']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    feature_names = X.columns.tolist()

    print("Feature preparation complete:")
    print(f"  Training set: {X_train_scaled.shape}")
    print(f"  Test set: {X_test_scaled.shape}")

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler


def train_elastic_net(X_train: np.ndarray, y_train: pd.Series):
    """
    Train Elastic Net model with hyperparameter tuning.

    Args:
        X_train: Scaled training features
        y_train: Training target

    Returns:
        Tuple of (best trained model, best parameters, best CV R²)
    """
    print("Training Elastic Net model...")

    # Define model
    elastic_net = ElasticNet(max_iter=10000)

    # Parameter grid
    param_grid = {
        'alpha': [0.01, 0.1, 1, 10],
        'l1_ratio': [0.1, 0.5, 0.9]
    }

    # Grid search with 5-fold CV
    grid_search = GridSearchCV(
        estimator=elastic_net,
        param_grid=param_grid,
        cv=5,
        scoring='r2'
    )

    grid_search.fit(X_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validated R²: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_


def compute_bootstrap_ci(model: ElasticNet, X_test: np.ndarray, y_test: np.ndarray,
                        n_iterations: int = 1000) -> tuple:
    """
    Compute 95% confidence interval for R² using bootstrap resampling.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        n_iterations: Number of bootstrap iterations

    Returns:
        Tuple of (ci_lower, ci_upper)
    """
    print("Computing bootstrap confidence interval...")

    # Convert to numpy for faster indexing
    X_np = np.array(X_test)
    y_np = np.array(y_test)

    r2_scores = []

    for _ in tqdm(range(n_iterations), desc="Bootstrap iterations"):
        # Resample with replacement
        indices = np.random.randint(0, len(y_np), size=len(y_np))
        X_sample = X_np[indices]
        y_sample = y_np[indices]

        # Predict and score
        y_pred = model.predict(X_sample)
        r2 = r2_score(y_sample, y_pred)
        r2_scores.append(r2)

    # Compute 95% CI
    ci_lower = np.percentile(r2_scores, 2.5)
    ci_upper = np.percentile(r2_scores, 97.5)

    print(f"95% Bootstrap CI for R²: [{ci_lower:.4f}, {ci_upper:.4f}]")

    return ci_lower, ci_upper


def evaluate_model(model: ElasticNet, X_test: np.ndarray, y_test: pd.Series) -> dict:
    """Compute model performance metrics on the held-out test set."""
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)

    return {
        "r2": r2_score(y_test, y_pred),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "predictions": y_pred,
    }


def get_top_coefficients(model: ElasticNet, feature_names: list,
                         n_features: int = 5) -> pd.DataFrame:
    """Return the largest Elastic Net coefficients by absolute magnitude."""
    coefficients = pd.Series(model.coef_, index=feature_names)
    top_feature_names = coefficients.abs().sort_values(ascending=False).head(n_features).index

    return pd.DataFrame({
        "feature": top_feature_names,
        "coefficient": coefficients.loc[top_feature_names].values,
        "absolute_coefficient": coefficients.loc[top_feature_names].abs().values,
        "direction": [
            "increases target" if value > 0 else "decreases target"
            for value in coefficients.loc[top_feature_names].values
        ],
    })


def plot_predictions(y_test: pd.Series, y_pred: np.ndarray,
                     output_path: str = None, show_plot: bool = False):
    """
    Create scatter plot of actual vs predicted values.

    Args:
        y_test: Test target
        y_pred: Model predictions
        output_path: Optional file path for saved plot
        show_plot: Whether to display the plot interactively
    """
    print("Generating prediction plot...")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.5)
    plt.xlabel("Actual Proportion of Income Spent")
    plt.ylabel("Predicted Proportion")
    plt.title("Elastic Net: Actual vs Predicted")
    plt.grid(True)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Prediction plot saved to: {output_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()


def print_final_summary(mode: str, rows_used: int, feature_count: int,
                        train_rows: int, test_rows: int, best_params: dict,
                        best_cv_score: float, metrics: dict, ci_lower: float,
                        ci_upper: float, top_coefficients: pd.DataFrame,
                        plot_path: str) -> None:
    """Print a concise terminal summary suitable for local runs and demos."""
    print("\n" + "=" * 72)
    print("ELASTIC NET HOUSEHOLD SPENDING MODEL SUMMARY")
    print("=" * 72)
    print(f"Run mode: {mode}")
    print(f"Rows used after preprocessing: {rows_used:,}")
    print(f"Features used: {feature_count:,}")
    print(f"Training rows: {train_rows:,}")
    print(f"Test rows: {test_rows:,}")
    print("\nBest Elastic Net parameters:")
    print(f"  alpha: {best_params['alpha']}")
    print(f"  l1_ratio: {best_params['l1_ratio']}")
    print(f"  Best CV R²: {best_cv_score:.4f}")
    print("\nTest performance:")
    print(f"  R²: {metrics['r2']:.4f}")
    print(f"  MSE: {metrics['mse']:.8f}")
    print(f"  RMSE: {metrics['rmse']:.6f}")
    print(f"  95% bootstrap R² CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    print("\nTop 5 coefficient features:")

    for idx, row in enumerate(top_coefficients.itertuples(index=False), start=1):
        print(
            f"  {idx}. {row.feature}: {row.coefficient:+.6f} "
            f"({row.direction})"
        )

    print(f"\nSaved plot: {plot_path}")
    print("=" * 72)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train an Elastic Net model for household spending burden."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "full"],
        default="quick",
        help="quick reads a limited number of rows; full uses Dask over full CSVs.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=5000,
        help="Rows to read from each CSV in quick mode.",
    )
    parser.add_argument(
        "--use-sample-data",
        action="store_true",
        help="Use versioned sample CSVs from data/sample/ for a lightweight demo run.",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=0.1,
        help="Sampling fraction used in full mode.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=None,
        help="Bootstrap iterations. Defaults to 100 in quick mode and 1000 in full mode.",
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Display the actual-vs-predicted plot interactively.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for generated plots and outputs.",
    )

    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    bootstrap_iterations = (
        args.bootstrap_iterations
        if args.bootstrap_iterations is not None
        else 100 if args.mode == "quick" else 1000
    )
    max_rows = args.max_rows if args.mode == "quick" else None
    sample_frac = 1.0 if args.mode == "quick" else args.sample_frac

    print("=" * 60)
    print("ELASTIC NET HOUSEHOLD SPENDING MODEL")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Bootstrap iterations: {bootstrap_iterations:,}")

    # File paths
    if args.use_sample_data:
        household_path = 'data/sample/HouseholdSpend_sample.csv'
        demostats_path = 'data/sample/DemoStats_sample.csv'
    else:
        household_path = 'data/HouseholdSpend.csv'
        demostats_path = 'data/DemoStats.csv'

    print(f"Household data: {household_path}")
    print(f"Demographic data: {demostats_path}")

    try:
        validate_data_files(household_path, demostats_path)

        # Step 1: Load and merge data
        df_merged = load_and_merge_data(
            household_path,
            demostats_path,
            max_rows=max_rows,
        )

        # Step 2: Initial cleaning
        df_cleaned = clean_data(df_merged)

        # Step 3: Sampling
        df_sample = sample_data(df_cleaned, frac=sample_frac)

        # Memory cleanup after Dask operations
        del df_merged
        gc.collect()

        # Step 4: Outlier handling
        df_clipped = handle_outliers(df_sample)

        # Step 5: Remove duplicates
        df_no_duplicates = remove_duplicates(df_clipped)

        # Step 6: Remove correlated features (exclude target-related columns)
        required_cols = ['HSEP001S', 'HSHNIAGG']
        df_final = remove_highly_correlated_features(df_no_duplicates, exclude_cols=required_cols)

        # Step 7: Prepare target
        df_model = prepare_target_variable(df_final)

        # Step 8: Feature preparation and splitting
        X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler = \
            prepare_features_and_split(df_model)

        # Step 9: Train model
        best_model, best_params, best_cv_score = train_elastic_net(X_train_scaled, y_train)

        # Step 10: Evaluate model
        metrics = evaluate_model(best_model, X_test_scaled, y_test)

        # Step 11: Bootstrap confidence interval
        ci_lower, ci_upper = compute_bootstrap_ci(
            best_model,
            X_test_scaled,
            y_test,
            n_iterations=bootstrap_iterations,
        )

        # Step 12: Coefficient interpretation
        top_coefficients = get_top_coefficients(best_model, feature_names)

        # Step 13: Generate plot
        plot_path = os.path.join(args.output_dir, "actual_vs_predicted.png")
        plot_predictions(
            y_test,
            metrics["predictions"],
            output_path=plot_path,
            show_plot=args.show_plot,
        )

        # Step 14: Print summary
        print_final_summary(
            mode=args.mode,
            rows_used=len(df_model),
            feature_count=len(feature_names),
            train_rows=len(y_train),
            test_rows=len(y_test),
            best_params=best_params,
            best_cv_score=best_cv_score,
            metrics=metrics,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            top_coefficients=top_coefficients,
            plot_path=plot_path,
        )

    except Exception as e:
        print(f"Error during execution: {e}")
        raise


if __name__ == "__main__":
    main()
