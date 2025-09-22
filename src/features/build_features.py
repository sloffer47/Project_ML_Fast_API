"""Feature engineering pipeline.

- builds a ColumnTransformer for numeric + categorical
- imputes, encodes, scales
- saves transformer to disk
"""
import argparse
from pathlib import Path
import joblib
import logging
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def build_and_save_transformer(df: pd.DataFrame, target_col: str, out_path: str):
    # NOTE: In a real project, determine numerical/categorical programmatically or via config
    numeric_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()

    log.info(f"Numeric cols: {numeric_cols[:10]} ... Total: {len(numeric_cols)}")
    log.info(f"Categorical cols: {cat_cols[:10]} ... Total: {len(cat_cols)}")

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))

    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, numeric_cols),
        ('cat', categorical_pipeline, cat_cols),
    ], remainder='drop', verbose_feature_names_out=False)

    # fit
    log.info('Fitting preprocessor...')
    preprocessor.fit(df.drop(columns=[target_col]))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out_path)
    log.info(f'Saved transformer to {out_path}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='input CSV or parquet path')
    parser.add_argument('--target', default='Class', help='target column name (default: Class)')
    parser.add_argument('--out', required=True, help='where to save transformer .joblib')
    args = parser.parse_args()
    df = pd.read_csv(args.input) if args.input.endswith('.csv') else pd.read_parquet(args.input)
    build_and_save_transformer(df, args.target, args.out)

if __name__ == '__main__':
    main()
