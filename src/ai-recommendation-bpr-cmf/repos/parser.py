from pathlib import Path

import pandas as pd


from ..services.service_parser import resolve_dataset_path, validate_eval_dataframe


def parse_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load MovieLens 1M evaluation CSV and validate required columns and values."""
    dataset_path = resolve_dataset_path("movielens_1m_eval.csv", custom_path=path)
    df = pd.read_csv(dataset_path)
    validate_eval_dataframe(df)
    return df
