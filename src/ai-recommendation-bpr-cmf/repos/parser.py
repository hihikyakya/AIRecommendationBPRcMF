from pathlib import Path

import numpy as np
import pandas as pd


def resolve_dataset_path(
    filename: str = "movielens_1m_eval.csv",
    custom_path: Path | str | None = None,
) -> Path:
    """Resolve dataset file path from an explicit path, project root, or CWD."""
    if custom_path is not None:
        path = Path(custom_path)
        if not path.exists():
            raise FileNotFoundError(f"데이터셋 파일을 찾을 수 없습니다: {path}")
        return path

    project_root = Path(__file__).resolve().parents[3]
    candidates = [
        project_root / "resources" / "dataset" / filename,
        Path.cwd() / "resources" / "dataset" / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"기본 경로에서 데이터셋 파일을 찾을 수 없습니다: {filename} (탐색 경로: {candidates})"
    )


def validate_eval_dataframe(df: pd.DataFrame) -> None:
    """Validate schema, split domain, nulls, and rating values of eval DataFrame."""
    required_cols = {"user_id", "movie_id", "rating", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"필수 컬럼이 누락되었습니다: {sorted(missing)}")
    if df.empty:
        raise ValueError("입력 데이터프레임이 비어 있습니다.")

    for col in ("user_id", "movie_id", "rating", "split"):
        if df[col].isna().any():
            raise ValueError(f"컬럼 '{col}'에 결측치(NaN)가 포함되어 있습니다.")

    invalid_splits = set(df["split"].unique()) - {"train", "test"}
    if invalid_splits:
        raise ValueError(f"허용되지 않는 split 값이 포함되어 있습니다: {sorted(invalid_splits)}")

    ratings = df["rating"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(ratings)) or np.any(ratings <= 0):
        raise ValueError("rating 컬럼은 0보다 큰 유한한 수치여야 합니다.")


def parse_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load MovieLens 1M evaluation CSV and validate required columns and values."""
    dataset_path = resolve_dataset_path("movielens_1m_eval.csv", custom_path=path)
    df = pd.read_csv(dataset_path)
    validate_eval_dataframe(df)
    return df
