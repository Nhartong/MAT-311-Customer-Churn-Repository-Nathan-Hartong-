import os
import pandas as pd
from .load_data import load_dataset


def clean_dataset(clean_file_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by substituting the mean (or mode if not a number) for any NA values. Outputs clean file to `data/processed/`.

    Args:
        clean_file_name: The name of the file that will be generated.
        df: The dataframe .

    Returns:
        pd.DataFrame of the clean dataset.
    """
    cleaned = df.copy()
    for col in cleaned.columns:
        if pd.api.types.is_numeric_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].fillna(cleaned[col].mean())
        else:
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode()[0])
    os.makedirs("data/processed", exist_ok=True)
    cleaned.to_csv(f'data/processed/{clean_file_name}', index=False)
    return cleaned



