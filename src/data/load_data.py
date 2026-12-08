import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load the dataset csv using the passed file path.

    Args:
        file_path: The path of the file to read. Must be a string. Should lead to a csv file.

    Returns:
        pd.DataFrame of the read csv.
    """
    return pd.read_csv(file_path)
