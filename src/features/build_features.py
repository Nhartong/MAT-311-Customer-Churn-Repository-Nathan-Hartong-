"""Feature engineering"""

import pandas as pd


def find_features(id_col: str, min_cor, target_col, df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by substituting the mean (or mode if not a number) for any NA values. Outputs clean file to `data/processed/`.

    Args:
        id_col: The name of identifying column (String).
        min_cor: The minimum correlation value for a feature to be used (Should be between 1 and 0).
        target_col: The name of column to predict (String).
        df: The dataframe.

    Returns:
        list of the features to use.
    """
    corrs = df.corr(numeric_only=True)[target_col]
    feat_lst = []
    for col, cor in corrs.items():
        if col != id_col:
            if (abs(cor) > min_cor) and (cor<1):
                feat_lst.append(col)
    return feat_lst

