import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np



def plot_eda(target_col: str, id_col: str, df: pd.DataFrame) -> None:
    """Create exploratory plots using column names.

     Args:
        target_col: The name of column to predict (String).
        id_col: The name of identifying column (String).
        df: The dataframe.

    Returns:
        nothing.
    """
    sns.countplot(x=target_col, data=df)
    plt.title(f'{target_col} Distribution')
    plt.show()
    for col in df.columns:
        if col not in [target_col, id_col]:

            if (df[col].nunique() > 20):

                n_bins = int(np.sqrt(len(df)))

                sns.histplot(df[col], bins=n_bins)
                plt.title(f"{col} Distribution")
                plt.xlabel(col)
                plt.show()

            else:
                sns.countplot(x=col, data=df)
                plt.title(f'{col} Distribution')
                plt.show()
                
                sns.countplot(data=df, x=col, hue=target_col, palette=['green', 'red'])
                plt.title(f'{col} colored by {target_col}')
                plt.xlabel(f'{col}')
                plt.ylabel('Count')
                plt.legend(title=f'{target_col}', labels=[f'Positive {target_col}', f'Negative {target_col}'])
                plt.show()
