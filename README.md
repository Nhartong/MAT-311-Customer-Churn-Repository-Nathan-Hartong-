# Customer Churn Prediction Repository - Nathan Hartong

This repository is an example template that demonstrates how to structure a machine learning project for reproducibility. It includes a minimal end-to-end workflow for detecting credit card fraud using scikit‑learn.

This repository is my submission for the final project: predicting customer churn on a given dataset. It contains a process for creating predictions for a test dataset given a training dataset.

## Purpose

The layout of this project matches the required layout according to the assigment instructions. It is based off of the provided example repository. Special note: there is no notebooks folder. No notebooks were used in the creation of this project, as I thought that they would be redundent since we would need to use files anyway.

## Project layout

```
.
├── main.py                 # Entry point that runs the entire pipeline
├── requirements.txt        # Python dependencies
├── README.md
├── data/
│   ├── processed/              # Created after running the pipeline
│   |   |── clean_test.csv          # Created after running the pipeline
│   |   └── clean_train.csv         # Created after running the pipeline
│   ├── raw/
│   |   └── test.csv
|   |   └── train.csv
|   └── submissions/
│       └── clean_train.csv         # Created after running the pipeline
└── src/
    ├── data/
    │   ├── load_data.py
    │   ├── preprocess.py
    │   └── split_data.py
    ├── features/
    │   └── build_features.py
    ├── models/
    │   ├── dumb_model.py
    │   ├── knn_model.py
    │   ├── train_model.py
    │   └── tree_model.py
    ├── utils/
    │   └── helper_functions.py
    └── visualization/
        ├── eda.py
        └── performance.py
```

`main.py` imports the modules inside `src/` and executes them to reproduce the analysis and results. No Jupyter notebooks were used in the creation of this project.

## Running the project

Install the dependencies and run the pipeline. You should use the versions of the dependencies as specified by the requirements file:

```bash
conda create -n Customer_Churn --file requirements.txt
conda activate Customer_Churn
python main.py
```

This will load the dataset, perform feature engineering, train three distinct models, and produce visualizations related to the models.
The cleaned data will be written to `data/processed/` and all plots will be displayed interactively.
A submission file using the provided test data will be written to `data/submissions/` which is generated using the best model.
