import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def load_data(file_path):

    # Load dataset
    df = pd.read_csv(file_path)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Remove duplicate rows
    df = df.drop_duplicates()

    return df


def prepare_data(df):

    # Columns
    target_column = "ReadmissionWithin_90Days"

    id_columns = [
        "PatientId",
        "EncounterId"
    ]


    # Separate target
    y = df[target_column].map({
        "Yes": 1,
        "No": 0
    })

    # Remove rows with invalid target
    valid_rows = y.notna()

    df = df.loc[valid_rows].copy()
    y = y.loc[valid_rows].astype(int)

    # Remove IDs and target from features
    X = df.drop(
        columns=id_columns + [target_column]
    )

    return X, y


def build_preprocessor(X):

    # Detect numerical columns
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # Detect categorical columns
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


file_path = r"C:\Users\amina\Downloads\Training_Data.csv"

df = load_data(file_path)

X, y = prepare_data(df)

print("Dataset shape:", df.shape)
print("Features shape:", X.shape)
print("Target shape:", y.shape)


print("Target distribution:")
print(y.value_counts())


print("Numerical columns:")
print(X.select_dtypes(include=np.number).columns.tolist())


print(r"\nCategorical columns:")
print(X.select_dtypes(include=["object", "category"]).columns.tolist())