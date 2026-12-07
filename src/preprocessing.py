import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.model_selection import train_test_split


# Numerical columns
NUM = [
    "vehicle_age_years",
    "kilometers_driven",
    "engine_cc"
]

# Categorical columns
CAT = [
    "owner_type",
    "fuel_type",
    "transmission",
    "service_history"
]

FEATURES = NUM + CAT

LABELS = ["budget", "mid_range", "premium"]


# Load dataset
def load_data(path="data/set1_used_car_price.csv"):

    df = pd.read_csv(path)

    df = df.drop_duplicates()

    df = df.dropna(subset=["price_band"])

    return df


# Separate features and target
def preprocess_data(df):

    X = df[FEATURES]

    y = df["price_band"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


# Create preprocessing pipeline
def make_preprocessor():

    numerical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "impute",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encode",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, NUM),
        ("cat", categorical_pipeline, CAT)
    ])

    return preprocessor