from ucimlrepo import fetch_ucirepo 
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import math

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

import warnings
warnings.filterwarnings('ignore')

  
# fetch dataset and load
dataset = fetch_ucirepo(id=296)
df = dataset.data.original.copy() # getting the original dataset to see

# cleaning data
# replacing "?" with NaN for proper missing value handling
df.replace("?", np.nan, inplace=True)

# keep the first encounter for each patient
df = df.sort_values("encounter_id")
df = df.drop_duplicates(subset="patient_nbr")

# remove death and hospice discharges
df = df[~df["discharge_disposition_id"].isin(
    [11, 13, 14, 19, 20, 21]
)]

# remove unnecessary features
df = df.drop(columns=[
    "encounter_id",
    "patient_nbr",
    "weight",
    "payer_code",
    "examide",
    "citoglipton"
])

# separate features and target labels
X = df.drop(columns=["readmitted"])
y = df["readmitted"]

# print("Cleaned dataset:", df.shape)
# print(y.value_counts())

seed = 130
# convert categorical IDs to categorical values
category_ids = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id"
]

for col in category_ids:
    X[col] = X[col].astype(str)

# split data into 60% training, 20% validation, 20% testing
X_rem, X_test, y_rem, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=seed,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_rem, y_rem,
    test_size=0.25,
    random_state=seed,
    stratify=y_rem
)

# separate numerical and categorical features
num_cols = X_train.select_dtypes(include="number").columns
cat_cols = X_train.select_dtypes(exclude="number").columns

# handle missing numerical values and standardize
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# handle missing categorical values and encode
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Missing"
    )),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# combine preprocessing methods
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# fit preprocessing on training data only
X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
