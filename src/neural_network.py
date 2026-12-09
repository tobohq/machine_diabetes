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
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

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


# hyperparameter configurations
architectures = [(32,), (64,), (64, 32)]
learning_rates = [0.001, 0.01]

configs = []

for architecture in architectures:
    for lr in learning_rates:
        configs.append({
            "hidden_layer_sizes": architecture,
            "activation": "relu",
            "solver": "adam",
            "learning_rate_init": lr,
            "max_iter": 100,
            "random_state": seed
        })

# train and evaluate each configuration
tuning_results = []
best_model = None
best_score = -1
best_config = None

for cfg in configs:
    print("\nTraining:", cfg, flush=True)

    mlp = MLPClassifier(**cfg)
    mlp.fit(X_train, y_train)

    val_predictions = mlp.predict(X_val)

    train_acc = mlp.score(X_train, y_train)
    val_acc = mlp.score(X_val, y_val)
    val_f1 = f1_score(y_val, val_predictions, average="macro")

    tuning_results.append({
        "architecture": cfg["hidden_layer_sizes"],
        "learning_rate": cfg["learning_rate_init"],
        "train_acc": train_acc,
        "val_acc": val_acc,
        "val_f1": val_f1
    })

    print(tuning_results[-1], flush=True)

    # select model with highest validation macro F1
    if val_f1 > best_score:
        best_score = val_f1
        best_model = mlp
        best_config = cfg

# display hyperparameter tuning results
tuning_table = pd.DataFrame(tuning_results)

print("\nHyperparameter Tuning Results:")
print(tuning_table.to_string(index=False))

print("\nBest Configuration:")
print(best_config)

# evaluating best model on held-out test data
assert best_model is not None

test_predictions = best_model.predict(X_test)

test_acc = accuracy_score(y_test, test_predictions)
test_f1 = f1_score(y_test, test_predictions, average="macro")

print("\nFinal Test Results:")
print("Accuracy:", test_acc)
print("Macro F1:", test_f1)

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))




