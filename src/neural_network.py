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
architectures = [(8,), (16,), (32,)]
alphas = [0.01, 0.1, 1.0]

configs = []

for architecture in architectures:
    for alpha in alphas:
        configs.append({
            "hidden_layer_sizes": architecture,
            "activation": "relu",
            "solver": "adam",
            "learning_rate_init": 0.001,
            "alpha": alpha,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 10,
            "max_iter": 100,
            "random_state": seed
        })

# majority class baseline
majority_class = y_train.mode()[0]

baseline_predictions = np.full(
    len(y_val), majority_class
)

print("Baseline Validation Accuracy:",
      accuracy_score(y_val, baseline_predictions))

print("Baseline Validation Macro F1:",
      f1_score(y_val, baseline_predictions, average="macro"))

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
        "val_f1": val_f1,
        "alpha": cfg["alpha"] 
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

# plot training loss of best model
plt.figure(figsize=(8, 5))

epochs = range(1, len(best_model.loss_curve_) + 1)

plt.plot(epochs, best_model.loss_curve_)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Feedforward Neural Network Training Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ffnn_training_loss.png", dpi=300)
plt.close()

# compare hyperparameter configurations
labels = [
    f"{r['architecture']}\nAlpha={r['alpha']}"
    for r in tuning_results
]

x = np.arange(len(labels))

plt.figure(figsize=(10, 5))

plt.plot(
    x, tuning_table["train_acc"],
    marker="o", label="Training Accuracy"
)

plt.plot(
    x, tuning_table["val_acc"],
    marker="o", label="Validation Accuracy"
)

plt.plot(
    x, tuning_table["val_f1"],
    marker="o", label="Validation Macro F1"
)

plt.xticks(x, labels)
plt.xlabel("Hyperparameter Configuration")
plt.ylabel("Score")
plt.title("Feedforward Neural Network Performance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("ffnn_hyperparameter_comparison.png", dpi=300)
plt.close()

# save experimental results
tuning_table.to_csv("ffnn_tuning_results.csv", index=False)




