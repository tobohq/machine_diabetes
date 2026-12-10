from ucimlrepo import fetch_ucirepo 
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import ConfusionMatrixDisplay

import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import math


def clean_data(df):
    df = df.copy()
    df.replace("?", np.nan, inplace=True)

    # keep first encounter per patient
    df.sort_values("encounter_id", inplace=True)
    df.drop_duplicates(subset="patient_nbr", inplace=True)

    # remove death and hospice discharges
    df = df[~df["discharge_disposition_id"].isin(
        [11, 13, 14, 19, 20, 21]
    )]

    # remove unnecessary features
    df = df.drop(columns=[
        "encounter_id",
        "patient_nbr",
        "weight",       # too many missing values
        "payer_code",   # too many missing values
        "examide",      # no variation
        "citoglipton"   # no variation
    ])

    # separate features and target labels
    X = df.drop(columns=["readmitted"])
    y = df["readmitted"]

    return X, y


def split_data(X, y, seed=130):
    X = X.copy()
    # convert categorical IDs to categorical values
    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        X[col] = X[col].astype(str)

    # split into 60% training, 20% validation, 20% testing
    X_rem, X_test, y_rem, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_rem, y_rem, test_size=0.25, random_state=seed, stratify=y_rem) # 0.25 x 0.8 = 0.2

    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_data(X_train, X_val, X_test):
    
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
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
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

    return X_train, X_val, X_test


def create_configs(seed):
    architectures = [(8,), (16,), (32,), (64,), (128,), (16, 8), (32, 16), (32, 16, 8)]
    alphas = [0.001, 0.01, 0.1, 1.0]
    activation_functions = ["relu", "tanh", "logistic"]

    configs = []

    for architecture in architectures:
        for alpha in alphas:
            for activation in activation_functions:
                configs.append({
                    "hidden_layer_sizes": architecture,
                    "activation": activation,
                    "solver": "adam",
                    "learning_rate_init": 0.001,
                    "alpha": alpha,
                    "early_stopping": True,
                    "validation_fraction": 0.1,
                    "n_iter_no_change": 10,
                    "max_iter": 100,
                    "random_state": seed
                })
    return configs


def evaluate_baseline(y_train, y_val):
    majority_class = y_train.mode()[0]

    baseline_predictions = np.full(len(y_val), majority_class)

    print("Baseline Validation Accuracy:", accuracy_score(y_val, baseline_predictions))
    print("Baseline Validation Macro F1:", f1_score(y_val, baseline_predictions, average="macro"))


def train_models(configs, X_train, y_train, X_val, y_val):
    tuning_results = []

    best_model = None
    best_score = -1
    best_config = None

    for cfg in configs:
        print("\nTraining:", cfg, flush=True)

        # initialize and train model
        mlp = MLPClassifier(**cfg)
        mlp.fit(X_train, y_train)

        # evaluate model
        val_predictions = mlp.predict(X_val)

        train_acc = mlp.score(X_train, y_train)
        val_acc = mlp.score(X_val, y_val)
        val_f1 = f1_score(y_val, val_predictions, average="macro")

        # store experimental results
        tuning_results.append({
            "architecture": cfg["hidden_layer_sizes"],
            "activation": cfg["activation"],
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

    tuning_table = pd.DataFrame(tuning_results)

    print("\nHyperparameter Tuning Results:")
    print(tuning_table.to_string(index=False))

    print("\nBest Configuration:")
    print(best_config)

    return best_model, best_config, tuning_table 


def evaluate_model(best_model, X_test, y_test, label_encoder):
    assert best_model is not None

    test_predictions = best_model.predict(X_test)

    test_acc = accuracy_score(y_test, test_predictions)
    test_f1 = f1_score(
        y_test, test_predictions, average="macro"
    )

    print("\nFinal Test Results:")
    print("Accuracy:", test_acc)
    print("Macro F1:", test_f1)

    print("\nClassification Report:")
    print(classification_report(y_test, test_predictions, labels=label_encoder.transform(label_encoder.classes_), target_names=label_encoder.classes_, zero_division=0))

    return test_acc, test_f1


def plot_training_loss(best_model):
    epochs = range(1, len(best_model.loss_curve_) + 1)
    
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, best_model.loss_curve_)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Feedforward Neural Network Training Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("../neural_network/ffnn_training_loss.png", dpi=300)
    plt.close()


def plot_hyperparameter_comparison(tuning_table):
    x = np.arange(1, len(tuning_table) + 1)

    plt.figure(figsize=(14, 6))

    plt.plot(x, tuning_table["train_acc"],
             label="Training Accuracy")

    plt.plot(x, tuning_table["val_acc"],
             label="Validation Accuracy")

    plt.plot(x, tuning_table["val_f1"],
             label="Validation Macro F1")

    # highlight best configuration
    best_idx = tuning_table["val_f1"].to_numpy().argmax()

    plt.axvline(x=best_idx + 1, linestyle="--",
                color="gray", label="Best Configuration")

    plt.xticks(np.arange(1, len(tuning_table) + 1, 5))

    plt.xlabel("Hyperparameter Configuration Number")
    plt.ylabel("Score")
    plt.title("Feedforward Neural Network Performance")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        "../neural_network/ffnn_hyperparameter_comparison.png",
        dpi=300
    )
    plt.close()


def plot_confusion_matrix(model, X, y, label_encoder, dataset_name):
    predictions = model.predict(X)

    cm = confusion_matrix(
        y, predictions,
        labels=np.arange(len(label_encoder.classes_))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_encoder.classes_
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(ax=ax, cmap="viridis")
    plt.title(f"FFNN {dataset_name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        f"../neural_network/ffnn_{dataset_name.lower()}_conf_matrix.png",
        dpi=300
    )
    plt.close()
    

def plot_macro_f1(tuning_table):
    plt.figure(figsize=(12, 6))

    for alpha in tuning_table["alpha"].unique():
        results = tuning_table[tuning_table["alpha"] == alpha]

        plt.plot(
            results["architecture"].astype(str),
            results["val_f1"],
            marker="o",
            label=f"Alpha = {alpha}"
        )

    plt.xlabel("Hidden Layer Architecture")
    plt.ylabel("Validation Macro F1")
    plt.title("Effect of Architecture and Regularization on Macro F1")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "../neural_network/ffnn_macro_f1_comparison.png",
        dpi=300
    )
    plt.close()
    
 
   
def save_results(tuning_table):
    tuning_table.to_csv("../neural_network/ffnn_tuning_results.csv", index=False)

if __name__ == "__main__":
    # fetch & clean dataset, train & evaluate model, and save results
    tuning_table = pd.read_csv(
        "../neural_network/ffnn_tuning_results.csv"
    )

    plot_hyperparameter_comparison(tuning_table)
    # dataset = fetch_ucirepo(id=296)
    
    # assert dataset.data is not None
    # df = dataset.data.original
    
    # X, y = clean_data(df)
    # label_encoder = LabelEncoder()
    # y = pd.Series(np.asarray(label_encoder.fit_transform(y)), index=y.index)

    # # train, validate, and test the model
    # X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    # X_train, X_val, X_test = preprocess_data(X_train, X_val, X_test)
    # evaluate_baseline(y_train, y_val)
    # configs = create_configs(seed=130)
    # best_model, best_config, tuning_table = train_models(configs, X_train, y_train, X_val, y_val)
    # test_acc, test_f1 = evaluate_model(best_model, X_test, y_test, label_encoder)
    
    # # plot training loss and hyperparameter comparison, and save results
    # plot_training_loss(best_model)
    # plot_hyperparameter_comparison(tuning_table)
    # plot_confusion_matrix(best_model, X_test, y_test, label_encoder, dataset_name="Test")
    # plot_confusion_matrix(best_model, X_val, y_val, label_encoder, dataset_name="Validation")
    # plot_macro_f1(tuning_table)
    # save_results(tuning_table)