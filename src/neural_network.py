from ucimlrepo import fetch_ucirepo 
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import math

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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

print("Cleaned dataset:", df.shape)
print(y.value_counts())


# data (as pandas dataframes) 
# X = dataset.data.features 
# y = dataset.data.targets 
# ids = dataset.data.ids  

# # basic MLP Classifier 
# mlp = MLPClassifier(hidden_layer_sizes=(100,), activation='relu', solver='adam', max_iter=200, random_state=42)
# mlp.fit(X, y)

# # Plot the training loss curve
# plt.plot(mlp.loss_curve_)
# plt.xlabel("Epoch")
# plt.ylabel("Training Loss")
# plt.title("Neural Network Training Loss")
# plt.show()