from ucimlrepo import fetch_ucirepo 
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
  
# fetch dataset and load
dataset = fetch_ucirepo(id=296)

# data (as pandas dataframes) 
X = dataset.data.features 
y = dataset.data.targets 
ids = dataset.data.ids  

# data exploration frame (don't use this for modeling)
df = pd.concat([ids, X, y], axis=1).replace("?", np.nan)

def explore(df):
    print("Shape:", df.shape)
    print("Unique patients:", df["patient_nbr"].nunique())
    print("\nTarget distribution:\n", df["readmitted"].value_counts(normalize=True).round(3))

    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    print("\n% missing:\n", miss[miss > 0].round(1))

    nun = df.nunique().sort_values()
    print("\nConstant / near-constant columns:\n", nun[nun <= 2])

    print("\nGender counts:\n", df["gender"].value_counts())
    print("\nDischarge to expired/hospice:",
          df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21]).sum())

    num_cols = ["time_in_hospital", "num_lab_procedures", "num_medications",
                "number_inpatient", "number_diagnoses"]
    print("\nNumeric summary:\n", df[num_cols].describe().round(2))
    print("\nReadmission by age:\n",
          pd.crosstab(df["age"], df["readmitted"], normalize="index").round(3))

    # check: are A1Cresult / max_glu_serum "not measured" rather than lost?
    orig = dataset.data.original
    print("\nA1Cresult values:\n", orig["A1Cresult"].value_counts(dropna=False))
    print("\nmax_glu_serum values:\n", orig["max_glu_serum"].value_counts(dropna=False))

    # Figure 1 
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))

    # (a) class distribution
    counts = df["readmitted"].value_counts().reindex(["NO", ">30", "<30"])
    bars = ax[0].bar(counts.index, counts.values, color="steelblue")
    for b, v in zip(bars, counts.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v, f"{v / len(df) * 100:.1f}%",
                   ha="center", va="bottom")
    ax[0].set_ylim(0, counts.max() * 1.12)         
    ax[0].set_title("(a) Readmission class distribution")
    ax[0].set_ylabel("Number of encounters")
    ax[0].set_xlabel("readmitted")

    # (b) missingness
    m = miss[miss > 0]
    bars = ax[1].barh(m.index, m.values, color="indianred")
    for b, v in zip(bars, m.values):
        label = "<0.1%" if v < 0.1 else f"{v:.1f}%"
        ax[1].text(v + 1, b.get_y() + b.get_height() / 2, label, va="center")
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, 120)                        
    ax[1].set_title("(b) Missing values by feature")
    ax[1].set_xlabel("% missing")

    plt.tight_layout()
    plt.savefig("fig1_exploration.png", dpi=200)


if __name__ == "__main__":
    explore(df)

# metadata 
print(dataset.metadata) 
  
# variable information 
print(dataset.variables) 