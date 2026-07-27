import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, auc,
                             confusion_matrix)

pd.set_option("display.width", 120)
np.set_printoptions(suppress=True)

CSV_PATH = "Titanic-Dataset.csv"
TARGET   = "survived"
FEATURES = ["pclass", "sex", "sibsp", "parch", "embarked", "age", "fare"]
CAT_COLS = ["pclass", "sex", "sibsp", "parch", "embarked"]
NUM_COLS = ["age", "fare"]
CAT_IDX  = [FEATURES.index(c) for c in CAT_COLS]
NUM_IDX  = [FEATURES.index(c) for c in NUM_COLS]

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.titlesize": 10, "axes.grid": True, "grid.alpha": 0.3,
    "axes.axisbelow": True,
})
DIED, SURV = "#c0504d", "#4f81bd"


def load_raw():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH).rename(columns={
            "Survived": "survived", "Pclass": "pclass", "Sex": "sex",
            "Age": "age", "SibSp": "sibsp", "Parch": "parch",
            "Fare": "fare", "Embarked": "embarked"})
        source = f"Kaggle CSV ({CSV_PATH})"
    else:
        import seaborn as sns
        df = sns.load_dataset("titanic")
        source = "seaborn built-in copy (identical to Kaggle for these variables)"
    d = df[[TARGET] + FEATURES].copy()
    print(f"Data source: {source}")
    print(f"Loaded {d.shape[0]} passengers.\n")
    return d


def impute(train_df, *frames):
    age_median = train_df["age"].median()
    embarked_mode = train_df["embarked"].mode()[0]
    out = []
    for f in frames:
        f = f.copy()
        f["age"] = f["age"].fillna(age_median)
        f["embarked"] = f["embarked"].fillna(embarked_mode)
        out.append(f)
    return out if len(out) > 1 else out[0]


def to_matrix(df):
    return df[FEATURES].to_numpy(dtype=object)


def describe_dataset(d_raw):
    print("=" * 72)
    print("PART 1. UNDERSTANDING THE DATASET")
    print("=" * 72)
    print(f"Passengers: {d_raw.shape[0]}   Variables used: {len(FEATURES)}")
    print("Overall survival rate: %.3f   (died %.3f)\n"
          % (d_raw[TARGET].mean(), 1 - d_raw[TARGET].mean()))

    print("Missing values (raw, before imputation):")
    print(d_raw.isnull().sum().to_string(), "\n")

    print("Numeric summary (raw age, fare, sibsp, parch):")
    print(d_raw[["age", "fare", "sibsp", "parch"]].describe().round(2), "\n")

    d = impute(d_raw, d_raw)
    for col in ["pclass", "sex", "sibsp", "parch", "embarked"]:
        print(f"{col}: counts")
        print(d[col].value_counts().sort_index().to_string())
        print(f"survival rate by {col}:")
        print(d.groupby(col)[TARGET].mean().round(3).to_string(), "\n")


def conditional_tables(d_raw):
    print("=" * 72)
    print("PART 2. CONDITIONAL PROBABILITY TABLES  P(x_k | C)")
    print("=" * 72)
    d = impute(d_raw, d_raw)
    print("Class priors: P(survived=1)=%.3f   P(survived=0)=%.3f\n"
          % (d[TARGET].mean(), 1 - d[TARGET].mean()))

    for col in ["sex", "pclass", "sibsp"]:
        print(f"P({col} | class)   [columns: 0 = died, 1 = survived]")
        print(pd.crosstab(d[col], d[TARGET], normalize="columns").round(3), "\n")

    for col in ["age", "fare"]:
        print(f"{col} ~ N(mean, std) per class:")
        print(d.groupby(TARGET)[col].agg(["mean", "std"]).round(2), "\n")


class MixedNB:
    def __init__(self, cat_idx, num_idx, alpha=1.0):
        self.cat_idx, self.num_idx, self.alpha = cat_idx, num_idx, alpha

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n = len(y)

        self.K_ = {j: len(np.unique(X[:, j])) for j in self.cat_idx}
        self.log_prior_, self.cat_logp_, self.cat_def_, self.gauss_ = {}, {}, {}, {}

        for c in self.classes_:
            Xc = X[y == c]
            self.log_prior_[c] = np.log(len(Xc) / n)


            self.cat_logp_[c], self.cat_def_[c] = {}, {}
            for j in self.cat_idx:
                vals, counts = np.unique(Xc[:, j], return_counts=True)
                denom = len(Xc) + self.alpha * self.K_[j]
                self.cat_logp_[c][j] = {v: np.log((cnt + self.alpha) / denom)
                                        for v, cnt in zip(vals, counts)}
                self.cat_def_[c][j] = np.log(self.alpha / denom)


            Xn = Xc[:, self.num_idx].astype(float)
            self.gauss_[c] = (Xn.mean(axis=0), Xn.var(axis=0) + 1e-9)
        return self

    def _joint_log(self, X):
        out = np.zeros((len(X), len(self.classes_)))
        for ci, c in enumerate(self.classes_):
            lp = np.full(len(X), self.log_prior_[c], dtype=float)
            for j in self.cat_idx:
                table, default = self.cat_logp_[c][j], self.cat_def_[c][j]
                lp += np.array([table.get(v, default) for v in X[:, j]])
            mean, var = self.gauss_[c]
            Xn = X[:, self.num_idx].astype(float)
            lp += (-0.5 * np.log(2 * np.pi * var)
                   - 0.5 * (Xn - mean) ** 2 / var).sum(axis=1)
            out[:, ci] = lp
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log(X), axis=1)]

    def predict_proba(self, X):
        j = self._joint_log(X)
        j = j - j.max(axis=1, keepdims=True)
        e = np.exp(j)
        return e / e.sum(axis=1, keepdims=True)


def cross_validate(d_raw, k):
    y_all = d_raw[TARGET].values
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    acc, prec, rec, f1, aucs = [], [], [], [], []
    for tr, te in skf.split(d_raw, y_all):
        train_df, test_df = d_raw.iloc[tr], d_raw.iloc[te]
        train_df, test_df = impute(train_df, train_df, test_df)
        m = MixedNB(CAT_IDX, NUM_IDX, alpha=1.0).fit(
            to_matrix(train_df), train_df[TARGET].values)
        yte  = test_df[TARGET].values
        pred = m.predict(to_matrix(test_df))
        prob = m.predict_proba(to_matrix(test_df))[:, 1]
        acc.append(accuracy_score(yte, pred))
        prec.append(precision_score(yte, pred))
        rec.append(recall_score(yte, pred))
        f1.append(f1_score(yte, pred))
        aucs.append(roc_auc_score(yte, prob))
    return dict(acc=acc, prec=prec, rec=rec, f1=f1, auc=aucs)


def out_of_fold(d_raw, k=10):
    y = d_raw[TARGET].values
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    proba = np.zeros(len(y), dtype=float)
    pred  = np.zeros(len(y), dtype=int)
    for tr, te in skf.split(d_raw, y):
        train_df, test_df = d_raw.iloc[tr], d_raw.iloc[te]
        train_df, test_df = impute(train_df, train_df, test_df)
        m = MixedNB(CAT_IDX, NUM_IDX, alpha=1.0).fit(
            to_matrix(train_df), train_df[TARGET].values)
        proba[te] = m.predict_proba(to_matrix(test_df))[:, 1]
        pred[te]  = m.predict(to_matrix(test_df))
    return y, pred, proba


def evaluate(d_raw):
    print("=" * 72)
    print("PART 3. EVALUATION BY k-FOLD CROSS-VALIDATION")
    print("=" * 72)
    for k in [5, 10]:
        r = cross_validate(d_raw, k)
        print(f"\n--- Mixed Naive Bayes, k = {k} ---")
        print(f"Accuracy : {np.mean(r['acc']):.3f} +/- {np.std(r['acc']):.3f}")
        print(f"Precision: {np.mean(r['prec']):.3f}")
        print(f"Recall   : {np.mean(r['rec']):.3f}")
        print(f"F1       : {np.mean(r['f1']):.3f}")
        print(f"ROC-AUC  : {np.mean(r['auc']):.3f}   (mean over folds)")
        print(f"per-fold accuracy: {[round(a, 3) for a in r['acc']]}")

    y, pred, proba = out_of_fold(d_raw, k=10)
    cm = confusion_matrix(y, pred)
    print("\nConfusion matrix (10-fold pooled)  rows = true[0,1], cols = pred[0,1]:")
    print(cm)
    tn, fp, fn, tp = cm.ravel()
    print(f"  specificity (died recall)     = {tn / (tn + fp):.3f}")
    print(f"  sensitivity (survived recall) = {tp / (tp + fn):.3f}")
    print(f"\nMajority-class baseline = {max(y.mean(), 1 - y.mean()):.3f}")
    return y, pred, proba


def fig1_survival_rates(d):
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    specs = [("sex", "Sex"), ("pclass", "Ticket class"),
             ("embarked", "Port of embarkation"), ("sibsp", "SibSp (count)")]
    for ax, (col, label) in zip(axes, specs):
        rates = d.groupby(col)[TARGET].mean()
        counts = d[col].value_counts().sort_index()
        bars = ax.bar([str(i) for i in rates.index], rates.values,
                      color=SURV, edgecolor="white")
        for b, v, n in zip(bars, rates.values, counts.reindex(rates.index).values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}\nn={n}",
                    ha="center", va="bottom", fontsize=7)
        ax.axhline(d[TARGET].mean(), color="grey", ls="--", lw=1)
        ax.set_title(label); ax.set_ylim(0, 1.15)
        ax.set_ylabel("Survival rate" if col == "sex" else "")
    fig.suptitle("Survival rate by categorical variable "
                 "(dashed line = overall rate 0.384)", y=1.04)
    fig.tight_layout(); fig.savefig("fig1_survival_rates.png", bbox_inches="tight")
    plt.close(fig); print("saved fig1_survival_rates.png")


def fig2_distributions(d):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    ax = axes[0]
    for val, col, lab in [(0, DIED, "Died"), (1, SURV, "Survived")]:
        ax.hist(d.loc[d[TARGET] == val, "age"], bins=25, alpha=0.55,
                color=col, label=lab, density=True)
    for val, col in [(0, DIED), (1, SURV)]:
        s = d.loc[d[TARGET] == val, "age"]
        xs = np.linspace(0, 80, 200)
        ax.plot(xs, np.exp(-0.5 * ((xs - s.mean()) / s.std()) ** 2)
                / (s.std() * np.sqrt(2 * np.pi)), color=col, lw=2)
        ax.axvline(s.mean(), color=col, ls=":", lw=1.5)
    ax.set_title("age: the two class distributions almost overlap")
    ax.set_xlabel("age (years)"); ax.set_ylabel("density"); ax.legend()

    ax = axes[1]
    for val, col, lab in [(0, DIED, "Died"), (1, SURV, "Survived")]:
        ax.hist(d.loc[d[TARGET] == val, "fare"], bins=np.linspace(0, 300, 40),
                alpha=0.55, color=col, label=lab, density=True)
    for val, col in [(0, DIED), (1, SURV)]:
        ax.axvline(d.loc[d[TARGET] == val, "fare"].mean(), color=col, ls=":", lw=1.5)
    ax.set_title("fare: survivors paid clearly more")
    ax.set_xlabel("fare"); ax.set_ylabel("density"); ax.legend()

    fig.suptitle("Class-conditional distributions of the two Gaussian attributes", y=1.03)
    fig.tight_layout(); fig.savefig("fig2_distributions.png", bbox_inches="tight")
    plt.close(fig); print("saved fig2_distributions.png")


def fig3_roc(y, proba):
    fpr, tpr, _ = roc_curve(y, proba)
    a = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot(fpr, tpr, color=SURV, lw=2, label=f"Mixed Naive Bayes (AUC = {a:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="Random (AUC = 0.500)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (10-fold out-of-fold predictions)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig("fig3_roc_curve.png", bbox_inches="tight")
    plt.close(fig); print(f"saved fig3_roc_curve.png   (pooled AUC = {a:.3f})")


def fig4_confusion(y, pred):
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    labels = ["Died (0)", "Survived (1)"]
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (10-fold pooled)")
    vmax = cm.max()
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum() * 100:.1f}%)",
                    ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > vmax * 0.55 else "black")
    fig.tight_layout(); fig.savefig("fig4_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig); print("saved fig4_confusion_matrix.png")


def main():
    d_raw = load_raw()

    describe_dataset(d_raw)
    conditional_tables(d_raw)
    y, pred, proba = evaluate(d_raw)

    print("\n" + "=" * 72)
    print("PART 4. FIGURES")
    print("=" * 72)
    d = impute(d_raw, d_raw)
    fig1_survival_rates(d)
    fig2_distributions(d)
    fig3_roc(y, proba)
    fig4_confusion(y, pred)

    print("\nDone. All figures written to the current folder.")


if __name__ == "__main__":
    main()
