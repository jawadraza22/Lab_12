"""Run once from the project folder to train, compare and save the two pipelines."""
from contextlib import redirect_stdout
from io import StringIO

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from features import (CUTOFF, FEATURES, LABELS, LIMITS, MODEL_FILE, ROOT, UNITS,
                      slot_interactions, time_slot)

SEED = 42
# A missed busy hour costs more than a needless stock check.
# Select on validation recall, breaking exact ties with precision.
WEIGHTS = {0: 1, 1: 2}


def prepare_data():
    df = pd.read_csv(ROOT / "data" / "hour.csv")
    print("RAW DATA")
    df.info()
    print("\nMissing values by column\n", df.isna().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Rows before cleaning:", len(df))

    # A row offset is unsafe because some hours are absent from the CSV.
    df.index = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_index()
    if not df.index.is_unique:
        raise ValueError("More than one observation for a date and hour.")
    if not df["cnt"].eq(df["casual"] + df["registered"]).all():
        raise ValueError("Rental components do not match cnt.")

    data = df[["hr", "workingday", "cnt"]].rename(
        columns={"hr": "hour", "workingday": "workday"})
    # Shift the timestamps forward. Pandas aligns each past total with its forecast hour.
    data["last_hour"] = df["cnt"].shift(freq="1h")
    data["last_week"] = df["cnt"].shift(freq="7D")
    print("Missing prior hour:", data.last_hour.isna().sum())
    print("Missing prior week:", data.last_week.isna().sum())
    print("Missing both:", data[["last_hour", "last_week"]].isna().all(axis=1).sum())
    data = data.dropna().astype(int)
    data["alert"] = (data["cnt"] >= CUTOFF).astype(int)
    print("Rows after cleaning:", len(data))
    print("Rows removed:", len(df) - len(data))
    return data


def plot_training_hours(means):
    """Save just the training profile, keeping validation and test out of exploration."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4.2), layout="constrained")
    ax = fig.subplots()
    for code, name, colour, marker in [(1, "Workday", "#006759", "o"),
                                       (0, "Weekend / holiday", "#B1521F", "s")]:
        ax.plot(means.index, means[code], label=name, color=colour,
                marker=marker, markersize=4, linewidth=2.3)
    ax.axhline(CUTOFF, color="#677D8C", linestyle="--", label="Alert threshold", linewidth=1.2)
    ax.set(xlim=(-0.3, 23.3), ylim=(0, 470), ylabel="Mean rentals per hour",
           xlabel="Start of the hour (Washington, DC local time)")
    ax.set_xticks(list(range(0, 23, 2)) + [23])
    ax.set_title("Hourly demand by day type", loc="left", color="#123447",
                 fontweight="bold", fontsize=16, pad=16)
    ax.legend(ncol=3, loc="upper right", frameon=False, bbox_to_anchor=(1, 1.16))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7E9")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors="#3D5662")
    fig.savefig(ROOT / "results" / "hourly-demand.png", dpi=150)


def split_data(data):
    # Reserve the latest 20% before looking at training patterns or fitting anything.
    i, j = 6 * len(data) // 10, 8 * len(data) // 10
    train, valid, test = data.iloc[:i], data.iloc[i:j], data.iloc[j:]
    assert train.index.max() < valid.index.min() <= valid.index.max() < test.index.min()
    print("\nCHRONOLOGICAL PARTITIONS")
    for name, part in [("Training", train), ("Validation", valid), ("Test", test)]:
        counts = part["alert"].value_counts().sort_index()
        assert list(counts.index) == [0, 1]
        print(name, len(part), part.index.min(), "to", part.index.max(),
              "| class 0:", counts[0], "| class 1:", counts[1])

    print("\nTRAINING ONLY: hourly means by day type (0 = off, 1 = workday)")
    means = train.groupby(["hour", "workday"])["cnt"].mean().unstack()
    print(means.round(2))
    plot_training_hours(means)
    print("\nTraining correlations with cnt")
    print(train[["last_hour", "last_week"]].corrwith(train["cnt"]).round(3))
    print("Training input ranges\n", train[FEATURES].agg(["min", "max"]))
    return train, valid, test


def preprocess(scale=False):
    # Construct a fresh transformer for each pipeline. No fitted objects are shared.
    calendar = Pipeline([
        ("slot", FunctionTransformer(time_slot)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("time", calendar, ["hour", "workday"]),
        ("counts", StandardScaler() if scale else "passthrough", ["last_hour", "last_week"]),
    ])


def fit_regression(train, valid):
    # Each slot has a base level and two slopes. Non-negative coefficients
    # and non-negative inputs keep the rental estimate physically meaningful.
    model = Pipeline([
        ("prepare", preprocess()),
        ("interactions", FunctionTransformer(slot_interactions)),
        ("model", LinearRegression(fit_intercept=False, positive=True)),
    ])
    model.fit(train[FEATURES], train["cnt"])
    median = train["cnt"].median()
    baseline = mean_absolute_error(valid["cnt"], [median] * len(valid))
    mae = mean_absolute_error(valid["cnt"], model.predict(valid[FEATURES]))
    print("\nVALIDATION MAE (rentals/hour)")
    print(f"Training median ({median:g}): {baseline:.6f}")
    print(f"Linear Regression: {mae:.6f}")
    return model


def select_classifier(train, valid):
    candidates = {
        "Logistic Regression": LogisticRegression(
            C=1, max_iter=1500, class_weight=WEIGHTS, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=10, class_weight=WEIGHTS, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=14, min_samples_leaf=4, max_features="sqrt",
            class_weight=WEIGHTS, random_state=SEED, n_jobs=1),
        "SVM": SVC(kernel="rbf", C=1, gamma="scale", class_weight=WEIGHTS),
    }
    print("\nVALIDATION | primary = recall | tie-break = precision")
    scores, fitted = {}, {}
    for name, estimator in candidates.items():
        scale = name in ("Logistic Regression", "SVM")
        pipe = Pipeline([("prepare", preprocess(scale)), ("model", estimator)])
        pipe.fit(train[FEATURES], train["alert"])
        predicted = pipe.predict(valid[FEATURES])
        recall = recall_score(valid["alert"], predicted, zero_division=0)
        precision = precision_score(valid["alert"], predicted, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(valid["alert"], predicted, labels=[0, 1]).ravel()
        print(f"{name:21} recall={recall:.6f} precision={precision:.6f} "
              f"TN={tn} FP={fp} FN={fn} TP={tp}")
        scores[name] = (recall, precision)
        fitted[name] = pipe
    winner = max(scores, key=scores.get)
    print("Selected:", winner)
    return winner, fitted[winner]


def evaluate(regressor, classifier, test):
    # One prediction pass for each frozen model on the reserved period.
    estimate = regressor.predict(test[FEATURES])
    decision = classifier.predict(test[FEATURES])
    print("\nRESERVED TEST")
    print(f"MAE: {mean_absolute_error(test['cnt'], estimate):.6f} rentals/hour")
    print(f"Recall: {recall_score(test['alert'], decision):.6f}")
    print(f"Precision: {precision_score(test['alert'], decision, zero_division=0):.6f}")
    print("Confusion matrix: actual rows, predicted columns, class order [0, 1]")
    print(confusion_matrix(test["alert"], decision, labels=[0, 1]))
    # Reuse the same predictions for the demonstration and the error discussion.
    return test.assign(estimate=estimate, decision=decision)


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    data = prepare_data()
    train, valid, test = split_data(data)
    regressor = fit_regression(train, valid)
    winner, classifier = select_classifier(train, valid)
    evaluated = evaluate(regressor, classifier, test)
    bundle = {
        "regressor": regressor, "classifier": classifier,
        "regressor_name": "Linear Regression", "classifier_name": winner,
        "features": FEATURES, "units": UNITS, "cutoff": CUTOFF, "class_labels": LABELS,
        "limits": LIMITS, "training_max": train[FEATURES].max().to_dict(),
        "training_min": train[FEATURES].min().to_dict(),
    }
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_FILE, compress=3)
    # Evaluation details stay local, alongside the generated model.
    evaluated.to_csv(MODEL_FILE.parent / "test_predictions.csv", index_label="time")
    print("\nSaved model/models.joblib and model/test_predictions.csv")


if __name__ == "__main__":
    log = StringIO()
    with redirect_stdout(log):
        main()
    print(log.getvalue())
    (ROOT / "results" / "training.txt").write_text(log.getvalue(), encoding="utf-8")
