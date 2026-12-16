import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import binary


def evaluate(a, b, c, out):
    keys = ["tool", "phase", "anchor"]
    b["rank"] = b.groupby(keys).z.rank(method="first", ascending=False)
    b.sort_values(keys + ["rank"]).to_csv(out / "segments.csv", index=False)
    # Count steps per run within a single episode, never across recipes.
    counts = b.groupby(keys + ["stream"]).step.nunique()
    a = a.join(counts.groupby(level=keys).max().rename("max_steps"), on=keys)
    valid = a.n.gt(0)
    baseline = a.phase.eq("control")
    val = a.split.eq("val") & baseline & valid
    h = a.loc[val, "score"].quantile(c["quantile"])
    if pd.isna(h):
        raise ValueError("No validation controls")
    eligible = valid & ~a.phase.eq("post")
    a.loc[eligible, "alert"] = a.loc[eligible, "score"] > h
    test = a[eligible & a.split.eq("test")]
    result = binary(test.phase.eq("pre").astype(int), test.score, h)
    result.update(threshold=h, validation_controls=int(val.sum()))
    # Separate conditional task: given a known incident, classify its recorded type.
    pre = a.phase.eq("pre") & valid
    train = pre & a.split.eq("train")
    check = pre & a.split.eq("test")
    labels = a.fault.str.split(" [", regex=False).str[0]
    x = a.filter(regex="^share_")
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=c["seed"]
        ),
    )
    clf.fit(x[train], labels[train])
    a.loc[check, "predicted_type"] = clf.predict(x[check])
    report = classification_report(
        labels[check],
        a.loc[check, "predicted_type"],
        labels=clf.classes_,
        zero_division=0,
        output_dict=True,
    )
    result["type_macro_f1"] = report["macro avg"]["f1-score"]
    result["type_majority_accuracy"] = float(
        labels[check].eq(labels[train].mode()[0]).mean()
    )
    pd.DataFrame(report).T.to_csv(out / "types.csv")
    a["cool_top3"] = (
        a[["rank_FLOWCOOLPRESSURE", "rank_FLOWCOOLFLOWRATE"]].min(axis=1).le(3) & valid
    )
    a.to_csv(out / "episodes.csv", index=False)
    a["multi"] = a.max_steps.ge(c["min_steps"])
    a["observed"] = valid
    a["category"] = labels
    a.groupby(["split", "phase", "category"]).agg(
        total=("n", "size"),
        observed=("observed", "sum"),
        multi=("multi", "sum"),
        cool_top3=("cool_top3", "sum"),
        alerts=("alert", "sum"),
    ).to_csv(out / "coverage.csv")
    return result, clf
