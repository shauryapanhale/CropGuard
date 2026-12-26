import os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv(os.path.join("data", "processed", "public_road_windows.csv"))
feat = [c for c in df.columns if c.startswith(("acc_", "gyr_"))]
X, y, g = df[feat].values, df["label"].values, df["folder"].values
labels = ["normal_road", "bump", "pothole", "hard_brake_turn"]

pred = np.empty(len(df), dtype=object)
for tr, te in GroupKFold(n_splits=5).split(X, y, g):
    m = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    m.fit(X[tr], y[tr])
    pred[te] = m.predict(X[te])

print(classification_report(y, pred, labels=labels, zero_division=0))
print(pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels))

m = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1).fit(X, y)
imp = pd.Series(m.feature_importances_, index=feat).sort_values(ascending=False).head(10)
print(imp.round(3))
