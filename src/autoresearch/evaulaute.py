import sys
import time

from sklearn.datasets import fetch_covtype
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from autoresearch.train import build_model, features

X, y = fetch_covtype(as_frame=True, return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_fit, _, y_fit, _ = train_test_split(
    X_train, y_train, train_size=20000, stratify=y_train, random_state=42
)

start = time.time()
if "--test" in sys.argv:  # nur einmal, ganz am Ende
    model = build_model().fit(features(X_fit), y_fit)
    pred = model.predict(features(X_test))
    print(f"TEST Macro-F1: {f1_score(y_test, pred, average='macro'):.4f}")
else:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(build_model(), features(X_fit), y_fit, cv=cv,
                             scoring="f1_macro", error_score="raise")
    print(f"score: {scores.mean():.4f}")
    print("folds:", " ".join(f"{s:.4f}" for s in scores))
print(f"seconds: {time.time() - start:.0f}")