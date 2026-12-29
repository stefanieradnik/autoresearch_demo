from sklearn.ensemble import ExtraTreesClassifier


def features(X):
    return X


def build_model():
    return ExtraTreesClassifier(
        n_estimators=200, max_features=None, n_jobs=-1, random_state=42
    )
