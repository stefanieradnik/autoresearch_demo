import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


def features(X):
    X = X.copy()
    elev = X["Elevation"]
    h_hyd = X["Horizontal_Distance_To_Hydrology"]
    v_hyd = X["Vertical_Distance_To_Hydrology"]
    road = X["Horizontal_Distance_To_Roadways"]
    fire = X["Horizontal_Distance_To_Fire_Points"]
    X["elev_minus_vhyd"] = elev - v_hyd
    X["elev_minus_hhyd"] = elev - 0.2 * h_hyd
    X["dist_hyd"] = np.hypot(h_hyd, v_hyd)
    X["road_plus_fire"] = road + fire
    X["road_minus_fire"] = road - fire
    X["hyd_plus_road"] = h_hyd + road
    X["hyd_minus_road"] = h_hyd - road
    X["hyd_plus_fire"] = h_hyd + fire
    X["hyd_minus_fire"] = h_hyd - fire
    return X


def build_model():
    return ExtraTreesClassifier(
        n_estimators=200, max_features=None, n_jobs=-1, random_state=42
    )
