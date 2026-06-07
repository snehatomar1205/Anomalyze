import pandas as pd
from src.config import WINDOW_SIZE, WEIGHTS


def create_features(df):
    features = []

    for i in range(0, len(df), WINDOW_SIZE):
        window = df.iloc[i:i + WINDOW_SIZE]

        total = len(window)
        if total == 0:
            continue

        info = sum(window['level'] == "INFO")
        warn = sum(window['level'] == "WARN")
        error = sum(window['level'] == "ERROR")

        features.append({
            "info_ratio": info / total if total else 0,
            "warn_ratio": warn / total if total else 0,
            "error_ratio": error / total if total else 0,

            "weighted_score":
                info * WEIGHTS["INFO"] +
                warn * WEIGHTS["WARN"] +
                error * WEIGHTS["ERROR"],

            "unique_templates": (
                window['eventtemplate'].nunique()
                if 'eventtemplate' in window.columns
                else window['log'].nunique()
            ),

            "error_spike": error / (info + 1)
        })

    return pd.DataFrame(features)