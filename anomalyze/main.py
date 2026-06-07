import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")
from src.data_loader import load_data
from src.preprocessing import clean_data
from src.feature_engineering import create_features
from src.models import train_models
from src.anomaly_detector import get_scores
from src.alerting import generate_alerts
from src.visualization import save_plot

os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

# Load
df = load_data("data/Hadoop_2k.log_structured.csv")

# Clean
df = clean_data(df)

# Features
X = create_features(df)

# Models
iso, lof, kmeans = train_models(X)

# Scores
scores = get_scores(X.values, iso, lof, kmeans)

threshold = np.percentile(scores, 95)

# Alerts
alerts = generate_alerts(scores, threshold)

# Save outputs
pd.DataFrame({
    "score": scores,
    "status": ["ANOMALY" if s > threshold else "NORMAL" for s in scores]
}).to_csv("outputs/anomaly_scores.csv", index=False)

with open("outputs/alerts.log", "w") as f:
    for a in alerts:
        f.write(str(a) + "\n")

save_plot(scores, threshold)

print("Pipeline completed")