from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans

from src.config import CONTAMINATION

def train_models(X):

    if len(X) < 5:
        raise ValueError("Not enough data. Provide at least 5 windows.")

    iso = IsolationForest(contamination=CONTAMINATION, random_state=42)
    iso.fit(X)

    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=CONTAMINATION,
        novelty=True
    )
    lof.fit(X)

    k = min(3, len(X))
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)

    return iso, lof, kmeans