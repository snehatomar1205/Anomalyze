import numpy as np

def get_scores(X, iso, lof, kmeans):

    iso_score = -iso.decision_function(X)
    lof_score = -lof.decision_function(X)
    km_dist = np.min(kmeans.transform(X), axis=1)

    return (
        0.4 * iso_score +
        0.3 * lof_score +
        0.3 * km_dist
    )