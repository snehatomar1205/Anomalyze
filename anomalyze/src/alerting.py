def generate_alerts(scores, threshold):
    alerts = []

    for i, s in enumerate(scores):
        if s > threshold:
            alerts.append({
                "window": i,
                "score": float(s),
                "severity": "HIGH" if s > threshold * 1.5 else "MEDIUM"
            })

    return alerts