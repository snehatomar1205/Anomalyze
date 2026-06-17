import streamlit as st
import pandas as pd
import numpy as np

from src.feature_engineering.py import create_features
from src.models import train_models
from src.anomaly_detector import get_scores
from src.alerting import generate_alerts


st.title("Anomalyze - Log Anomaly Detection System")

logs_input = st.text_area("Enter logs (one per line)")

if st.button("Detect Anomalies"):

    # ----------------------------
    # STEP 1: CLEAN INPUT
    # ----------------------------
    logs = [l for l in logs_input.split("\n") if l.strip()]

    if len(logs) < 5:
        st.error("Please enter at least 5 logs")
        st.stop()

    # ----------------------------
    # STEP 2: CREATE DATAFRAME
    # ----------------------------
    df = pd.DataFrame({
        "log": logs,
        "level": [
            "ERROR" if "error" in l.lower()
            else "WARN" if "warn" in l.lower()
            else "INFO"
            for l in logs
        ],
        "eventtemplate": logs
    })

    # ----------------------------
    # STEP 3: FEATURES
    # ----------------------------
    X = create_features(df)

    # ----------------------------
    # STEP 4: TRAIN MODELS
    # ----------------------------
    iso, lof, kmeans = train_models(X)

    # ----------------------------
    # STEP 5: SCORES
    # ----------------------------
    scores = get_scores(X, iso, lof, kmeans)

    threshold = np.percentile(scores, 85)

    alerts = generate_alerts(scores, threshold)

    # ----------------------------
    # STEP 6: WINDOW BASE LOGIC (ONLY FOR SCORE)
    # ----------------------------
    WINDOW_SIZE = 5

    log_scores = []
    log_status = []

    for i, score in enumerate(scores):

        start = i * WINDOW_SIZE
        end = min(start + WINDOW_SIZE, len(logs))

        window_logs = logs[start:end]

        for log in window_logs:
            log_scores.append(score)
            log_status.append("NORMAL")  # default safe state

    # ----------------------------
    # STEP 7: RULE-BASED LOGIC (FINAL DECISION ENGINE)
    # ----------------------------
    for i, log in enumerate(logs[:len(log_status)]):

        l = log.lower()

        # HARD RULE: ERROR always anomaly
        if any(x in l for x in ["error", "failed", "corruption", "crash"]):
            log_status[i] = "ANOMALY"
            continue

        # WARN logic
        if "warn" in l:
            if log_scores[i] > threshold:
                log_status[i] = "ANOMALY"
            else:
                log_status[i] = "POTENTIAL_ANOMALY"
            continue

        # INFO logic
        if "info" in l:
            if log_scores[i] > threshold:
                log_status[i] = "POTENTIAL_ANOMALY"
            else:
                log_status[i] = "NORMAL"

    # ----------------------------
    # STEP 8: FINAL OUTPUT
    # ----------------------------
    result = pd.DataFrame({
        "log": logs[:len(log_scores)],
        "score": log_scores,
        "status": log_status
    })

    # ----------------------------
    # STEP 9: UI DISPLAY
    # ----------------------------
    st.subheader("Detection Results")
    st.dataframe(result)

    st.subheader("Anomalies Only")
    st.dataframe(result[result["status"] == "ANOMALY"])

    # st.subheader("Alerts")
    # st.write(alerts)