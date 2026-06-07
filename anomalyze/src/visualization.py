import os
import matplotlib.pyplot as plt

def save_plot(scores, threshold):

    os.makedirs("outputs/plots", exist_ok=True)

    plt.figure()
    plt.plot(scores)
    plt.axhline(threshold, color='red')
    plt.savefig("outputs/plots/anomaly_trend.png")
    plt.close()