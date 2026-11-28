"""Plot test-period actual vs. forecast with alarms and labeled windows."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src.data import load_windows

ROOT = Path(__file__).resolve().parents[1]

def main():
    df = pd.read_csv(ROOT / "results/test_predictions.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for i, (s, e) in enumerate(load_windows()):
        if e >= df.index[0]:
            ax.axvspan(s, e, color="#f2c94c", alpha=0.3, label="labeled anomaly" if i == 2 else None)
    ax.plot(df.index, df["actual"], color="#333", lw=1, label="actual")
    ax.plot(df.index, df["xgb"], color="#2f80ed", lw=1, alpha=0.8, label="XGB forecast")
    colors = {1: "#f2994a", 2: "#eb5757", 3: "#9b1c1c"}
    names = {1: "caution (4σ)", 2: "warning (5σ)", 3: "danger (6σ)"}
    for lvl, c in colors.items():
        pts = df[df["level"] == lvl]
        ax.scatter(pts.index, pts["actual"], s=14, color=c, zorder=3, label=names[lvl])
    ax.set_ylabel("temperature"); ax.set_title("Test period: RF ∩ XGB alarms vs. labeled anomaly windows")
    ax.legend(loc="lower left", fontsize=8, ncol=3); fig.tight_layout()
    fig.savefig(ROOT / "results/test_alarms.png", dpi=130)

if __name__ == "__main__":
    main()
