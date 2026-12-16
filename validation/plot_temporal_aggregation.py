"""Plot R26–R28 experiment tables. Requires matplotlib."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
with (ROOT / "temporal_aggregation.csv").open(newline="", encoding="utf-8") as f:
    rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
plt.rcParams["svg.hashsalt"] = "bdutils-aggregation"

fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
for r in (0.0, 0.5, 1.0):
    selected = sorted((x for x in rows if x["n"] == 5 and x["lambda"] == 0.6
                       and x["mu"] == 0.1 and x["omega"] == 0.7 and x["r"] == r),
                      key=lambda x: x["delta"])
    ax.plot([x["delta"] for x in selected], [x["tv_upper"] for x in selected],
            "o-", label=f"Removal r={r:g}")
ax.plot([x["delta"] for x in selected], [x["bound"] for x in selected],
        "k--", label="R27 bound")
ax.set(xlabel="Window duration", ylabel="Joint endpoint total variation",
       title="Continuous versus scheduled recording")
ax.legend()
fig.savefig(ROOT / "aggregation_endpoint_tv.svg", metadata={"Date": None})
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
for r in (0.0, 0.5, 1.0):
    selected = [x for x in rows if x["r"] == r]
    ax.scatter([x["tv_upper"] for x in selected],
               [x["conditional_tv"] for x in selected], label=f"Removal r={r:g}", alpha=0.7)
ax.set(xlabel="Joint endpoint TV (upper estimate)",
       ylabel="Count-weighted conditional population TV",
       title="Endpoint discrepancy and conditional misspecification")
ax.legend()
fig.savefig(ROOT / "aggregation_conditional_tv.svg", metadata={"Date": None})
plt.close(fig)

# Matplotlib emits spaces at the ends of SVG path lines.
for name in ("aggregation_endpoint_tv.svg", "aggregation_conditional_tv.svg"):
    path = ROOT / name
    path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
                    encoding="utf-8")