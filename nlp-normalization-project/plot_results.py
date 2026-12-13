import json
import numpy as np
import matplotlib.pyplot as plt

with open("results/metrics.json", "r") as f:
    metrics = json.load(f)

methods = ["raw", "rules", "frequency", "neural"]

synthetic = [
    metrics["results"]["test"][m]["wer"] * 100
    for m in methods
]

manual = [
    metrics["results"]["challenge"][m]["wer"] * 100
    for m in methods
]

reddit = [
    metrics["forum_adaptation"]["methods"][m]["wer"] * 100
    for m in [
        "Raw",
        "Adapted rules",
        "Adapted frequency",
        "Adapted neural"
    ]
]

x = np.arange(len(methods))
width = 0.25

plt.figure(figsize=(6, 4))

plt.bar(x - width, synthetic, width,
        label="Synthetic", color="#404040")

plt.bar(x, manual, width,
        label="Manual", color="#909090")

plt.bar(x + width, reddit, width,
        label="Reddit adapted", color="#D0D0D0")

plt.ylabel("WER (%)")
plt.xticks(x, ["Raw", "Rules", "Frequency", "Neural"])
plt.legend(frameon=False)
plt.tight_layout()

plt.savefig("results/wer.png", dpi=300)
plt.show()