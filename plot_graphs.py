import json
import matplotlib.pyplot as plt

# Load your real data
with open("output_data.json") as f:
    data = json.load(f)

responses = [f"R{i+1}" for i in range(len(data["scores"]))]
scores = data["scores"]

plt.figure()
plt.bar(responses, scores)
plt.title("Response Ranking Scores (Real Output)")
plt.xlabel("Responses")
plt.ylabel("Score")

for i, v in enumerate(scores):
    plt.text(i, v + 0.01, round(v,2), ha='center')

plt.savefig("real_scores.png")
plt.show()


best = max(scores)
worst = min(scores)

labels = ["Best Response", "Worst Response"]
values = [best, worst]

plt.figure()
plt.bar(labels, values)
plt.title("Best vs Worst Response Score")

plt.savefig("best_vs_worst.png")
plt.show()

plt.figure()
plt.hist(scores, bins=5)
plt.title("Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")

plt.savefig("distribution.png")
plt.show()