import pandas as pd
from datasets import load_dataset

# Load dataset
dataset = load_dataset("stanfordnlp/SHP", split="train[:2000]")

rows = []

for item in dataset:
    prompt = item["history"]
    res_a = item["human_ref_A"]
    res_b = item["human_ref_B"]
    
    preferred = "A" if item["labels"] == 0 else "B"

    rows.append({
        "prompt": prompt,
        "response_A": res_a,
        "response_B": res_b,
        "preferred": preferred
    })

df = pd.DataFrame(rows)
df.to_csv("data/human_feedback.csv", index=False)

print("Real human feedback dataset ready!")