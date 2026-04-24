import json
import pandas as pd

# -------- SCORING FUNCTION (OUTSIDE LOOP) --------
def score_response(r):
    score = 0
    words = r.split()
    length = len(words)

    # Length quality
    if 15 <= length <= 80:
        score += 2
    elif length > 8:
        score += 1
    else:
        score -= 2

    # Sentence structure
    if "." in r:
        score += 1

    # Penalize repetition
    unique_ratio = len(set(words)) / max(length, 1)
    if unique_ratio < 0.6:
        score -= 2

    # Penalize junk
    if "??" in r or "..." in r:
        score -= 1

    # Reward informative tone
    keywords = ["is", "are", "refers", "means", "process", "system"]
    if any(k in r.lower() for k in keywords):
        score += 1

    return score

# -------- LOAD DATA --------
with open("data/generated_responses.json", "r") as f:
    data = json.load(f)

rows = []

# -------- CREATE PAIRS --------
for item in data:
    prompt = item["prompt"]
    responses = item["responses"]

    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            res_a = responses[i]
            res_b = responses[j]

            score_a = score_response(res_a)
            score_b = score_response(res_b)

            preferred = "A" if score_a > score_b else "B"

            rows.append({
                "prompt": prompt,
                "response_A": res_a,
                "response_B": res_b,
                "preferred": preferred
            })

# -------- SAVE --------
df = pd.DataFrame(rows)
df.to_csv("data/human_feedback.csv", index=False)

print("Pairwise dataset created.")