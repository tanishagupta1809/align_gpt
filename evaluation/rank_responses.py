import torch
from models.base_llm import BaseLLM
from models.reward_model import RewardModel
from transformers import AutoTokenizer, AutoModel

llm = BaseLLM()

reward_model = RewardModel()
reward_model.load_state_dict(torch.load("models/reward_model.pth"))
reward_model.eval()

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
encoder = AutoModel.from_pretrained("distilbert-base-uncased")

def is_bad_response(r):
    if len(r.split()) < 5:
        return True
    if r.lower().count("machine") > 3:
        return True
    if "..." in r:
        return True
    return False

prompt = input("Enter your prompt: ")

responses = llm.generate(prompt, num_responses=3)

print("\n Generated Responses (Before Filtering):\n")

for r in responses:
    print("-", r)

scored = []

for r in responses:
    if is_bad_response(r):
        continue

    text = prompt + " " + r
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        emb = encoder(**inputs).last_hidden_state.mean(dim=1)
        score = reward_model(emb).item()

    scored.append((r, score))

import json

data = {
    "responses": [r for r, s in scored],
    "scores": [float(s) for r, s in scored]
}

with open("output_data.json", "w") as f:
    json.dump(data, f)

if not scored:
    print("\n All responses were low quality. Regenerating...\n")
    
    responses = llm.generate(prompt, num_responses=3)

    for r in responses:
        print("-", r)

        text = prompt + " " + r
        inputs = tokenizer(text, return_tensors="pt")

        with torch.no_grad():
            emb = encoder(**inputs).last_hidden_state.mean(dim=1)
            score = reward_model(emb).item()

        scored.append((r, score))

scored.sort(key=lambda x: x[1], reverse=True)

print("\nRanked Responses:\n")

for r, s in scored:
    print(f"Score: {round(s, 2)}")
    print(r)
    print("-" * 50)

print("\nBest Response:\n")
print(scored[0][0])