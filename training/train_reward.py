import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from models.reward_model import RewardModel

# Load encoder
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
encoder = AutoModel.from_pretrained("distilbert-base-uncased")

# Reward model
reward_model = RewardModel()
optimizer = torch.optim.Adam(reward_model.parameters(), lr=1e-3)

# Pairwise loss
def pairwise_loss(score_a, score_b, label):
    if label == 1:
        return -torch.log(torch.sigmoid(score_a - score_b))
    else:
        return -torch.log(torch.sigmoid(score_b - score_a))

# Load dataset
df = pd.read_csv("data/human_feedback.csv")

for epoch in range(50):
    total_loss = 0

    for _, row in df.iterrows():
        prompt = row["prompt"]
        res_a = row["response_A"]
        res_b = row["response_B"]
        label = 1 if row["preferred"] == "A" else 0

        text_a = prompt + " " + res_a
        text_b = prompt + " " + res_b

        inputs_a = tokenizer(text_a, return_tensors="pt", truncation=True)
        inputs_b = tokenizer(text_b, return_tensors="pt", truncation=True)

        with torch.no_grad():
            emb_a = encoder(**inputs_a).last_hidden_state.mean(dim=1)
            emb_b = encoder(**inputs_b).last_hidden_state.mean(dim=1)

        score_a = reward_model(emb_a)
        score_b = reward_model(emb_b)

        loss = pairwise_loss(score_a, score_b, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")


correct = 0
total = 0

for _, row in df.iterrows():
    label = 1 if row["preferred"] == "A" else 0

    text_a = row["prompt"] + " " + row["response_A"]
    text_b = row["prompt"] + " " + row["response_B"]

    inputs_a = tokenizer(text_a, return_tensors="pt", truncation=True)
    inputs_b = tokenizer(text_b, return_tensors="pt", truncation=True)

    with torch.no_grad():
        emb_a = encoder(**inputs_a).last_hidden_state.mean(dim=1)
        emb_b = encoder(**inputs_b).last_hidden_state.mean(dim=1)

    score_a = reward_model(emb_a)
    score_b = reward_model(emb_b)

    pred = 1 if score_a > score_b else 0

    if pred == label:
        correct += 1
    total += 1

print(f"Accuracy: {correct/total:.2f}")

# Save model
torch.save(reward_model.state_dict(), "models/reward_model.pth")

print("Reward model trained successfully.")