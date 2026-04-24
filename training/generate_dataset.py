import json
from models.base_llm import BaseLLM

llm = BaseLLM()

prompts = [
    "What is artificial intelligence?",
    "Explain machine learning",
    "What is deep learning?",
    "What is generative AI?",
    "Explain neural networks",
    "What is data mining?",
    "What is reinforcement learning?",
    "Explain supervised vs unsupervised learning",
    "What is overfitting?",
    "Explain classification in ML",
    "What is clustering?",
    "What is NLP?",
    "What is ChatGPT?",
    "Explain transformers in AI",
    "What is big data?",
    "Explain decision trees",
    "What is regression?",
    "What is feature selection?",
    "Explain PCA",
    "What is data preprocessing?",
    "What is bias in AI?",
    "Explain evaluation metrics",
    "What is accuracy in ML?",
    "What is precision and recall?",
    "Explain F1 score",
    "What is ROC curve?",
    "What is cross-validation?",
    "Explain data cleaning",
    "What is AI ethics?",
    "Applications of AI"
]
data = []

for prompt in prompts:
    responses = llm.generate(prompt, num_responses=3)

    data.append({
        "prompt": prompt,
        "responses": responses
    })

with open("data/generated_responses.json", "w") as f:
    json.dump(data, f, indent=2)

print("Dataset created successfully.")