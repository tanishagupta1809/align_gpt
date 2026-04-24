# import json
# from models.base_llm import BaseLLM

# llm = BaseLLM()

# prompts = [
#     "Explain reinforcement learning.",
#     "Give advice to a stressed student.",
#     "What is artificial intelligence?",
#     "How to stay motivated during exams?"
# ]

# data = []

# for prompt in prompts:
#     responses = llm.generate(prompt, num_responses=3)
#     data.append({
#         "prompt": prompt,
#         "responses": responses
#     })

# with open("data/generated_responses.json", "w") as f:
#     json.dump(data, f, indent=2)

# print("Dataset generated.")