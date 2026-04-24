from models.base_llm import BaseLLM

llm = BaseLLM()

responses = llm.generate("Explain machine learning simply.")

for i, r in enumerate(responses):
    print(f"\nResponse {i+1}:")
    print(r)