from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch

class BaseLLM:
    def __init__(self):
        self.model_name = "google/flan-t5-base"

        self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)

        self.device = "cpu"
        self.model.to(self.device)

    def generate(self, prompt, num_responses=3):
        full_prompt = f"""
        Answer the question in a clear and detailed paragraph.

        Question: {prompt}

        Answer:
        """

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            truncation=True
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_length=120,
            min_length=30,
            num_beams=5,
            early_stopping=True,
            no_repeat_ngram_size=2,
            num_return_sequences=num_responses
        )

        responses = []

        

        for output in outputs:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            responses.append(text)

        return responses