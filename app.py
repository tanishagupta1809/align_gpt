import streamlit as st
import torch
from models.base_llm import BaseLLM
from models.reward_model import RewardModel
from transformers import AutoTokenizer, AutoModel

st.title("AlignGPT - RLHF Response Ranking")

@st.cache_resource
def load_models():
    llm = BaseLLM()
    reward_model = RewardModel()
    reward_model.load_state_dict(torch.load("models/reward_model.pth"))
    reward_model.eval()

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    encoder = AutoModel.from_pretrained("distilbert-base-uncased")

    return llm, reward_model, tokenizer, encoder

llm, reward_model, tokenizer, encoder = load_models()

prompt = st.text_input("Enter your prompt:")

if st.button("Generate & Rank"):
    if prompt:

        st.info("Before: Raw model outputs | After: RLHF-based ranked output")

        with st.spinner("Generating and ranking responses..."):
            responses = llm.generate(prompt, num_responses=3)

        st.subheader("Generated Responses (Before Ranking)")
        for i, r in enumerate(responses):
            st.write(f"**Response {i+1}:** {r}")

        # scoring logic here
        scored = []

        for r in responses:
            text = prompt + " " + r
            inputs = tokenizer(text, return_tensors="pt", truncation=True)

            with torch.no_grad():
                emb = encoder(**inputs).last_hidden_state.mean(dim=1)
                score = reward_model(emb).item()

            scored.append((r, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        st.subheader("Ranking Scores")
        for r, s in scored:
            st.write(f"Score: {round(s,2)}")
            st.write(r)
            st.markdown("---")

        st.subheader("Best Response (After Ranking)")
        st.success(scored[0][0])