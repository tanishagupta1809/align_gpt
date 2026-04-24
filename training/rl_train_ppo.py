"""
RLHF PPO Training Script
Implements Proximal Policy Optimization with reward model for LLM fine-tuning
"""

import torch
import torch.nn.functional as F
from transformers import T5Tokenizer, T5ForConditionalGeneration, AutoTokenizer, AutoModel
from trl import PPOTrainer, PPOConfig
import pandas as pd
import json
import numpy as np
from torch.utils.data import Dataset, DataLoader
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============ SETUP ============
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_NAME = "google/flan-t5-base"
BATCH_SIZE = 4
PPO_EPOCHS = 3
LEARNING_RATE = 1e-5

# ============ REWARD MODEL ============
class RewardModel(torch.nn.Module):
    def __init__(self, input_dim=768):
        super().__init__()
        self.fc = torch.nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return self.fc(x)

# ============ CUSTOM DATASET ============
class PromptDataset(Dataset):
    """Dataset for RLHF training with prompts"""
    
    def __init__(self, prompts, tokenizer, max_length=256):
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        
        # Prepare prompt
        inputs = self.tokenizer(
            prompt,
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": inputs["input_ids"].squeeze(),
            "attention_mask": inputs["attention_mask"].squeeze(),
            "prompt": prompt
        }

# ============ REWARD SCORER ============
class RewardScorer:
    """Scores generated responses using trained reward model"""
    
    def __init__(self, reward_model_path, device=DEVICE):
        self.device = device
        self.reward_model = RewardModel().to(device)
        self.reward_model.load_state_dict(torch.load(reward_model_path, map_location=device))
        self.reward_model.eval()
        
        # Encoder for embeddings
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        self.encoder = AutoModel.from_pretrained("distilbert-base-uncased").to(device)
        self.encoder.eval()
    
    def score(self, prompts, responses):
        """
        Score responses given prompts
        Args:
            prompts: list of prompt strings
            responses: list of response strings
        Returns:
            torch.Tensor of scores
        """
        scores = []
        
        with torch.no_grad():
            for prompt, response in zip(prompts, responses):
                text = f"{prompt} {response}"
                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                emb = self.encoder(**inputs).last_hidden_state.mean(dim=1)
                score = self.reward_model(emb).item()
                scores.append(score)
        
        return torch.tensor(scores, dtype=torch.float32, device=self.device)

# ============ PPO TRAINING ============
class RLHFTrainer:
    """Main RLHF trainer with PPO algorithm"""
    
    def __init__(self, config):
        self.config = config
        self.device = DEVICE
        
        logger.info(f"Using device: {self.device}")
        
        # Load models
        logger.info("Loading base LLM...")
        self.tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
        self.model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(self.device)
        self.ref_model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME).to(self.device)
        
        # Freeze reference model
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        logger.info("Loading reward model...")
        self.reward_scorer = RewardScorer("models/reward_model.pth", device=self.device)
        
        # PPO config
        ppo_config = PPOConfig(
            learning_rate=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            mini_batch_size=2,
            ppo_epochs=PPO_EPOCHS,
            log_with=None,
            remove_unused_columns=False,
            use_score_scaling=True,
            use_score_norm=True,
            whiten_rewards=True,
            kl_penalty="kl",
            init_kl_coef=0.2,
        )
        
        # PPO Trainer
        self.trainer = PPOTrainer(
            config=ppo_config,
            model=self.model,
            ref_model=self.ref_model,
            tokenizer=self.tokenizer,
        )
    
    def generate_responses(self, prompts, num_responses=1):
        """Generate responses for given prompts"""
        all_responses = []
        
        with torch.no_grad():
            for prompt in prompts:
                full_prompt = f"Answer the question in a clear and detailed paragraph.\n\nQuestion: {prompt}\n\nAnswer:"
                
                inputs = self.tokenizer(
                    full_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=256
                ).to(self.device)
                
                outputs = self.model.generate(
                    **inputs,
                    max_length=100,
                    min_length=20,
                    num_beams=3,
                    early_stopping=True,
                    no_repeat_ngram_size=2,
                    num_return_sequences=num_responses,
                    temperature=0.7,
                    top_p=0.9,
                )
                
                responses = [
                    self.tokenizer.decode(output, skip_special_tokens=True)
                    for output in outputs
                ]
                all_responses.append(responses)
        
        return all_responses
    
    def compute_rewards(self, prompts, responses):
        """Compute rewards for generated responses"""
        flat_responses = []
        response_indices = []
        
        for i, resp_list in enumerate(responses):
            for j, resp in enumerate(resp_list):
                flat_responses.append((prompts[i], resp))
                response_indices.append((i, j))
        
        # Score all responses
        prompt_texts = [p for p, r in flat_responses]
        response_texts = [r for p, r in flat_responses]
        scores = self.reward_scorer.score(prompt_texts, response_texts)
        
        # Reconstruct reward structure
        rewards = [[None] * len(responses[i]) for i in range(len(responses))]
        for (i, j), score in zip(response_indices, scores):
            rewards[i][j] = score.item()
        
        return rewards
    
    def train_step(self, prompts):
        """Single training step"""
        logger.info(f"Training on {len(prompts)} prompts")
        
        # Generate responses
        logger.info("Generating responses...")
        responses = self.generate_responses(prompts, num_responses=1)
        
        # Compute rewards
        logger.info("Computing rewards...")
        rewards = self.compute_rewards(prompts, responses)
        
        # Prepare data for PPO
        query_tensors = []
        response_tensors = []
        reward_tensors = []
        
        for prompt, response_list, reward_list in zip(prompts, responses, rewards):
            full_prompt = f"Answer the question in a clear and detailed paragraph.\n\nQuestion: {prompt}\n\nAnswer:"
            
            prompt_inputs = self.tokenizer(
                full_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=256
            )
            
            query_id = prompt_inputs["input_ids"][0].to(self.device)
            
            for response, reward in zip(response_list, reward_list):
                response_inputs = self.tokenizer(
                    response,
                    return_tensors="pt",
                    truncation=True,
                    max_length=100
                )
                
                response_id = response_inputs["input_ids"][0].to(self.device)
                
                query_tensors.append(query_id)
                response_tensors.append(response_id)
                reward_tensors.append(torch.tensor(reward, dtype=torch.float32, device=self.device))
        
        # PPO update
        logger.info(f"PPO update with {len(query_tensors)} samples")
        
        for query, response, reward in zip(query_tensors, response_tensors, reward_tensors):
            try:
                stats = self.trainer.step(
                    query,
                    response,
                    reward,
                )
                logger.info(f"Reward: {reward.item():.4f}")
            except Exception as e:
                logger.warning(f"Error in PPO step: {e}")
                continue
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        self.model.save_pretrained(f"{path}/rlhf_model")
        self.tokenizer.save_pretrained(f"{path}/rlhf_model")
        logger.info(f"Checkpoint saved to {path}")

# ============ MAIN TRAINING LOOP ============
def main():
    # Load prompts
    logger.info("Loading training data...")
    
    # Use real human feedback dataset
    try:
        df = pd.read_csv("data/human_feedback.csv")
        prompts = df["prompt"].unique()[:10].tolist()  # Use 10 unique prompts
        logger.info(f"Loaded {len(prompts)} prompts from human_feedback.csv")
    except FileNotFoundError:
        logger.warning("human_feedback.csv not found, using default prompts")
        prompts = [
            "What is artificial intelligence?",
            "Explain machine learning",
            "What is deep learning?",
            "What is generative AI?",
            "Explain neural networks",
        ]
    
    # Initialize trainer
    config = {
        "num_epochs": 2,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
    }
    
    trainer = RLHFTrainer(config)
    
    # Training loop
    logger.info("Starting RLHF Training...")
    
    for epoch in range(config["num_epochs"]):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch + 1}/{config['num_epochs']}")
        logger.info(f"{'='*50}")
        
        try:
            trainer.train_step(prompts)
        except Exception as e:
            logger.error(f"Error during training: {e}")
            import traceback
            traceback.print_exc()
    
    # Save final model
    logger.info("\nTraining complete!")
    trainer.save_checkpoint("models")
    logger.info("RLHF-fine-tuned model saved!")

if __name__ == "__main__":
    main()
