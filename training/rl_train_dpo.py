"""
DPO (Direct Preference Optimization) Training Script
Simpler and more memory-efficient alternative to PPO for RLHF
"""

import torch
import torch.nn.functional as F
from transformers import T5Tokenizer, T5ForConditionalGeneration, AutoTokenizer, AutoModel
import pandas as pd
import json
import numpy as np
from torch.utils.data import Dataset, DataLoader
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============ SETUP ============
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL_NAME = "google/flan-t5-base"
BATCH_SIZE = 1  # Reduced from 2 to save memory
NUM_EPOCHS = 2  # Reduced from 3 to 2 for faster training
LEARNING_RATE = 5e-6
BETA = 0.5  # Temperature for DPO loss

# ============ PREFERENCE DATASET ============
class PreferenceDataset(Dataset):
    """Dataset for preference-based learning (DPO)"""
    
    def __init__(self, df, tokenizer, max_length=512):
        self.prompts = df["prompt"].tolist()
        self.response_a = df["response_A"].tolist()
        self.response_b = df["response_B"].tolist()
        self.preferred = df["preferred"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        resp_a = self.response_a[idx]
        resp_b = self.response_b[idx]
        pref = 1 if self.preferred[idx] == "A" else 0
        
        # Tokenize with smaller max lengths to save memory
        prompt_tokens = self.tokenizer(
            f"Answer the question in a clear and detailed paragraph.\n\nQuestion: {prompt}\n\nAnswer:",
            max_length=200,
            truncation=True,
            return_tensors="pt"
        )
        
        resp_a_tokens = self.tokenizer(
            resp_a,
            max_length=100,
            truncation=True,
            return_tensors="pt"
        )
        
        resp_b_tokens = self.tokenizer(
            resp_b,
            max_length=100,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "prompt_input_ids": prompt_tokens["input_ids"].squeeze(),
            "prompt_attention_mask": prompt_tokens["attention_mask"].squeeze(),
            "resp_a_input_ids": resp_a_tokens["input_ids"].squeeze(),
            "resp_a_attention_mask": resp_a_tokens["attention_mask"].squeeze(),
            "resp_b_input_ids": resp_b_tokens["input_ids"].squeeze(),
            "resp_b_attention_mask": resp_b_tokens["attention_mask"].squeeze(),
            "preferred": torch.tensor(pref, dtype=torch.long),
        }

# ============ CUSTOM COLLATE FUNCTION ============
def collate_fn(batch):
    """Custom collate function that pads sequences to max length in batch"""
    batch_dict = {
        "prompt_input_ids": [],
        "prompt_attention_mask": [],
        "resp_a_input_ids": [],
        "resp_a_attention_mask": [],
        "resp_b_input_ids": [],
        "resp_b_attention_mask": [],
        "preferred": [],
    }
    
    # Find max lengths for each sequence type in this batch
    max_prompt_len = max(len(item["prompt_input_ids"]) for item in batch)
    max_resp_a_len = max(len(item["resp_a_input_ids"]) for item in batch)
    max_resp_b_len = max(len(item["resp_b_input_ids"]) for item in batch)
    
    # Pad and stack
    for item in batch:
        # Pad prompt
        prompt_ids = item["prompt_input_ids"]
        prompt_mask = item["prompt_attention_mask"]
        pad_len = max_prompt_len - len(prompt_ids)
        batch_dict["prompt_input_ids"].append(
            torch.cat([prompt_ids, torch.zeros(pad_len, dtype=prompt_ids.dtype)])
        )
        batch_dict["prompt_attention_mask"].append(
            torch.cat([prompt_mask, torch.zeros(pad_len, dtype=prompt_mask.dtype)])
        )
        
        # Pad resp_a
        resp_a_ids = item["resp_a_input_ids"]
        resp_a_mask = item["resp_a_attention_mask"]
        pad_len = max_resp_a_len - len(resp_a_ids)
        batch_dict["resp_a_input_ids"].append(
            torch.cat([resp_a_ids, torch.zeros(pad_len, dtype=resp_a_ids.dtype)])
        )
        batch_dict["resp_a_attention_mask"].append(
            torch.cat([resp_a_mask, torch.zeros(pad_len, dtype=resp_a_mask.dtype)])
        )
        
        # Pad resp_b
        resp_b_ids = item["resp_b_input_ids"]
        resp_b_mask = item["resp_b_attention_mask"]
        pad_len = max_resp_b_len - len(resp_b_ids)
        batch_dict["resp_b_input_ids"].append(
            torch.cat([resp_b_ids, torch.zeros(pad_len, dtype=resp_b_ids.dtype)])
        )
        batch_dict["resp_b_attention_mask"].append(
            torch.cat([resp_b_mask, torch.zeros(pad_len, dtype=resp_b_mask.dtype)])
        )
        
        batch_dict["preferred"].append(item["preferred"])
    
    # Stack all
    return {
        "prompt_input_ids": torch.stack(batch_dict["prompt_input_ids"]),
        "prompt_attention_mask": torch.stack(batch_dict["prompt_attention_mask"]),
        "resp_a_input_ids": torch.stack(batch_dict["resp_a_input_ids"]),
        "resp_a_attention_mask": torch.stack(batch_dict["resp_a_attention_mask"]),
        "resp_b_input_ids": torch.stack(batch_dict["resp_b_input_ids"]),
        "resp_b_attention_mask": torch.stack(batch_dict["resp_b_attention_mask"]),
        "preferred": torch.stack(batch_dict["preferred"]),
    }

# ============ DPO TRAINER ============
class DPOTrainer:
    """Direct Preference Optimization Trainer"""
    
    def __init__(self, model_name=MODEL_NAME):
        self.device = DEVICE
        logger.info(f"Using device: {self.device}")
        
        # Load model
        logger.info("Loading base LLM...")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)
        
        # Enable gradient checkpointing for memory efficiency
        self.model.gradient_checkpointing_enable()
        
        # Reference model for KL constraint
        self.ref_model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.ref_model.gradient_checkpointing_enable()
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        # Optimizer - only for training model
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=NUM_EPOCHS * 100)
    
    def compute_log_probs(self, model, prompt_ids, prompt_mask, response_ids, response_mask):
        """Compute log probabilities of response given prompt"""
        with torch.no_grad() if model == self.ref_model else torch.enable_grad():
            outputs = model(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                decoder_input_ids=response_ids,
                decoder_attention_mask=response_mask,
                output_hidden_states=False,
            )
            
            logits = outputs.logits
            
            # Shift for language modeling loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = response_ids[..., 1:].contiguous()
            
            # Compute log probs
            log_probs = F.log_softmax(shift_logits, dim=-1)
            selected_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            
            # Sum log probs (account for padding)
            response_mask_shifted = response_mask[..., 1:].contiguous()
            log_prob = (selected_log_probs * response_mask_shifted).sum(-1) / response_mask_shifted.sum(-1).clamp(min=1)
            
            return log_prob
    
    def dpo_loss(self, model_log_prob_a, model_log_prob_b, ref_log_prob_a, ref_log_prob_b, preferred):
        """
        DPO loss: Direct Preference Optimization
        Preferred = 1 means response A is better, 0 means B is better
        """
        # Preference odds
        model_log_odds = model_log_prob_a - model_log_prob_b
        ref_log_odds = ref_log_prob_a - ref_log_prob_b
        
        # DPO loss
        log_sigmoid = F.logsigmoid(BETA * (model_log_odds - ref_log_odds))
        
        # If preferred=1, we want model_log_odds > ref_log_odds
        # If preferred=0, we want model_log_odds < ref_log_odds
        loss = torch.where(
            preferred == 1,
            -log_sigmoid,
            -F.logsigmoid(-BETA * (model_log_odds - ref_log_odds))
        )
        
        return loss.mean()
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc="Training")
        
        for batch in pbar:
            # Move to device
            prompt_ids = batch["prompt_input_ids"].to(self.device)
            prompt_mask = batch["prompt_attention_mask"].to(self.device)
            resp_a_ids = batch["resp_a_input_ids"].to(self.device)
            resp_a_mask = batch["resp_a_attention_mask"].to(self.device)
            resp_b_ids = batch["resp_b_input_ids"].to(self.device)
            resp_b_mask = batch["resp_b_attention_mask"].to(self.device)
            preferred = batch["preferred"].to(self.device)
            
            # Compute reference model log probs first (no gradients)
            with torch.no_grad():
                ref_log_prob_a = self.compute_log_probs(
                    self.ref_model, prompt_ids, prompt_mask, resp_a_ids, resp_a_mask
                )
                ref_log_prob_b = self.compute_log_probs(
                    self.ref_model, prompt_ids, prompt_mask, resp_b_ids, resp_b_mask
                )
                
                # Move ref model off GPU to save memory
                if self.device == "mps":
                    self.ref_model.cpu()
            
            # Compute log probs with training model only
            model_log_prob_a = self.compute_log_probs(
                self.model, prompt_ids, prompt_mask, resp_a_ids, resp_a_mask
            )
            model_log_prob_b = self.compute_log_probs(
                self.model, prompt_ids, prompt_mask, resp_b_ids, resp_b_mask
            )
            
            # Compute DPO loss
            loss = self.dpo_loss(model_log_prob_a, model_log_prob_b, ref_log_prob_a, ref_log_prob_b, preferred)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            # Move ref model back before next batch
            if self.device == "mps":
                self.ref_model.to(self.device)
        
        return total_loss / len(train_loader)
    
    def evaluate(self, val_loader):
        """Evaluate model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                prompt_ids = batch["prompt_input_ids"].to(self.device)
                prompt_mask = batch["prompt_attention_mask"].to(self.device)
                resp_a_ids = batch["resp_a_input_ids"].to(self.device)
                resp_a_mask = batch["resp_a_attention_mask"].to(self.device)
                resp_b_ids = batch["resp_b_input_ids"].to(self.device)
                resp_b_mask = batch["resp_b_attention_mask"].to(self.device)
                preferred = batch["preferred"].to(self.device)
                
                # Compute reference model log probs first
                ref_log_prob_a = self.compute_log_probs(
                    self.ref_model, prompt_ids, prompt_mask, resp_a_ids, resp_a_mask
                )
                ref_log_prob_b = self.compute_log_probs(
                    self.ref_model, prompt_ids, prompt_mask, resp_b_ids, resp_b_mask
                )
                
                # Move ref model to CPU to save memory
                if self.device == "mps":
                    self.ref_model.cpu()
                
                # Compute model log probs
                model_log_prob_a = self.compute_log_probs(
                    self.model, prompt_ids, prompt_mask, resp_a_ids, resp_a_mask
                )
                model_log_prob_b = self.compute_log_probs(
                    self.model, prompt_ids, prompt_mask, resp_b_ids, resp_b_mask
                )
                
                # Move ref model back
                if self.device == "mps":
                    self.ref_model.to(self.device)
                
                loss = self.dpo_loss(model_log_prob_a, model_log_prob_b, ref_log_prob_a, ref_log_prob_b, preferred)
                total_loss += loss.item()
                
                # Compute accuracy
                pred = (model_log_prob_a > model_log_prob_b).long()
                correct += (pred == preferred).sum().item()
                total += preferred.size(0)
        
        return total_loss / len(val_loader), correct / total
    
    def save_model(self, path):
        """Save model"""
        self.model.save_pretrained(f"{path}/dpo_model")
        self.tokenizer.save_pretrained(f"{path}/dpo_model")
        logger.info(f"Model saved to {path}/dpo_model")

# ============ MAIN TRAINING LOOP ============
def main():
    # Load dataset
    logger.info("Loading preference dataset...")
    try:
        df = pd.read_csv("data/human_feedback.csv")
        logger.info(f"Loaded {len(df)} preference pairs")
    except FileNotFoundError:
        logger.error("data/human_feedback.csv not found!")
        logger.error("Please run: python training/use_real_feedback.py")
        return
    
    # Split dataset
    train_size = int(0.8 * len(df))
    train_df = df[:train_size]
    val_df = df[train_size:]
    
    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Create datasets
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    train_dataset = PreferenceDataset(train_df, tokenizer)
    val_dataset = PreferenceDataset(val_df, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    
    # Initialize trainer
    trainer = DPOTrainer()
    
    # Training loop
    logger.info("\n" + "="*60)
    logger.info("Starting DPO Training (RLHF Fine-tuning)")
    logger.info("="*60)
    
    best_val_acc = 0
    
    for epoch in range(NUM_EPOCHS):
        logger.info(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        
        # Train
        train_loss = trainer.train_epoch(train_loader)
        logger.info(f"Train Loss: {train_loss:.4f}")
        
        # Evaluate
        val_loss, val_acc = trainer.evaluate(val_loader)
        logger.info(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            trainer.save_model("models")
    
    logger.info("\n" + "="*60)
    logger.info("DPO Training Complete!")
    logger.info(f"Best Validation Accuracy: {best_val_acc:.4f}")
    logger.info("RLHF-fine-tuned model saved to models/dpo_model")
    logger.info("="*60)

if __name__ == "__main__":
    main()
