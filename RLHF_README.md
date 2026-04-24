# AlignGPT - Complete RLHF System

## Overview

AlignGPT is now a **complete Reinforcement Learning from Human Feedback (RLHF)** system that fine-tunes large language models to align with human preferences using trained reward models.

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      RLHF Pipeline                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Phase 1: Data Preparation                                      │
│  ├─ Generate responses from base LLM                            │
│  └─ Collect human preference data (Stanford SHP dataset)        │
│                                                                   │
│  Phase 2: Reward Model Training                                 │
│  ├─ Create pairwise comparisons                                 │
│  ├─ Train Bradley-Terry reward model                            │
│  └─ Evaluate accuracy on validation set                         │
│                                                                   │
│  Phase 3: RLHF Fine-tuning ⭐ NEW                               │
│  ├─ Method 1: DPO (Direct Preference Optimization)              │
│  │  └─ Memory efficient, direct preference learning             │
│  │                                                               │
│  ├─ Method 2: PPO (Proximal Policy Optimization)                │
│  │  └─ More stable, uses reward signals                         │
│  │                                                               │
│  └─ Fine-tune base LLM using human preferences                  │
│                                                                   │
│  Phase 4: Inference & Evaluation                                │
│  ├─ Interactive Streamlit demo                                  │
│  ├─ Compare original vs fine-tuned models                       │
│  └─ Analyze reward model feedback                               │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## New Components Added

### 1. **DPO Fine-tuning** (`training/rl_train_dpo.py`) ⭐
```python
# Direct Preference Optimization - the new core RLHF algorithm
# More memory-efficient than PPO
# Recommended for most use cases

Key Features:
- Pairwise preference learning
- KL divergence constraint from original model
- Cosine annealing scheduler
- Validation accuracy tracking
```

### 2. **PPO Fine-tuning** (`training/rl_train_ppo.py`)
```python
# Proximal Policy Optimization - alternative RLHF method
# More stable, uses continuous reward signals
# Higher memory requirements

Key Features:
- Reward model scoring
- Policy optimization with KL penalty
- Score normalization and whitening
- Multiple PPO epochs per sample
```

### 3. **RLHF Pipeline Orchestrator** (`run_rlhf_pipeline.py`)
```bash
# Automated end-to-end pipeline runner
# Guides you through all phases
# Handles dependencies and error checking

Usage:
python run_rlhf_pipeline.py --method dpo    # Quick DPO training
python run_rlhf_pipeline.py --method ppo    # Stable PPO training
python run_rlhf_pipeline.py --quick         # Reduced epochs for testing
```

### 4. **Configuration** (`config.json`)
```json
Complete RLHF configuration including:
- Data paths and settings
- Reward model architecture
- DPO and PPO hyperparameters
- Inference and evaluation settings
```

## Quick Start

### Option 1: Automated Pipeline (Recommended)

```bash
# Install dependencies
pip install -r requirements.txt

# Run complete RLHF pipeline
python run_rlhf_pipeline.py --method dpo

# Launch interactive demo
streamlit run app.py
```

### Option 2: Step-by-Step

```bash
# Step 1: Generate data and load human feedback
python training/generate_dataset.py
python use_real_feedback.py

# Step 2: Train reward model
python training/train_reward.py

# Step 3: Fine-tune LLM (choose one)
python training/rl_train_dpo.py      # Recommended
# OR
python training/rl_train_ppo.py      # Alternative

# Step 4: Launch demo
streamlit run app.py
```

## How RLHF Works

### What Changed?
Previously, your system only **ranked** responses using a reward model. Now it **trains** the model to generate better responses.

### The Process

1. **Generate Responses**
   ```python
   # Base LLM generates multiple responses for each prompt
   responses = llm.generate(prompt, num_responses=3)
   ```

2. **Compute Preference Scores** (DPO approach)
   ```python
   # For each response pair, compute log probability ratio
   log_odds = log_p(response_A) - log_p(response_B)
   
   # Compare against reference model
   ref_log_odds = log_p_ref(response_A) - log_p_ref(response_B)
   
   # DPO loss encourages log_odds > ref_log_odds when A is preferred
   loss = -log_sigmoid(β * (log_odds - ref_log_odds))
   ```

3. **Update Model Parameters**
   ```python
   # Gradient descent on DPO loss
   loss.backward()
   optimizer.step()
   
   # Model learns to assign higher probability to preferred responses
   ```

4. **Repeat for Multiple Epochs**
   ```python
   # Iteratively improve alignment with human preferences
   ```

## Key Algorithms

### DPO (Direct Preference Optimization)
```
Advantages:
✓ Memory efficient (no need to store reference model outputs)
✓ Direct preference learning (no intermediate reward model needed)
✓ Stable training
✓ Simpler to implement

Disadvantages:
✗ Slower convergence than PPO
✗ Less flexible for custom reward models

Recommended for: Most applications, limited hardware
```

### PPO (Proximal Policy Optimization)
```
Advantages:
✓ Uses explicit reward signals from reward model
✓ Faster convergence in some cases
✓ More flexible for complex objectives
✓ Well-studied algorithm

Disadvantages:
✗ Higher memory requirements
✗ More hyperparameters to tune
✗ More complex implementation

Recommended for: High-resource settings, custom reward models
```

## Configuration Guide

### DPO Hyperparameters
```json
{
  "epochs": 3,              // Number of training epochs
  "learning_rate": 5e-6,    // Fine-tuning learning rate (low!)
  "batch_size": 2,          // Preference pairs per batch
  "beta": 0.5               // Temperature for DPO loss
}
```

### PPO Hyperparameters
```json
{
  "learning_rate": 1e-5,
  "batch_size": 4,
  "ppo_epochs": 3,          // Epochs per PPO update
  "kl_penalty": "kl",       // KL divergence penalty
  "init_kl_coef": 0.2       // Initial KL coefficient
}
```

## Understanding the Results

### Reward Model Scores
```
Higher score = Model thinks response is better
Typical range: -0.5 to 0.5 (depends on your data)

Before RLHF: Random responses get random scores
After RLHF: Better responses get consistently higher scores
```

### Preference Accuracy
```
Validation accuracy on unseen preference pairs
Before training: ~50% (random)
After training: 70-85% (successful alignment)

Higher accuracy means reward model better predicts human preferences
```

### RLHF Impact
```
Before RLHF:
- Model generates diverse responses
- Quality varies
- No clear alignment with preferences

After RLHF:
- Model learns to generate preferred-style responses
- More consistent quality
- Better alignment with human values
```
## Model Download

Due to GitHub’s file size limitations, the trained model is hosted externally.

### Download Model

👉 https://drive.google.com/file/d/1QBA7LMXP4EsqDHZgdGLr7b5gIvTgsgeH/view?usp=sharing

---

###Setup Instructions

1. Download the model file
2. Place it in:

```
models/dpo_model/
```

3. Ensure structure:

```
AlignGPT/
├── models/
│   └── dpo_model/
│       └── model.safetensors
```

---

### Notes

* Do not rename the file
* Ensure correct folder path before running
* Required for model inference

## Files Structure

```
AlignGPT/
├── app.py                           # Streamlit demo app
├── run_rlhf_pipeline.py            # ⭐ Main orchestrator script
├── config.json                      # ⭐ RLHF configuration
├── requirements.txt                 # ⭐ Updated dependencies
├── test.py                          # Simple test script
│
├── data/
│   ├── generated_responses.json     # LLM-generated responses
│   ├── human_feedback.csv           # Preference pairs (original + human)
│   └── README.md                    # Data documentation
│
├── models/
│   ├── base_llm.py                  # Flan-T5 wrapper
│   ├── reward_model.py              # Reward model architecture
│   ├── reward_model.pth             # Trained reward model weights
│   ├── dpo_model/                   # ⭐ DPO fine-tuned model
│   └── rlhf_model/                  # ⭐ PPO fine-tuned model
│
├── training/
│   ├── generate_dataset.py          # Generate prompts and responses
│   ├── create_pairs.py              # Create pairwise preference data
│   ├── train_reward.py              # Train reward model
│   ├── rl_train_dpo.py              # ⭐ DPO fine-tuning script
│   └── rl_train_ppo.py              # ⭐ PPO fine-tuning script
│
└── evaluation/
    └── rank_responses.py            # Response ranking and evaluation
```

## Troubleshooting

### Out of Memory
```bash
# If you get CUDA/memory errors:
# Option 1: Use DPO instead of PPO (more memory efficient)
python training/rl_train_dpo.py

# Option 2: Reduce batch size in config.json
"batch_size": 1

# Option 3: Use CPU (slow but works)
export DEVICE=cpu
```

### Low Accuracy
```bash
# If reward model accuracy is low (<55%):
# 1. Check human feedback data quality
python -c "import pandas as pd; df = pd.read_csv('data/human_feedback.csv'); print(df.head())"

# 2. Train for more epochs
# 3. Adjust learning rate
# 4. Use more diverse prompt data
```

### Poor RLHF Results
```bash
# If fine-tuned model doesn't improve:
# 1. Verify reward model is trained
ls -la models/reward_model.pth

# 2. Check human feedback is loaded
python use_real_feedback.py

# 3. Try different learning rates
# 4. Increase number of epochs
```

## Next Steps

### Extending AlignGPT

1. **Custom Reward Model**
   ```python
   # Modify models/reward_model.py to add more layers
   # Train on domain-specific feedback
   # Incorporate additional signals (safety, factuality, etc.)
   ```

2. **Better Base Model**
   ```python
   # Replace google/flan-t5-base with:
   # - google/flan-t5-large (better quality, more memory)
   # - meta-llama/Llama-2-7b (open source, high quality)
   # - mistralai/Mistral-7B (small, efficient)
   ```

3. **Multi-objective RLHF**
   ```python
   # Combine multiple reward signals:
   # - Helpfulness reward model
   # - Harmlessness reward model  
   # - Factuality reward model
   # Weighted sum in loss function
   ```

4. **Continuous Learning**
   ```python
   # Collect user feedback during inference
   # Periodically retrain with new preference data
   # Gradually adapt to specific domain
   ```

## Validation Metrics

Track these during training:

```
1. Reward Model Accuracy
   - Preference pair prediction accuracy
   - Target: > 70%

2. KL Divergence
   - Distance from original model
   - Should stay small (< 0.5)

3. Response Quality
   - Heuristic scoring (length, uniqueness, etc.)
   - Manual evaluation

4. Training Loss
   - Should smoothly decrease
   - DPO loss: typically 0.5-1.5
```

## Performance Benchmarks

Typical results on consumer hardware:

```
DPO Training (Flan-T5-Base):
├─ Data prep: 2-5 min
├─ Reward training: 10-30 min
├─ DPO fine-tuning: 20-40 min
└─ Total: ~1 hour

PPO Training (Flan-T5-Base):
├─ Data prep: 2-5 min
├─ Reward training: 10-30 min
├─ PPO fine-tuning: 1-2 hours
└─ Total: ~2 hours

Memory:
├─ DPO: 4-6 GB VRAM
├─ PPO: 8-12 GB VRAM
└─ CPU-only: Works but slow (~10x slower)
```

## Citation & References

- **DPO Paper**: Direct Preference Optimization (Rafailov et al., 2023)
- **PPO Paper**: Proximal Policy Optimization (Schulman et al., 2017)
- **RLHF**: Learning from Human Preferences (Christiano et al., 2017)
- **Implementation**: Based on Hugging Face TRL library

## License

MIT

## Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review logs in config.json
3. Inspect training data quality
4. Check hardware requirements
