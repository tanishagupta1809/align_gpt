#!/usr/bin/env python3
"""
AlignGPT - Complete RLHF Pipeline Orchestrator
Guides users through the entire RLHF training process
"""

import os
import subprocess
import sys
import json
import argparse
from pathlib import Path

class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_header(text):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text:^70}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*70}{Colors.ENDC}\n")

def print_step(num, text):
    print(f"{Colors.OKBLUE}{Colors.BOLD}Step {num}: {text}{Colors.ENDC}")

def print_success(text):
    print(f"{Colors.OKGREEN}✓ {text}{Colors.ENDC}")

def print_warning(text):
    print(f"{Colors.WARNING}⚠ {text}{Colors.ENDC}")

def print_error(text):
    print(f"{Colors.FAIL}✗ {text}{Colors.ENDC}")

def file_exists(path):
    return Path(path).exists()

def run_command(cmd, description):
    """Run shell command and report status"""
    print(f"\n{Colors.OKCYAN}Running: {description}...{Colors.ENDC}")
    print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent))
    
    if result.returncode == 0:
        print_success(description)
        return True
    else:
        print_error(f"{description} failed!")
        return False

def main():
    parser = argparse.ArgumentParser(description="AlignGPT RLHF Pipeline")
    parser.add_argument("--skip-data-prep", action="store_true", help="Skip data preparation steps")
    parser.add_argument("--skip-reward", action="store_true", help="Skip reward model training")
    parser.add_argument("--method", choices=["dpo", "ppo"], default="dpo", help="RLHF method (dpo=faster, ppo=more stable)")
    parser.add_argument("--quick", action="store_true", help="Quick run with reduced data/epochs")
    
    args = parser.parse_args()
    
    print_header("AlignGPT - RLHF Pipeline Orchestrator")
    
    print(f"""
This script guides you through the complete RLHF training pipeline:

{Colors.OKGREEN}Phase 1: Data Preparation{Colors.ENDC}
  • Generate or load prompts
  • Create pairwise preference data with human feedback
  
{Colors.OKGREEN}Phase 2: Reward Model Training{Colors.ENDC}
  • Train reward model on preference pairs
  • Evaluate reward model accuracy
  
{Colors.OKGREEN}Phase 3: RLHF Fine-tuning{Colors.ENDC}
  • Fine-tune base LLM using trained reward model
  • Use {Colors.BOLD}{args.method.upper()}{Colors.ENDC} algorithm
  
{Colors.OKGREEN}Phase 4: Evaluation & Inference{Colors.ENDC}
  • Launch interactive demo with Streamlit
  • Compare original vs fine-tuned models
    """)
    
    # =====================
    # PHASE 1: DATA PREP
    # =====================
    if not args.skip_data_prep:
        print_header("Phase 1: Data Preparation")
        
        print_step(1, "Generating dataset from base LLM")
        
        if not file_exists("data/generated_responses.json"):
            if not run_command([sys.executable, "training/generate_dataset.py"], 
                             "Generate responses"):
                print_warning("Using default prompts instead")
        else:
            print_success("Generated responses already exist")
        
        print_step(2, "Loading human feedback")
        
        if not file_exists("data/human_feedback.csv"):
            print(f"\n{Colors.OKCYAN}Loading real human feedback from Stanford SHP dataset...{Colors.ENDC}")
            if not run_command([sys.executable, "use_real_feedback.py"], 
                             "Load human feedback"):
                print_warning("Falling back to synthetic pairwise data")
                run_command([sys.executable, "training/create_pairs.py"], 
                           "Create synthetic pairs")
        else:
            print_success("Human feedback already exists")
        
        print(f"\n{Colors.OKGREEN}Data preparation complete!{Colors.ENDC}")
    
    # =====================
    # PHASE 2: REWARD MODEL
    # =====================
    if not args.skip_reward:
        print_header("Phase 2: Reward Model Training")
        
        print_step(3, "Training reward model on preference pairs")
        
        if not file_exists("models/reward_model.pth"):
            if not run_command([sys.executable, "training/train_reward.py"], 
                             "Train reward model"):
                print_error("Reward model training failed!")
                sys.exit(1)
        else:
            print_success("Reward model already trained")
        
        print(f"\n{Colors.OKGREEN}Reward model ready!{Colors.ENDC}")
    
    # =====================
    # PHASE 3: RLHF TRAINING
    # =====================
    print_header(f"Phase 3: RLHF Fine-tuning ({args.method.upper()})")
    
    print_step(4, f"Fine-tuning base LLM using {args.method.upper()}")
    
    if args.method == "dpo":
        method_file = "training/rl_train_dpo.py"
        output_model = "models/dpo_model"
    else:
        method_file = "training/rl_train_ppo.py"
        output_model = "models/rlhf_model"
    
    if not file_exists(output_model):
        if not run_command([sys.executable, method_file], 
                         f"RLHF {args.method.upper()} Training"):
            print_error("RLHF training failed!")
            sys.exit(1)
    else:
        print_success(f"{args.method.upper()}-fine-tuned model already exists")
    
    print(f"\n{Colors.OKGREEN}RLHF training complete!{Colors.ENDC}")
    
    # =====================
    # PHASE 4: INFERENCE
    # =====================
    print_header("Phase 4: Evaluation & Inference")
    
    print(f"""
{Colors.OKGREEN}✓ Training pipeline complete!{Colors.ENDC}

{Colors.BOLD}Available Models:{Colors.ENDC}
  1. {Colors.OKBLUE}google/flan-t5-base{Colors.ENDC} - Original base model
  2. {Colors.OKBLUE}models/dpo_model{Colors.ENDC} - DPO fine-tuned (if available)
  3. {Colors.OKBLUE}models/rlhf_model{Colors.ENDC} - PPO fine-tuned (if available)

{Colors.BOLD}Next Steps:{Colors.ENDC}

{Colors.OKCYAN}Option 1: Launch Interactive Demo{Colors.ENDC}
  $ streamlit run app.py
  
  This opens a web interface where you can:
  • Enter prompts
  • See responses from fine-tuned model
  • View reward scores for each response
  
{Colors.OKCYAN}Option 2: Command-line Evaluation{Colors.ENDC}
  $ python evaluation/rank_responses.py
  
  Interactive CLI for ranking model responses
  
{Colors.OKCYAN}Option 3: Run Tests{Colors.ENDC}
  $ python test.py
  
  Simple test of LLM generation

{Colors.BOLD}Key Improvements from RLHF:{Colors.ENDC}
  • Base model is fine-tuned to generate higher-quality responses
  • Reward model guides LLM toward human-preferred outputs
  • Iterative process improves alignment with human preferences
  • Generated responses should be more coherent and informative
    """)
    
    # Ask if user wants to launch app
    try:
        response = input(f"\n{Colors.BOLD}Would you like to launch the Streamlit app? (y/n): {Colors.ENDC}")
        if response.lower() in ['y', 'yes']:
            print(f"\n{Colors.OKGREEN}Launching Streamlit app...{Colors.ENDC}")
            subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    except KeyboardInterrupt:
        print(f"\n{Colors.WARNING}Exiting...{Colors.ENDC}")

if __name__ == "__main__":
    main()
