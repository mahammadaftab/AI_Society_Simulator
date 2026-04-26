"""
CivicAI TRL PPO Training Pipeline

Trains an LLM Policy Agent using HuggingFace TRL (Transformer Reinforcement Learning).
The agent receives the environment state as a text prompt and generates a JSON action.
PPO optimizes the LLM based on the simulation reward.
"""

import os
import json
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from transformers import AutoTokenizer
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

from civicai.environment import CivicAIEnv
from civicai.models import Action, SubsidyPolicy

# Configuration
MODEL_NAME = "gpt2" # Use a small model for fast prototyping; replace with Llama-3-8B for prod
STEPS = 50
BATCH_SIZE = 4
PPO_EPOCHS = 10

def format_observation_prompt(obs_dict: dict) -> str:
    """Convert numerical state into an LLM prompt."""
    prompt = f"""
    You are the Policy Maker for CivicAI.
    Current Economy: GDP ${obs_dict['gdp']:.1f}B (Inflation: {obs_dict['inflation']:.1%})
    Public Satisfaction: {obs_dict['public_satisfaction']:.1%}
    Employment: {obs_dict['employment_rate']:.1%}
    Health Index: {obs_dict['health_index']:.1%}
    Crime Rate: {obs_dict['crime_rate']:.1%}
    
    Output a JSON action with keys: tax_rate (0-1), health_budget (0-1), edu_budget (0-1), police_budget (0-1), subsidy (none/agriculture/industry/technology).
    Action:
    """
    return prompt.strip()

def parse_llm_action(text: str) -> Action:
    """Extract and parse JSON from the LLM output."""
    try:
        # Find JSON block
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            data = json.loads(text[start:end+1])
            return Action(
                tax_rate=max(0.01, min(0.99, float(data.get("tax_rate", 0.25)))),
                healthcare_budget=max(0.01, min(0.99, float(data.get("health_budget", 0.20)))),
                education_budget=max(0.01, min(0.99, float(data.get("edu_budget", 0.15)))),
                police_budget=max(0.01, min(0.99, float(data.get("police_budget", 0.10)))),
                subsidy_policy=SubsidyPolicy(data.get("subsidy", "none")),
                emergency_response="none"
            )
    except Exception:
        pass
        
    # Fallback random action if parsing fails
    return Action(
        tax_rate=random.uniform(0.2, 0.4),
        healthcare_budget=random.uniform(0.1, 0.3),
        education_budget=random.uniform(0.1, 0.2),
        police_budget=random.uniform(0.05, 0.15),
        subsidy_policy=SubsidyPolicy.NONE
    )

def train_ppo():
    print(f"Initializing TRL PPO Pipeline with model: {MODEL_NAME}")
    
    # Initialize Environment
    env = CivicAIEnv()
    
    # Initialize Models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = PPOConfig(
        model_name=MODEL_NAME,
        learning_rate=1.41e-5,
        batch_size=BATCH_SIZE,
        mini_batch_size=1,
        gradient_accumulation_steps=1,
    )
    
    model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name).to(device)
    ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(config.model_name).to(device)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    ppo_trainer = PPOTrainer(config, model, ref_model, tokenizer)
    
    generation_kwargs = {
        "min_length": -1,
        "top_k": 0.0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": tokenizer.eos_token_id,
        "max_new_tokens": 50
    }
    
    reward_history = []
    baseline_rewards = []
    
    # Baseline Eval
    print("Computing Random Baseline...")
    for _ in range(3):
        env.reset()
        ep_reward = 0
        for _ in range(STEPS):
            _, r, done, _ = env.step(parse_llm_action("")) # Forces fallback
            ep_reward += r
            if done: break
        baseline_rewards.append(ep_reward / STEPS)
    baseline_avg = sum(baseline_rewards)/len(baseline_rewards)
    print(f"Baseline Avg Step Reward: {baseline_avg:.4f}")

    # Training Loop
    print(f"Starting Training for {PPO_EPOCHS} epochs...")
    for epoch in range(PPO_EPOCHS):
        obs = env.reset()
        epoch_rewards = []
        
        for step in tqdm(range(STEPS), desc=f"Epoch {epoch+1}/{PPO_EPOCHS}"):
            # 1. State to Prompt
            prompt = format_observation_prompt(obs.model_dump())
            query_tensor = tokenizer.encode(prompt, return_tensors="pt").to(device)[0]
            
            # 2. Generate Action
            response_tensor = ppo_trainer.generate(query_tensor.unsqueeze(0), **generation_kwargs)
            response_text = tokenizer.decode(response_tensor[0][len(query_tensor):])
            
            action = parse_llm_action(response_text)
            
            # 3. Environment Step
            obs, reward, done, info = env.step(action)
            epoch_rewards.append(reward)
            
            # 4. PPO Update
            reward_tensor = torch.tensor([reward], dtype=torch.float).to(device)
            stats = ppo_trainer.step([query_tensor], [response_tensor[0][len(query_tensor):]], [reward_tensor])
            
            if done:
                break
                
        avg_ep_reward = sum(epoch_rewards) / len(epoch_rewards)
        reward_history.append(avg_ep_reward)
        print(f"  Epoch {epoch+1} Avg Reward: {avg_ep_reward:.4f}")

    # Plot Results
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0a0e1a')
    ax.set_facecolor('#111827')
    
    ax.plot(reward_history, color='#10b981', linewidth=2, label='TRL PPO Agent')
    ax.axhline(y=baseline_avg, color='#ef4444', linestyle='--', label='Random Baseline')
    ax.set_title('Agentic AI PPO Training Curve', color='white')
    ax.set_xlabel('Epochs', color='#94a3b8')
    ax.set_ylabel('Avg Step Reward [0-1]', color='#94a3b8')
    ax.legend()
    
    os.makedirs("assets", exist_ok=True)
    plt.savefig('assets/reward_curve.png', dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    print("Saved training curve to assets/reward_curve.png")

if __name__ == "__main__":
    train_ppo()
