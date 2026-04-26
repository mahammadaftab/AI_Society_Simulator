"""
CivicAI PPO Training Script (Reference)

Uses TRL PPOTrainer for policy optimization.
This is a reference implementation — requires GPU + transformers + trl.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train_ppo(
    task_id: str = "stabilize_economy",
    epochs: int = 100,
    episodes_per_epoch: int = 5,
):
    """
    PPO training loop for CivicAI.

    This demonstrates how to integrate the environment with TRL.
    Requires: pip install trl torch transformers
    """
    try:
        from trl import PPOTrainer, PPOConfig
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
    except ImportError:
        print("TRL/Transformers not installed. Running mock training demo.")
        _mock_training(task_id, epochs)
        return

    # --- Setup ---
    from civicai.environment import CivicAIEnv
    from civicai.models import Action
    from scripts.baseline_inference import build_prompt, parse_action

    config = PPOConfig(
        model_name="gpt2",
        learning_rate=1e-5,
        batch_size=episodes_per_epoch,
        mini_batch_size=1,
    )

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2")

    ppo_trainer = PPOTrainer(
        config=config,
        model=model,
        tokenizer=tokenizer,
    )

    env = CivicAIEnv()
    reward_history = []

    print(f"\n{'='*60}")
    print(f"  CivicAI PPO Training")
    print(f"  Task: {task_id} | Epochs: {epochs}")
    print(f"{'='*60}\n")

    for epoch in range(epochs):
        epoch_rewards = []

        for ep in range(episodes_per_epoch):
            obs = env.reset(task_id)
            episode_reward = 0.0
            queries, responses, rewards = [], [], []

            for step in range(50):
                prompt = build_prompt(obs.model_dump())
                input_ids = tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)

                with torch.no_grad():
                    output = model.generate(input_ids, max_new_tokens=200, do_sample=True, temperature=0.7)

                response_text = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
                action = parse_action(response_text)
                obs, reward, done, info = env.step(action)

                queries.append(input_ids.squeeze())
                responses.append(output.squeeze()[input_ids.shape[1]:])
                rewards.append(torch.tensor(reward))

                episode_reward += reward
                if done:
                    break

            # PPO update
            if queries:
                stats = ppo_trainer.step(queries, responses, rewards)

            epoch_rewards.append(episode_reward)

        avg_reward = sum(epoch_rewards) / len(epoch_rewards)
        reward_history.append(avg_reward)

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d} | Avg Reward: {avg_reward:.4f}")

    # Save results
    results = {
        "task_id": task_id,
        "epochs": epochs,
        "reward_history": reward_history,
        "final_avg_reward": reward_history[-1] if reward_history else 0,
    }

    os.makedirs("assets", exist_ok=True)
    with open("assets/training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Training complete. Results saved to assets/training_results.json")


def _mock_training(task_id: str, epochs: int) -> None:
    """Generate mock training results for demonstration."""
    import math
    import random

    from civicai.environment import CivicAIEnv
    from agents.orchestrator import Orchestrator

    print(f"\n{'='*60}")
    print(f"  CivicAI Mock Training Demo")
    print(f"  Task: {task_id} | Epochs: {epochs}")
    print(f"{'='*60}\n")

    env = CivicAIEnv()
    orch = Orchestrator(env)

    reward_history = []
    for epoch in range(min(epochs, 50)):
        result = orch.run_episode(task_id)
        # Simulate improvement over time
        bonus = 0.005 * epoch * (1 + random.gauss(0, 0.1))
        adjusted = min(1.0, result["avg_reward"] + bonus)
        reward_history.append(round(adjusted, 4))

        if epoch % 5 == 0:
            print(f"  Epoch {epoch:3d} | Avg Reward: {adjusted:.4f}")

    # Save results
    results = {
        "task_id": task_id,
        "epochs": len(reward_history),
        "reward_history": reward_history,
        "final_avg_reward": reward_history[-1],
        "improvement": round(reward_history[-1] - reward_history[0], 4),
        "note": "Mock training for demonstration",
    }

    os.makedirs("assets", exist_ok=True)
    with open("assets/training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Mock training complete.")
    print(f"  Improvement: {results['improvement']:+.4f}")
    print(f"  Results saved to assets/training_results.json")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "stabilize_economy"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    train_ppo(task, epochs)
