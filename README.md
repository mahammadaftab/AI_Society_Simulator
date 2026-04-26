# 🏛 CivicAI: Multi-Agent Society Decision & Resource Management Environment

> **Train AI agents to manage societal decision-making under uncertainty.**
>
> Government planning • Resource allocation • Crisis response • Economic balancing

[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compatible-06b6d4?style=for-the-badge)](https://github.com/meta-pytorch/OpenEnv)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

## 🏆 OpenEnv Hackathon Submission Links

- 🌐 **Hugging Face Space (Live Environment):** [Insert HF Space URL Here]
- 📝 **Write-up / Blog:** [Read the CivicAI Blog](BLOG.md)
- 📓 **Training Script (Colab):** [CivicAI_Training.ipynb](CivicAI_Training.ipynb) (Includes TRL PPO + Unsloth support)
- 📈 **Training Evidence:** See the [Results](#-results) section below for loss and reward plots.

---

## 🎯 1. The Problem: The Capability Gap

Modern AI agents are primarily trained on text completion, static datasets, or simple video games. While they excel at single-turn instructions, they fail profoundly at **long-horizon planning under uncertainty** and **multi-objective optimization**.

Real-world governance is messy. Every policy decision has:
- **Competing objectives** (e.g., raising taxes funds healthcare but hurts economic growth).
- **Delayed consequences** (e.g., education spending takes years to show results).
- **Cascading failures** (e.g., unemployment → crime → protests → satisfaction collapse).

**CivicAI** bridges this gap. It provides a non-linear, dynamic macro-societal simulator designed specifically to test if LLMs and RL agents can learn to govern without breaking the system.

---

## 🌍 2. The Environment: What Agents See and Do

The agent acts as the governing body of a society of 10 million people over a 50-turn episode (each turn = 1 quarter). 

**What the agent sees (Observation Space):**
- **Demographics & Economy:** Population, GDP, Employment Rate, Inflation.
- **Social Metrics:** Public Satisfaction, Health Index, Crime Rate.
- **Resource Management:** Budget Balance, Food/Energy/Medical Reserves.
- **Events:** Random crises like droughts, pandemics, or recessions.

**What the agent does (Action Space):**
- Sets tax rates and allocates the federal budget (healthcare, education, police).
- Dictates sector subsidies (agriculture, industry, technology).
- Triggers emergency responses (stimulus packages, lockdowns).

**How the agent is rewarded (OpenEnv Rubric System):**
We abandoned a simple 0/1 scalar for a **Hard-to-Game Rubric System**. The agent is rewarded for balancing:
1. **Economic Stability** (Penalizes hyperinflation even if GDP is booming).
2. **Public Health** (Health capacity vs. infection rates).
3. **Social Cohesion** (High satisfaction is penalized if wealth inequality is extreme).
4. **Sustainability** (Penalizes massive deficit spending used to artificially inflate scores).
5. **Crime Control** (Internal security).

---

## 📊 3. The Results: What Changed After Training?

We trained a PyTorch REINFORCE policy against the CivicAI environment to prove end-to-end learnability. The agent was trained on the "Economic Stability" task (fixing a mild recession).

| Task | Random Baseline | RL Agent | Improvement |
|------|--------|-------------|-------------|
| Economic Stability | 0.6360 | 0.7725 (Peak) / 0.5423 (Final) | **+0.1365 (Peak)** |
| Pandemic Management | 0.5494 | 0.5768 | **+0.0274** |
| Social Crisis | 0.4649 | 0.4881 | **+0.0232** |

### Training Reward Curve

![Training Reward Curve and Agent Comparison](assets/reward_curve.png)
*Left: The agent's reward curve over 150 epochs showing policy improvement on the Economic Stability task. Right: Final baseline vs. trained agent performance across all three difficulty tiers on the same axes.*

The results show that the agent initially learns to stabilize the economy significantly better than random actions, peaking at `0.7725`, before experiencing policy degradation (a common challenge in complex continuous control tasks without pre-training).

---

## 💡 4. Why Does It Matter?

**Who would care?**
- **AI Safety Researchers:** To test how agents behave when faced with complex moral tradeoffs (e.g., saving the economy vs. saving lives during a pandemic).
- **RL/Agent Researchers:** It provides a much-needed benchmark for macro-level, delayed-reward systems, moving beyond block-world games.
- **Policy Makers:** As a primitive proving ground for modeling policy impact.

This environment pushes agents out of the "chatbot" paradigm and forces them to become **system managers**.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Server
```bash
uvicorn server.app:app --reload --port 8000
```

### 3. Open Dashboard
Navigate to `http://localhost:8000`

### 4. Run Baseline
```bash
python scripts/baseline_inference.py stabilize_economy
```

### 5. Run Evaluation
```bash
python scripts/evaluate.py
```

### 6. Train (Optional, requires GPU)
```bash
python scripts/train_ppo.py stabilize_economy 100
```

---

## 🐳 Docker

```bash
docker build -t civicai .
docker run -p 8000:8000 civicai
```

---

## 🖥️ Dashboard

The interactive dashboard shows:
- 📊 Live society metrics with animated stats
- 📈 Real-time trend charts (employment, inflation, crime, satisfaction)
- 🗣 Agent debate transcripts with vote indicators
- 📋 Policy decision log with reward tracking
- 🧠 Emergent behavior insights
- 📦 Resource management bars

---

## 📁 Project Structure

```
├── openenv.yaml           # OpenEnv manifest
├── Dockerfile             # Container definition
├── requirements.txt       # Dependencies
├── civicai/               # Core environment
│   ├── models.py          # Pydantic models
│   ├── environment.py     # CivicAIEnv (reset/step/state)
│   ├── simulation.py      # Society simulation engine
│   ├── reward.py          # Weighted reward system
│   ├── tasks.py           # 3 difficulty-tiered tasks
│   └── emergent.py        # Emergent behavior tracker
├── agents/                # Multi-agent system
│   ├── orchestrator.py    # Agent coordinator
│   ├── policy_agent.py    # 🏛 Policy decisions
│   ├── economic_agent.py  # 📊 Economic analysis
│   ├── citizen_agent.py   # 🧑 Citizen sentiment
│   ├── ethics_agent.py    # ⚖ Ethics oversight
│   └── debate.py          # Agent debate system
├── server/
│   └── app.py             # FastAPI server
├── scripts/
│   ├── baseline_inference.py  # LLM & rule-based baselines
│   ├── train_ppo.py           # TRL PPO training
│   └── evaluate.py            # Evaluation & metrics
└── dashboard/             # Interactive UI
    ├── index.html
    ├── index.css
    └── app.js
```

---

## 🏷️ Tags

`openenv` · `multi-agent` · `society-simulation` · `reinforcement-learning` · `resource-management` · `policy-optimization`

---

## 📜 License

MIT License — See [LICENSE](LICENSE) for details.
