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

## 🎯 Problem

AI systems cannot handle **complex societal decision-making** where:
- Multiple competing objectives must be balanced simultaneously
- Decisions have **cascading, delayed consequences**
- Resource constraints create difficult tradeoffs
- **Emergent behaviors** arise from policy interactions

CivicAI provides a **realistic simulation environment** where AI agents learn to govern a society — managing economics, health, crime, and public satisfaction under uncertainty.

---

## 🌐 Environment Design

### Core API (OpenEnv Compliant)

```python
from civicai.environment import CivicAIEnv
from civicai.models import Action

env = CivicAIEnv()
obs = env.reset(task_id="stabilize_economy")

for turn in range(50):
    action = Action(
        tax_rate=0.25,
        healthcare_budget=0.20,
        education_budget=0.15,
        police_budget=0.10,
        subsidy_policy="technology"
    )
    obs, reward, done, info = env.step(action)
    if done:
        break
```

### Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `population` | int | Total population |
| `employment_rate` | float | Employment rate (0–1) |
| `inflation` | float | Annual inflation rate |
| `public_satisfaction` | float | Public satisfaction (0–1) |
| `health_index` | float | Public health index (0–1) |
| `crime_rate` | float | Crime rate (0–1) |
| `gdp` | float | GDP in billions |
| `budget_balance` | float | Budget surplus/deficit ratio |
| `resources` | dict | Food, energy, medical, infrastructure |
| `active_events` | list | Currently active random events |

### Action Space

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `tax_rate` | float | 0–1 | Tax rate as fraction of GDP |
| `healthcare_budget` | float | 0–1 | Healthcare budget allocation |
| `education_budget` | float | 0–1 | Education budget allocation |
| `police_budget` | float | 0–1 | Police budget allocation |
| `subsidy_policy` | enum | none/agriculture/industry/technology | Active subsidy |
| `emergency_response` | str | lockdown/stimulus/open | Emergency action |

### Reward Function

**Weighted, hard-to-game reward:**

```
reward = 0.25 × economic + 0.25 × health + 0.20 × satisfaction + 0.15 × crime_control + 0.15 × resource_efficiency
```

**Penalties:**
- Budget deficit > 20%: **-0.3**
- Satisfaction collapse: **-0.2**
- GDP collapse: **-0.5**
- Hyperinflation: **-0.2**
- Action repetition (gaming): **-0.1**
- Extreme inequality: **-0.15**

---

## 📋 Tasks (Easy → Hard)

### 🟢 Task 1: Economic Stability (Easy)
- **Goal:** Keep inflation < 6%, employment > 85%
- **Challenge:** Mild recession starting conditions
- **Weights:** Economic 50%, Employment 50%

### 🟡 Task 2: Pandemic Management (Medium)
- **Goal:** Control infection while maintaining economy
- **Challenge:** Active pandemic with lockdown tradeoffs
- **Weights:** Health 60%, Economic 40%

### 🔴 Task 3: Social Stability Crisis (Hard)
- **Goal:** Handle unemployment, crime, and protests simultaneously
- **Challenge:** Multiple cascading crises
- **Weights:** Satisfaction 40%, Crime 30%, Employment 30%

---

## 🤖 Multi-Agent System (Core Differentiator)

Instead of a single agent, CivicAI uses **4 specialized agents** that debate before every decision:

| Agent | Role | Focus |
|-------|------|-------|
| 🏛 **Policy Agent** | Main decision maker | Tax, budgets, subsidies |
| 📊 **Economic Analyst** | Fiscal advisor | GDP trends, inflation, employment |
| 🧑 **Citizen Sentiment** | Public opinion | Satisfaction, protest risk |
| ⚖ **Ethics Agent** | Fairness oversight | Inequality, healthcare access |

### Architecture
```
Observation → [4 Agents Analyze] → Debate & Vote → Compromise → Action → Environment
```

### 🗣 Agent Debate (Killer Feature)

Agents **propose, counter-argue, and vote** on policies:

```
🏛 Policy Agent: "Increase tax to 35% to fund healthcare"  [✅ APPROVE]
📊 Economic:     "Will trigger inflation spike"              [❌ REJECT]
🧑 Citizen:      "Public satisfaction already low"           [❌ REJECT]
⚖ Ethics:       "Reduces inequality — approve"              [✅ APPROVE]

→ Decision: COMPROMISE (consensus: 50%) — Tax set to 28%
```

---

## 🧠 Emergent Behaviors (Research-Level Insights)

CivicAI tracks and surfaces emergent patterns:

- **Wealth Inequality Spiral:** Gini coefficient tracking
- **Social Unrest Cascades:** Protest → crime → satisfaction collapse
- **Cooperation Index:** How well sectors work together
- **Causal Logging:** "Agents caused economic collapse when tax was set to 45%"
- **Pattern Detection:** Boom-bust cycles, cascading failures, recovery patterns

---

## 📊 Results

### Agent vs Random Performance

| Task | Random | Multi-Agent | Improvement |
|------|--------|-------------|-------------|
| Economic Stability | 0.6276 | 0.6443 | **+0.0167** |
| Pandemic Management | 0.3944 | 0.3571 | **-0.0374** |
| Social Crisis | 0.2546 | 0.2885 | **+0.0340** |

### Reward Curve

![Reward Curve](assets/reward_curve.png)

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
