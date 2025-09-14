# 🚗 Reinforcement Learning for Car Racing

## 📌 Project Overview
This project applies **Deep Reinforcement Learning (RL)** techniques to the classic **CarRacing-v2** environment and a **multi-agent racing environment**.  
The goal was to explore how RL agents can learn to drive competitively in single-agent and multi-agent settings, balancing **speed, control, and strategy**.

---

## 🎯 Objectives
- Implement RL agents in **single-agent** and **multi-agent** racing environments.
- Compare the performance of **DQN (Deep Q-Network)** and **PPO (Proximal Policy Optimization)**.
- Analyze how **reward design** impacts behavior in competitive multi-agent setups.
- Replicate and extend results from the research paper:  
  [Self-Driving Car Racing: Application of Deep Reinforcement Learning (arXiv:2410.22766v1)](https://arxiv.org/html/2410.22766v1)

---

## 🛠️ Environments
- **Single-agent**: [CarRacing-v2 (Gymnasium)](https://gymnasium.farama.org/environments/box2d/car_racing/)  
  - Agent receives **stacked grayscale frames (84x84x4)** as input.  
  - Outputs discrete actions: accelerate, brake, steer left, steer right, no-op.  

- **Multi-agent**: [Multi-Car Racing](https://github.com/igilitschenski/multi_car_racing)  
  - Two cars race independently with **RGB image observations (96x96x3)**.  
  - Each agent receives its own rewards.  

---

## 📐 MDP Formulation
- **States (S):** Raw image frames (grayscale stacked or RGB).  
- **Actions (A):** Discrete actions (accelerate, brake, steer left/right, no-op).  
- **Transition (P):** Implicit in simulator.  
- **Rewards (R):**  

### Single-agent
- `-0.1` per frame (time penalty)  
- `+1000/N` per tile visited (progress)  
- `-100` if off-track (penalty)  

### Multi-agent
- `-0.1` per frame  
- `+1000/N` for the **leading car** per tile visited  
- `+500/N` for the **trailing car** per tile visited  
- `-100` if off-track  

---

## 🤖 Algorithms
### 1. Deep Q-Network (DQN)
- Suitable for **discrete actions** and high-dimensional image inputs.  
- Used in both single-agent and multi-agent setups.  
- Variants explored:  
  - Standard CNN-based DQN  
  - ResNet transfer learning  
  - LSTM-ResNet hybrid  

### 2. Proximal Policy Optimization (PPO)
- Applied to single-agent racing.  
- Policy gradient method, directly learning the mapping from states → actions.  
- Compared against DQN for performance and stability.  

---

## 🧪 Experiments

### Single-Agent DQN
- **Training:** 2.5M steps (~15 hours, CPU)  
- **Avg. return:** ~800 (5 eval episodes)  
- **Notes:** Performance matched published results. Frame stacking critical for temporal awareness.  

### Single-Agent PPO
- **Training:** 300K steps (~12 hours, CPU)  
- **Avg. return:** ~500  
- **Notes:** Faster initial learning, smoother curves, but plateaued early.  

### Multi-Agent DQN
- **Training:** 1000 episodes (~52 hours, CPU)  
- **Avg. rewards:** Agent 0 ~400, Agent 1 ~380  
- **Notes:** Agents learned to race independently. Some conflicts arose due to competing rewards.  

---

## 📊 Key Findings
- **State representation** (frame stacking) is essential for good performance.  
- **DQN vs PPO trade-off:**  
  - DQN: More sample-efficient, higher final performance, but unstable.  
  - PPO: Smoother and stable, but lower peak performance.  
- **Multi-agent racing** highlights the importance of **reward shaping**—without careful design, agents either stall or race chaotically.  

---

## ⚡ Challenges
- Long training times on CPU-only hardware (Apple M1, 16GB RAM).  
- DQN instability (oscillating Q-values) → mitigated with replay buffers & target networks.  
- Reward design required tuning to balance progress, penalties, and competition.  

---

## 📦 Tech Stack
- **Language:** Python 3.8  
- **Libraries:** Gymnasium, PyTorch, Stable Baselines3, OpenCV, NumPy, Matplotlib  
- **Hardware:** Apple M1 (CPU only, no GPU)  

---

## 📚 References
- Paper: [Self-Driving Car Racing: Application of Deep RL](https://arxiv.org/html/2410.22766v1)  
- Environments:  
  - [CarRacing-v2 (Gymnasium)](https://gymnasium.farama.org/environments/box2d/car_racing/)  
  - [Multi-Car Racing Repo](https://github.com/igilitschenski/multi_car_racing)  

---

## 📌 Conclusion
This project demonstrated how RL agents can learn to drive competitively in racing environments:  
- **DQN** provides strong performance with careful tuning.  
- **PPO** offers stability but limited final performance.  
- **Multi-agent setups** expose the complexities of competition and reward design.  

Future work could involve scaling training on GPU/cloud, experimenting with cooperative racing rewards, or extending to continuous control algorithms (e.g., SAC, TD3).  
