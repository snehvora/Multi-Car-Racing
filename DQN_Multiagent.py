import gym
import gym_multi_car_racing
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import imageio
import matplotlib.pyplot as plt
import os

# Folder setup
os.makedirs("DQN_Multiagent/outputs/DQN_Video/car1", exist_ok=True)
os.makedirs("DQN_Multiagent/outputs/DQN_Video/car2", exist_ok=True)
os.makedirs("DQN_Multiagent/outputs/DQN_Weights", exist_ok=True)
os.makedirs("DQN_Multiagent/outputs/DQN_Graphs", exist_ok=True)

# Environment setup
NUM_AGENTS = 2
env = gym.make(
    "MultiCarRacing-v0", 
    num_agents=NUM_AGENTS, 
    direction='CCW', 
    use_random_direction=True, 
    backwards_flag=True, 
    h_ratio=0.25, 
    use_ego_color=False
)

ACTION_MAP = [
    np.array([ 0.0,  0.0, 0.0]),
    np.array([ 0.0,  1.0, 0.0]),
    np.array([ 0.0,  0.0, 0.8]),
    np.array([-1.0,  0.0, 0.0]),
    np.array([ 1.0,  0.0, 0.0]),
]
N_ACTIONS = len(ACTION_MAP)

gamma = 0.99
lr = 1e-4
buffer_size = 100000
batch_size = 64
epsilon_start = 1.0
epsilon_end = 0.01
epsilon_decay = 50000
target_update_freq = 1000
max_episodes = 1000
max_steps = 1000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states), 
            np.array(actions), 
            np.array(rewards, dtype=np.float32), 
            np.stack(next_states), 
            np.array(dones, dtype=np.uint8)
        )
    def __len__(self):
        return len(self.buffer)

class DQN(nn.Module):
    def __init__(self, input_channels, n_actions):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )
    def forward(self, x):
        return self.net(x / 255.0)

agents = []
buffers = []
epsilons = []
for _ in range(NUM_AGENTS):
    policy_net = DQN(input_channels=3, n_actions=N_ACTIONS).to(device)
    target_net = DQN(input_channels=3, n_actions=N_ACTIONS).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    buffer = ReplayBuffer(buffer_size)
    agents.append((policy_net, target_net, optimizer))
    buffers.append(buffer)
    epsilons.append(epsilon_start)

def select_action(state, policy_net, epsilon):
    if random.random() < epsilon:
        return random.randrange(N_ACTIONS)
    else:
        state_v = torch.tensor(state, dtype=torch.float32).permute(2,0,1).unsqueeze(0).to(device)
        q_vals = policy_net(state_v)
        return int(q_vals.argmax().item())

# Track rewards for graphing
reward_history = [[] for _ in range(NUM_AGENTS)]
step_history = []

total_steps = 0
for episode in range(max_episodes):
    obs = env.reset()
    episode_rewards = np.zeros(NUM_AGENTS, dtype=np.float32)
    frames_car1 = []
    frames_car2 = []
    render = episode % 10 == 0

    for step in range(max_steps):
        actions_idx = [select_action(obs[i], agents[i][0], epsilons[i]) for i in range(NUM_AGENTS)]
        cont_actions = np.stack([ACTION_MAP[a] for a in actions_idx], axis=0)
        next_obs, rewards, done, _ = env.step(cont_actions)

        if render:
            frames = env.render(mode='rgb_array')
            frames_car1.append(frames[0])
            frames_car2.append(frames[1])

        for i in range(NUM_AGENTS):
            buffers[i].push(obs[i], actions_idx[i], rewards[i], next_obs[i], done)
            episode_rewards[i] += rewards[i]
        obs = next_obs
        total_steps += 1

        for i in range(NUM_AGENTS):
            policy_net, target_net, optimizer = agents[i]
            buf = buffers[i]
            epsilons[i] = max(epsilon_end, epsilon_start - total_steps / epsilon_decay)
            if len(buf) < batch_size:
                continue
            states, actions, rewards_batch, next_states, dones = buf.sample(batch_size)
            states_v = torch.tensor(states, dtype=torch.float32).permute(0,3,1,2).to(device)
            next_states_v = torch.tensor(next_states, dtype=torch.float32).permute(0,3,1,2).to(device)
            actions_v = torch.tensor(actions, dtype=torch.int64).to(device)
            rewards_v = torch.tensor(rewards_batch).to(device)
            dones_v = torch.tensor(dones, dtype=torch.uint8).to(device)

            q_vals = policy_net(states_v).gather(1, actions_v.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                next_q = target_net(next_states_v).max(1)[0]
                targets = rewards_v + gamma * next_q * (1 - dones_v)
            loss = nn.MSELoss()(q_vals, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if total_steps % target_update_freq == 0:
                target_net.load_state_dict(policy_net.state_dict())

        if done:
            break

    print(f"Episode {episode+1}: Rewards: {episode_rewards}")
    
    for i in range(NUM_AGENTS):
        reward_history[i].append(episode_rewards[i])
    
    if render:
        video_path_car1 = f"DQN_Multiagent/outputs/DQN_Video/car1/render_car1_ep{episode+1}.mp4"
        video_path_car2 = f"DQN_Multiagent/outputs/DQN_Video/car2/render_car2_ep{episode+1}.mp4"
        imageio.mimsave(video_path_car1, frames_car1, fps=30)
        print(f"Saved render to {video_path_car1}")
        imageio.mimsave(video_path_car2, frames_car2, fps=30)
        print(f"Saved render to {video_path_car2}")

    if (episode+1) % 10 == 0:
        step_history.append(total_steps)
        plt.figure()
        for i in range(NUM_AGENTS):
            plt.plot(step_history, [np.mean(reward_history[i][max(0, ep-9):ep+1]) for ep in range(9, episode+1, 10)], label=f"Agent {i}")
        plt.xlabel("Steps")
        plt.ylabel("Avg Return (10 eps)")
        plt.title("Agent Performance")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"DQN_Multiagent/outputs/DQN_Graphs/avg_return_ep{episode+1}.png")
        plt.close()

for i, (policy_net, _, _) in enumerate(agents):
    torch.save(policy_net.state_dict(), f"DQN_Multiagent/outputs/DQN_Weights/dqn_agent_{i}.pth")
print("Training complete.")
