# dqn_cartpole.py
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Environment
# -------------------------------
env = gym.make("CartPole-v1",render_mode='rgb_array')
state_dim = env.observation_space.shape[0]  # 4
action_dim = env.action_space.n             # 2

# -------------------------------
# Q-Network
# -------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.net(x)

policy_net = QNetwork(state_dim, action_dim).to(device)
target_net = QNetwork(state_dim, action_dim).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

# -------------------------------
# Replay Buffer
# -------------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(states, dtype=torch.float32).to(device),
            torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(device),
            torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(device),
            torch.tensor(next_states, dtype=torch.float32).to(device),
            torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(device),
        )

    def __len__(self):
        return len(self.buffer)

buffer = ReplayBuffer(10000)

# -------------------------------
# Hyperparameters
# -------------------------------
gamma = 0.99
lr = 5e-4
batch_size = 64
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.990
num_episodes = 500
tau = 0.005  # for soft target updates

optimizer = optim.Adam(policy_net.parameters(), lr=lr)

# -------------------------------
# Action selection
# -------------------------------
def select_action(state, epsilon):
    if random.random() < epsilon:
        return env.action_space.sample()
    else:
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = policy_net(state)
        return q_values.argmax().item()

# -------------------------------
# Soft target update
# -------------------------------
def soft_update(policy_net, target_net, tau):
    for target_param, policy_param in zip(target_net.parameters(), policy_net.parameters()):
        target_param.data.copy_(tau * policy_param.data + (1.0 - tau) * target_param.data)

# -------------------------------
# Optimization step
# -------------------------------
def optimize():
    if len(buffer) < batch_size:
        return

    states, actions, rewards, next_states, dones = buffer.sample(batch_size)

    # Current Q values
    q_values = policy_net(states).gather(1, actions)

    # Target Q values
    with torch.no_grad():
        next_q_values = target_net(next_states).max(1)[0].unsqueeze(1)
        target = rewards + gamma * next_q_values * (1 - dones)

    # Huber loss for stability
    loss = nn.SmoothL1Loss()(q_values, target)

    optimizer.zero_grad()
    loss.backward()
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
    optimizer.step()

    # Soft update target network
    soft_update(policy_net, target_net, tau)

# -------------------------------
# Training loop
# -------------------------------
for episode in range(1, num_episodes + 1):

    state, _ = env.reset()
    total_reward = 0
    done = False

    while not done:
        action = select_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        buffer.push(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward

        optimize()

    # Decay epsilon
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    print(f"Episode {episode:03d} | Reward: {total_reward:03.0f} | Epsilon: {epsilon:.3f}")
