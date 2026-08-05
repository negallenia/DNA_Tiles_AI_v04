import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque, Counter
from torch import tensor

# Import tile assembly model and agent
from tile_assembly_ktam import TileAssemblyModel, TileAgent

# Import tile set and target grid for sorting task; fall back gracefully when no EA run exists yet
try:
    from valid_dict.tiles_ea_4bit import input_bits, tile_set, target_grid
except ImportError:
    input_bits, tile_set, target_grid = [0, 1, 1, 0], [], []

from fitness_primitives import score_correctness, score_output_fill

# name according to dict, easier to retrain later or evaluate
save_path = 'trained_models/dqn_tile_assembly_model_v2.1_EA_05_10.pth'

# ============================================================
# Changes in this model from base EA_05
# ============================================================

# gamma 0.995, batch size 128, memory size 50000, epsilon decay 0.995 model_v2.1_EA_05_000
# gamma 0.995, batch size 64, memory size 50000, epsilon decay 0.995 model_v2.1_EA_05_2, tried batch 256 was worse
# soup attempts from 50-> 10000, more MonteCarlo tries might show better result model_v2.1_EA_05_21 (changed nothing)
# batch 64->128, gamma 0.995->0.997 model_v2.1_EA_05_3 tried gamma 0.995->0.994 was worse
# adding double DQN part: model_v2.1_EA_05_4, on base model_v2.1_EA_05
# adding Dueling dDQN part: model_v2.1_EA_05_5, on base model_v2.1_EA_05 173.35 max reward
# change layers 1024->512 model_v2.1_EA_05_6 a bit worse than 05_5 and has a sink iat the end of training
# epsilon 0.995->0.999 model_v2.1_EA_05_7, on base model_v2.1_EA_05_5
# seed 2026->2020 model_v2.1_EA_05_8, on base model_v2.1_EA_05_5 best eval (18/20) but lower max reward in training (172.5)
# seed 2026->2030 model_v2.1_EA_05_9, on base model_v2.1_EA_05_5 (not good)
# back to best performing params from 05_8 and with dict 02: model_v2.1_EA_05_9, on base model_v2.1_EA_05_5, seed 2020, gamma 0.995, batch size 128, memory size 50000, epsilon decay 0.995, soup attempts 10000
# the result with 02 dict was bad (no structure built right)
# try with dict 03 model_v2.1_EA_05_10, on base model_v2.1_EA_05_5, seed 2020, gamma 0.995, batch size 128, memory size 50000, epsilon decay 0.995, soup attempts 10000, dict 03 (same as 02 but with more concentration for some tiles), result is bad (no structure built right)
# early stop, stuck on 169.7
# try again with dict 06 
# 

# ============================================================
# Tile Assembly Environment
# ============================================================
class TileAssemblyEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, width=len(input_bits)+2, height=len(input_bits), max_steps=200,
                 input_bits=None, ktam_equil_steps=5):
        super().__init__()

        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.ktam_equil_steps = ktam_equil_steps
        self.input_bits = input_bits or [random.choice([0, 1]) for _ in range(4)]

        self.tile_set = tile_set
        self.non_seed_tiles = [t for t in tile_set if not t["name"].startswith("Seed")]
        self._tile_name_to_idx = {t["name"]: i for i, t in enumerate(self.tile_set)}
        # pre-compute each non-seed tile's W-glue bit for fast valid_actions checks
        self._tile_w_bit = {
            t["name"]: self._glue_bit(t["glues"].get("W", (None,))[0])
            for t in self.non_seed_tiles
        }

        self.n_place_actions = len(self.non_seed_tiles) * width * height
        self.STOP_ACTION = self.n_place_actions

        self.action_space = spaces.Discrete(self.n_place_actions + 1)
        # 2-channel obs: channel 0 = tile index, channel 1 = E-glue bit value
        self.observation_space = spaces.Box(
            low=0, high=max(len(tile_set), 3), shape=(2, height, width), dtype=np.int32
        )

        self.reset()

    # --------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.soup = {t["name"]: 10000 for t in self.non_seed_tiles}

        self.model = TileAssemblyModel(
            width=self.width,
            height=self.height,
            tile_set=self.tile_set,
            soup=self.soup.copy(),
            input_bits=self.input_bits,
            max_steps=self.max_steps,
        )

        self.step_count = 0
        return self._get_observation(), {}

    # --------------------------------------------------------
    def valid_actions(self):
        return self.valid_actions_from_model(self.model)

    @staticmethod
    def _glue_bit(glue_name):
        """Map a glue name to its bit value: 0=none, 1=carries bit-0, 2=carries bit-1."""
        if not glue_name:
            return 0
        if glue_name.endswith("_b0") or glue_name == "Out0_E":
            return 1
        if glue_name.endswith("_b1") or glue_name == "Out1_E":
            return 2
        return 0

    # --------------------------------------------------------
    def valid_actions_from_model(self, model):
        """Only rightward growth; tile W-glue must match left neighbor E-glue."""
        valid = []
        for ti, tile in enumerate(self.non_seed_tiles):
            w_bit = self._tile_w_bit[tile["name"]]
            for y in range(self.height):
                for x in range(1, self.width):  # x=0 is the seed column
                    if not model.grid.is_cell_empty((x, y)):
                        continue
                    left = model.grid.get_cell_list_contents([(x - 1, y)])
                    if not left:
                        continue
                    left_e_bit = self._glue_bit(left[0].glues.get("E", (None,))[0])
                    if w_bit != left_e_bit:
                        continue
                    valid.append(ti * self.width * self.height + y * self.width + x)
        if not valid:
            valid.append(self.STOP_ACTION)
        return valid

    # --------------------------------------------------------
    def valid_actions_from_observation(self, obs):
        """obs shape (2, H, W): channel 0 = tile idx, channel 1 = E-glue bit."""
        tile_ch  = obs[0]
        eglue_ch = obs[1]
        occupied = tile_ch != 0
        valid = []
        for ti, tile in enumerate(self.non_seed_tiles):
            w_bit = self._tile_w_bit[tile["name"]]
            for y in range(self.height):
                for x in range(1, self.width):
                    if occupied[y, x]:
                        continue
                    if not occupied[y, x - 1]:
                        continue
                    if w_bit != eglue_ch[y, x - 1]:
                        continue
                    valid.append(ti * self.width * self.height + y * self.width + x)
        if not valid:
            valid.append(self.STOP_ACTION)
        return valid

    # --------------------------------------------------------
    def step(self, action):
        valid = self.valid_actions()

        if action not in valid:
            return self._get_observation(), -10.0, True, False, {}

        if action == self.STOP_ACTION:
            reward = self._terminal_reward()
            return self._get_observation(), reward, True, False, {}

        tile_idx = action // (self.width * self.height)
        pos_idx = action % (self.width * self.height)
        x, y = pos_idx % self.width, pos_idx // self.width

        tile_name = self.non_seed_tiles[tile_idx]["name"]
        tile_type = self.model.tile_types_by_name[tile_name]

        new_tile = TileAgent(
            self.model.tile_id,
            self.model,
            tile_name,
            tile_type["glues"],
        )

        self.model.grid.place_agent(new_tile, (x, y))
        self.model.tile_agents.add(new_tile)
        self.model.tile_id += 1

        # compute placement reward before kTAM equilibration
        reward = self._calculate_reward(new_tile)

        # let kTAM physics equilibrate; tiles can detach if weakly bonded
        for _ in range(self.ktam_equil_steps):
            self.model.step()
        self.model.running = True   # restore episode control after equilibration
        self.model.idle_steps = 0

        self.step_count += 1
        terminated = self.step_count >= self.max_steps

        if terminated or len(self.valid_actions()) == 1:
            reward += self._terminal_reward()
            terminated = True

        return self._get_observation(), reward, terminated, False, {}


    

    # --------------------------------------------------------
    def _get_observation(self):
        tile_ch  = np.zeros((self.height, self.width), dtype=np.int32)
        eglue_ch = np.zeros((self.height, self.width), dtype=np.int32)
        for agent in self.model.tile_agents:
            x, y = agent.pos
            tile_ch[y, x]  = self._tile_name_to_idx.get(agent.tile_type, 0)
            eglue_ch[y, x] = self._glue_bit(agent.glues.get("E", (None,))[0])
        return np.stack([tile_ch, eglue_ch], axis=0)

    # --------------------------------------------------------
    def _glue_energy_of_tile(self, tile):
        x, y = tile.pos
        energy = 0.0
        glue_interactions = []  # Track glue interactions for this tile

        for dx, dy, d_from, d_to in [
            (0, 1, "N", "S"),   # North neighbor
            (1, 0, "E", "W"),   # East neighbor
            (0, -1, "S", "N"),  # South neighbor
            (-1, 0, "W", "E"), # West neighbor
        ]:
            nx, ny = x + dx, y + dy
            if self.model.grid.out_of_bounds((nx, ny)):
                continue

            neighbors = self.model.grid.get_cell_list_contents([(nx, ny)])
            if not neighbors:
                continue

            neighbor = neighbors[0]
            g1 = tile.glues.get(d_from)  # Glue of the new tile
            g2 = neighbor.glues.get(d_to)  # Glue of the neighbor

            if g1 and g2 and g1[0] == g2[0]:  # Check if glue types match
                energy += g1[1]  # Add glue strength to energy
                glue_interactions.append((g1[0], g1[1], d_from, d_to))  # Log glue type, strength, and direction

        # Store glue interactions in the tile
        tile.glue_interactions = glue_interactions
        return energy
    
    # --------------------------------------------------------
    def _calculate_reward(self, new_tile):
        glue_energy = self._glue_energy_of_tile(new_tile)
        if glue_energy > 0:
            return min(glue_energy, 4.0)
        return -3.0  # penalise zero-bond placement

    # --------------------------------------------------------
    def _terminal_reward(self):
        # reward = sorted output correctness + output column fill fraction
        correctness = score_correctness(self.model, self.input_bits)
        fill        = score_output_fill(self.model)
        return 50.0 * correctness + 30.0 * fill

# --------------------------------------------------------
# Dueling double DQN
# --------------------------------------------------------

class DuelingMLP(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
        flat = int(np.prod(input_shape))  # handles multi-channel obs (2×H×W)

        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(flat, 1024),   
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
        )

        # Value stream
        self.value = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

        # Advantage stream
        self.advantage = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        features = self.feature(x)

        value = self.value(features)
        advantage = self.advantage(features)

        # Dueling aggregation
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q

# ============================================================
# DQN Network
# ============================================================
class MLP(nn.Module):
    def __init__(self, input_shape, n_actions):
        super().__init__()
        flat = input_shape[0] * input_shape[1]
        self.net = nn.Sequential(
            nn.Linear(flat, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


# ============================================================
# DQN Agent (masked Bellman)
# ============================================================
class DQNAgent:
    def __init__(
        self,
        env,
        seed=2020,
        gamma=0.995, #171.4 with 0.995
        lr=5e-4,
        batch_size=128,
        memory_size=50000, #171.4 with 50k
        epsilon=1.0,
        epsilon_min=0.02,
        epsilon_decay=0.995, #171.4 with 0.995
    ):
        self.env = env
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.memory = deque(maxlen=memory_size)

         # Set random seeds for reproducibility
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        # DQN setup
        #self.model = MLP(env.observation_space.shape, env.action_space.n)
        # self.target_model = MLP(env.observation_space.shape, env.action_space.n)

        # Dueling DQN setup
        self.model = DuelingMLP(env.observation_space.shape, env.action_space.n)
        self.target_model = DuelingMLP(env.observation_space.shape, env.action_space.n)
        self.target_model.load_state_dict(self.model.state_dict())

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def act(self, state):
        valid = self.env.valid_actions()
        if random.random() < self.epsilon:
            return random.choice(valid)

        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q = self.model(state_t)[0]
        return max(valid, key=lambda a: q[a].item())

    def remember(self, *transition):
        self.memory.append(transition)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        s, a, r, ns, d = zip(*batch)

        s = torch.FloatTensor(np.array(s))
        ns = torch.FloatTensor(np.array(ns))
        a = torch.LongTensor(a).unsqueeze(1)
        r = torch.FloatTensor(r)
        d = torch.FloatTensor(d)

        q = self.model(s).gather(1, a).squeeze()

        q_next_masked = []

        #DDQN

        with torch.no_grad():
            q_online_next = self.model(ns)
            q_target_next = self.target_model(ns)

            for i in range(len(batch)):
                valid = self.env.valid_actions_from_observation(ns[i].numpy())

                # action selection from online network
                best_action = valid[torch.argmax(q_online_next[i, valid]).item()]

                # action evaluation from target network
                q_next_masked.append(q_target_next[i, best_action])

        #DQN
        """with torch.no_grad():
            q_all = self.target_model(ns)
            for i in range(len(batch)):
                valid = self.env.valid_actions_from_observation(ns[i].numpy())
                q_next_masked.append(q_all[i, valid].max())"""

        q_next = torch.stack(q_next_masked)
        target = r + (1 - d) * self.gamma * q_next

        loss = self.loss_fn(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, path):
        """Save the model weights to a file."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
        }, path)

    def load(self, path):
        """Load the model weights from a file, tolerating mismatched action heads."""
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint['model_state_dict']
        model_state = self.model.state_dict()

        incompatible = {}
        for name, tensor in state_dict.items():
            if name in model_state and model_state[name].shape != tensor.shape:
                incompatible[name] = (model_state[name].shape, tensor.shape)
                continue
            model_state[name] = tensor

        if incompatible:
            for name in incompatible:
                if name in model_state:
                    del model_state[name]

        self.model.load_state_dict(model_state, strict=False)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.target_model.load_state_dict(self.model.state_dict())

# ============================================================
# Training
# ============================================================
def train_dqn(env, episodes, seed=2020):  
    agent = DQNAgent(env, seed=seed)
    rewards = []

    for ep in range(episodes):
        state, _ = env.reset()
        total = 0
        done = False

        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.remember(state, action, reward, next_state, terminated)
            state = next_state
            total += reward
            agent.replay()
            done = terminated or truncated

        if ep % 10 == 0:
            agent.target_model.load_state_dict(agent.model.state_dict())

        rewards.append(total)
        print(f"Episode {ep+1}/{episodes} | Reward {total:.2f} | ε {agent.epsilon:.3f}")

    plt.plot(rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Training reward")
    plt.show()

    # Save the final model
    agent.save(save_path)
    print(f"Final model saved to {save_path}")

    return agent


def train_policy_for_target(env, episodes=25, seed=2020):
    """Train a fresh policy from scratch on the current dictionary target."""
    agent = DQNAgent(env, seed=seed)
    rewards = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.remember(state, action, reward, next_state, terminated)
            state = next_state
            total_reward += reward
            agent.replay()
            done = terminated or truncated

        rewards.append(total_reward)
        if ep % 5 == 0:
            agent.target_model.load_state_dict(agent.model.state_dict())

    return agent, rewards


# ============================================================
# Evaluation
# ============================================================
def evaluate_agent(env, agent, episodes=20):
    structures_counter = Counter()
    correct_counts = {}

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        glue_interactions_episode = []  # Track glue interactions for this episode

        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            state = next_state
            done = terminated or truncated

        # Collect glue interactions for this episode
        for agent_tile in env.model.tile_agents:
            if hasattr(agent_tile, 'glue_interactions'):
                glue_interactions_episode.extend(agent_tile.glue_interactions)

        # Convert the final state grid to a tuple of tuples for hashable storage
        grid_tuple = tuple(tuple(row) for row in state)
        structures_counter[grid_tuple] += 1

        # Count number of correctly placed tiles
        correct = 0
        for y in range(env.height):
            for x in range(env.width):
                if y < len(env.target_grid) and x < len(env.target_grid[0]):
                    cell = state[y][x]
                    if 0 <= cell < len(env.tile_set):
                        tile_name = env.tile_set[cell]["name"]
                        if tile_name == env.target_grid[y][x]:
                            correct += 1
        correct_counts[grid_tuple] = correct

        # Print glue interactions for this episode
        print(f"\nEpisode {ep + 1} Glue Interactions:")
        glue_counter = Counter(glue_interactions_episode)
        for (glue_type, strength, d_from, d_to), count in glue_counter.most_common():
            print(f"  Glue {glue_type} (strength: {strength}, {d_from}->{d_to}): {count} interaction(s)")

    # Display top 5 most frequent structures
    print("\nTop 5 most built structures:")
    for i, (structure, count) in enumerate(structures_counter.most_common(5), 1):
        print(f"\nStructure #{i} - Built {count} times, Correct tiles: {correct_counts[structure]}/{env.width*env.height}")
        readable_grid = []
        for row in structure:
            readable_row = []
            for cell in row:
                if 0 <= cell < len(env.tile_set):
                    readable_row.append(env.tile_set[cell]["name"])
                else:
                    readable_row.append("Empty")
            readable_grid.append(readable_row)
        for row in readable_grid:
            print(row)

    # Optional: visualize last structure
    plt.imshow(state, cmap="viridis")
    plt.title("Last evaluated structure")
    plt.show()


# ============================================================
# Random Baseline
# ============================================================
def evaluate_random_agent(env, episodes=20):
    """Baseline: uniform random action selection over valid actions."""
    correct_episode_counts = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False

        while not done:
            valid = env.valid_actions()
            action = random.choice(valid)
            state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        correct = sum(
            1
            for y in range(env.height)
            for x in range(env.width)
            if (y < len(env.target_grid) and x < len(env.target_grid[0])
                and 0 <= int(state[y][x]) < len(env.tile_set)
                and env.tile_set[int(state[y][x])]["name"] == env.target_grid[y][x])
        )
        correct_episode_counts.append(correct)
        print(f"Random episode {ep+1}/{episodes} | Correct tiles: {correct}/{env.width*env.height}")

    total = env.width * env.height
    mean_correct = sum(correct_episode_counts) / len(correct_episode_counts)
    perfect = sum(1 for c in correct_episode_counts if c == total)
    print(f"\nRandom baseline — mean correct: {mean_correct:.1f}/{total} | perfect assemblies: {perfect}/{episodes}")
    return correct_episode_counts


# ============================================================
# Run
# ============================================================
if __name__ == "__main__":
    env = TileAssemblyEnv(input_bits=input_bits)
    agent = train_dqn(env, episodes=1000)

    #EVALUATION
    agent = DQNAgent(env)                  # create an instance
    agent.load(save_path)
    evaluate_agent(env, agent, episodes=20)
   
