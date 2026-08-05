# tiles_AI_v03/evaluation_all_models.py

import os
import json
import random
import torch
import torch.nn as nn
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from importlib import import_module
from sklearn.preprocessing import minmax_scale
import gymnasium as gym

from DQN_agent_env_v2_1 import TileAssemblyEnv, DQNAgent

# ============================================================
# Old MLP architecture (for loading legacy models)
# ============================================================
class OldMLP(nn.Module):
    """Old MLP architecture used in legacy models (with 'net' structure)"""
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

sns.set_theme(style="whitegrid")

# -------------------------------------------------------------
# Helper: ensure Seed tiles exist
# -------------------------------------------------------------
def ensure_seed_tiles(tile_set):
    """Ensure Seed0 and Seed1 exist in the tile_set"""
    seeds = [
        {"name": "Seed0", "glues": {"E": ("Col0_E", 2.0)}, "role": "seed"},
        {"name": "Seed1", "glues": {"E": ("Col0_E", 2.0)}, "role": "seed"},
    ]
    existing_names = {t["name"] for t in tile_set}
    for s in seeds:
        if s["name"] not in existing_names:
            tile_set.insert(0, s)  # prepend at start
    return tile_set

# -------------------------------------------------------------
# Helper: create env exactly as used for training
# -------------------------------------------------------------
def make_env_from_dict(module):
    """
    Create the TileAssemblyEnv exactly as used for training.
    """
    env = TileAssemblyEnv(input_bits=module.input_bits,
                          width=len(module.input_bits),
                          height=len(module.input_bits),
                          max_steps=200)

    # Add Seed tiles if missing
    env.tile_set = ensure_seed_tiles(module.tile_set.copy())
    env.target_grid = module.target_grid
    env.non_seed_tiles = [t for t in env.tile_set if not t["name"].startswith("Seed")]
    env.n_place_actions = len(env.non_seed_tiles) * env.width * env.height
    env.STOP_ACTION = env.n_place_actions
    env.action_space = gym.spaces.Discrete(env.n_place_actions + 1)

    return env

# -------------------------------------------------------------
# Evaluate one agent on one environment
# -------------------------------------------------------------
def evaluate_model(env, agent, episodes=20):
    """
    Returns the error rate: fraction of episodes where the final structure
    is not fully correct.
    """
    full_success = 0
    
    # Get the actual output size of the agent's model (important for legacy models)
    model_output_size = None
    if hasattr(agent.model, 'net'):
        # Old MLP model
        model_output_size = agent.model.net[-1].out_features
    elif hasattr(agent.model, 'advantage'):
        # DuelingMLP model
        model_output_size = agent.model.advantage[-1].out_features

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        while not done:
            # Get valid actions and filter to model's output size
            valid = env.valid_actions()
            if model_output_size and any(a >= model_output_size for a in valid):
                # Filter valid actions to be within model's output range
                valid = [a for a in valid if a < model_output_size]
                if not valid:
                    valid = [0]  # Fallback to action 0 if no valid actions within range
            
            # Standard agent act - but manually choose from filtered valid actions
            if agent.epsilon > 0 and random.random() < agent.epsilon:
                action = random.choice(valid)
            else:
                state_t = torch.FloatTensor(state).unsqueeze(0)
                with torch.no_grad():
                    q = agent.model(state_t)[0]
                action = max(valid, key=lambda a: q[a].item())
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        # Count fully correct structure
        correct_tiles = sum(
            1
            for y in range(env.height)
            for x in range(env.width)
            if y < len(env.target_grid) and x < len(env.target_grid[0])
            and 0 <= state[y][x] < len(env.tile_set)
            and env.tile_set[state[y][x]]["name"] == env.target_grid[y][x]
        )

        if correct_tiles == env.width * env.height:
            full_success += 1

    success_rate = full_success / episodes
    error_rate = 1 - success_rate
    return error_rate

# -------------------------------------------------------------
# Evaluate all models on their trained dictionary
# -------------------------------------------------------------
def evaluate_all_models(models_folder="trained_models", dict_folder="valid_dict", episodes=20):
    results = {}

    model_files = [f for f in os.listdir(models_folder) if f.endswith(".pth")]

    for model_file in model_files:
        model_name = model_file.replace(".pth", "")
        print(f"\n=== Evaluating model: {model_name} ===")

        # Map model to its dictionary (assumes naming convention: _EA_XX)
        dict_suffix = model_name.split("_EA_")[-1] if "_EA_" in model_name else None
        if dict_suffix is None:
            print(f"Cannot infer dictionary for model {model_name}, skipping.")
            continue

        dict_module_name = f"tiles_dict_by_evolution_v2_multitry_{dict_suffix}"

        try:
            module = import_module(f"{dict_folder}.{dict_module_name}")
        except ModuleNotFoundError:
            # Try fallback: if it's EA_05_X, try EA_05
            if dict_suffix.startswith("05_"):
                fallback_dict_name = f"tiles_dict_by_evolution_v2_multitry_05"
                try:
                    module = import_module(f"{dict_folder}.{fallback_dict_name}")
                    dict_module_name = fallback_dict_name
                    print(f"  (Using fallback dictionary: {fallback_dict_name})")
                except ModuleNotFoundError:
                    print(f"Dictionary module {dict_module_name} and fallback not found, skipping model.")
                    continue
            else:
                print(f"Dictionary module {dict_module_name} not found, skipping model.")
                continue

        # Create exact env and load agent
        env = make_env_from_dict(module)
        agent = DQNAgent(env)

        try:
            agent.load(os.path.join(models_folder, model_file))
        except RuntimeError as e:
            # Try loading as legacy model
            checkpoint = torch.load(os.path.join(models_folder, model_file))
            state_dict = checkpoint['model_state_dict']
            
            if any('net.' in k for k in state_dict.keys()):
                # This is an old MLP model, extract the number of actions from the checkpoint
                # The last layer (net.4.weight) has shape [n_actions, 512]
                n_actions_from_checkpoint = state_dict['net.4.weight'].shape[0]
                
                # Create OldMLP with correct action space
                old_model = OldMLP(env.observation_space.shape, n_actions_from_checkpoint)
                old_model.load_state_dict(state_dict)
                agent.model = old_model
                agent.target_model = OldMLP(env.observation_space.shape, n_actions_from_checkpoint)
                agent.target_model.load_state_dict(agent.model.state_dict())
                agent.epsilon = checkpoint.get('epsilon', 0.02)
                # Update action space to match loaded model
                agent.env.action_space = gym.spaces.Discrete(n_actions_from_checkpoint)
                print(f"  (Loaded as legacy MLP model with {n_actions_from_checkpoint} actions)")
            else:
                print(f"Failed to load model {model_name}: {e}")
                continue

        error_rate = evaluate_model(env, agent, episodes=episodes)
        print(f"Model '{model_name}' | Error rate: {error_rate*100:.2f}%")
        results[model_name] = {dict_module_name: error_rate}

    return results

# -------------------------------------------------------------
# Save results to JSON
# -------------------------------------------------------------
def save_results_to_json(results, filename="evaluation_results.json"):
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {filename}")

# -------------------------------------------------------------
# Plot results heatmap
# -------------------------------------------------------------
def plot_results_heatmap(results):
    df = pd.DataFrame(results).T  # models as rows, dictionaries as columns
    plt.figure(figsize=(10, 6))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="coolwarm", cbar_kws={"label": "Error Rate"})
    plt.title("DQN Models Error Rate on Their Trained Dictionary")
    plt.ylabel("Model")
    plt.xlabel("Dictionary")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

# -------------------------------------------------------------
# Save results as JSON
# -------------------------------------------------------------
def save_results(results, filename="evaluation_results.json"):
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {filename}")

# -------------------------------------------------------------
# Plot barplot using sklearn + matplotlib
# -------------------------------------------------------------
def plot_results_bar(results):
    # Flatten results for plotting
    models = []
    error_rates = []

    for m, dicts in results.items():
        for d, er in dicts.items():
            models.append(m)
            error_rates.append(er)

    # Normalize for nicer plotting using sklearn
    error_rates_scaled = minmax_scale(error_rates)

    plt.figure(figsize=(10,6))
    plt.bar(models, error_rates_scaled, color="tomato")
    plt.ylabel("Error Rate (scaled)")
    plt.title("DQN Model Error Rates on Their Training Dictionary")
    plt.xticks(rotation=45)
    plt.ylim(0,1)
    plt.tight_layout()
    plt.show()

# -------------------------------------------------------------
# Main
# -------------------------------------------------------------
if __name__ == "__main__":
    results = evaluate_all_models(models_folder="trained_models",
                                  dict_folder="valid_dict",
                                  episodes=20)
    save_results(results)
    save_results_to_json(results, filename="evaluation_rand_results.json")
    plot_results_bar(results)
    plot_results_heatmap(results)


    
    
