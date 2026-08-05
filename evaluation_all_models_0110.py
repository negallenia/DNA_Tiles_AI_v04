# evaluation_all_models_complete.py

import os
import json
import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib import import_module
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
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
# Create environment from dictionary module
# -------------------------------------------------------------
def make_env_from_dict(module):
    env = TileAssemblyEnv(
        input_bits=module.input_bits,
        width=len(module.input_bits),
        height=len(module.input_bits),
        max_steps=200
    )

    # Insert Seed tiles
    env.tile_set = ensure_seed_tiles(module.tile_set.copy())
    env.target_grid = module.target_grid
    env.non_seed_tiles = [t for t in env.tile_set if not t["name"].startswith("Seed")]
    env.n_place_actions = len(env.non_seed_tiles) * env.width * env.height
    env.STOP_ACTION = env.n_place_actions
    env.action_space = gym.spaces.Discrete(env.n_place_actions + 1)
    return env

# -------------------------------------------------------------
# Evaluate one agent
# -------------------------------------------------------------
def evaluate_model(env, agent, episodes=20):
    full_success_count = 0
    total_fraction_correct = 0
    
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

        # Count tiles placed correctly
        correct_tiles = sum(
            1
            for y in range(env.height)
            for x in range(env.width)
            if y < len(env.target_grid) and x < len(env.target_grid[0])
            and 0 <= state[y][x] < len(env.tile_set)
            and env.tile_set[state[y][x]]["name"] == env.target_grid[y][x]
        )
        fraction_correct = correct_tiles / (env.width * env.height)
        total_fraction_correct += fraction_correct

        if fraction_correct == 1.0:
            full_success_count += 1

    avg_fraction_correct = total_fraction_correct / episodes
    full_success_rate = full_success_count / episodes
    error_rate = 1 - full_success_rate

    return error_rate, full_success_rate, avg_fraction_correct

# -------------------------------------------------------------
# Evaluate all models on their trained dictionaries
# -------------------------------------------------------------
def evaluate_all_models(models_folder="trained_models", dict_folder="valid_dict", episodes=20):
    results = {}
    model_files = [f for f in os.listdir(models_folder) if f.endswith(".pth")]

    for model_file in model_files:
        model_name = model_file.replace(".pth", "")
        print(f"\n=== Evaluating model: {model_name} ===")

        # Map model to dictionary using naming convention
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

        error_rate, full_success_rate, avg_fraction_correct = evaluate_model(env, agent, episodes=episodes)
        print(f"Model '{model_name}' | Error rate: {error_rate*100:.2f}% | "
              f"Full success rate: {full_success_rate*100:.2f}% | "
              f"Avg fraction correct: {avg_fraction_correct*100:.2f}%")

        results[model_name] = {
            "dict": dict_module_name,
            "error_rate": error_rate,
            "full_success": full_success_rate,
            "avg_fraction_correct": avg_fraction_correct
        }

    return results

# -------------------------------------------------------------
# Save results to JSON
# -------------------------------------------------------------
def save_results_to_json(results, filename="evaluation_results.json"):
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {filename}")

# -------------------------------------------------------------
# Ranking table
# -------------------------------------------------------------
def print_ranking_table(results, filename=None):
    """Prints a sorted table of models by error rate and full success.

    If `filename` is provided the table is also written to that CSV file.
    """
    import pandas as pd

    records = []
    for m, v in results.items():
        records.append({
            "model": m,
            "dict": v["dict"],
            "error_rate": v["error_rate"],
            "full_success": v["full_success"],
            "avg_fraction_correct": v["avg_fraction_correct"],
        })
    df = pd.DataFrame(records)
    df = df.sort_values(by=["error_rate", "full_success"], ascending=[True, False])

    if filename:
        df.to_csv(filename, index=False)
        print(f"Ranking table saved to {filename}")

    # always print as well so terminal output still shows it
    print("\nRanking table (sorted by error rate ascending):")
    print(df.to_string(index=False))

# -------------------------------------------------------------
# 3D Scatter plot
# -------------------------------------------------------------
"""def plot_results_3d(results):
    #3D scatter of error_rate, full_success, avg_fraction_correct.

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import numpy as np

    model_names = list(results.keys())
    metrics = np.array([
        [v["error_rate"], v["full_success"], v["avg_fraction_correct"]]
        for v in results.values()
    ])

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    xs = metrics[:, 0]
    ys = metrics[:, 1]
    zs = metrics[:, 2]
    sc = ax.scatter(xs, ys, zs, c=xs, cmap='coolwarm', s=50)
    for i, txt in enumerate(model_names):
        ax.text(xs[i], ys[i], zs[i], txt)
    ax.set_xlabel('Error Rate')
    ax.set_ylabel('Full Success')
    ax.set_zlabel('Avg Fraction Correct')
    fig.colorbar(sc, label='Error Rate')
    ax.set_title('3D Model Performance')
    plt.tight_layout()
    plt.show()"""

# -------------------------------------------------------------
# Dimensionality reduction comparison plot
# -------------------------------------------------------------
def plot_results_dimensionality(results, method=None):
    """
    Compare models using PCA/t-SNE.
    Color = error rate, size = full success.
    Works for any number of models.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    model_names = list(results.keys())
    metrics = np.array([
        [v["error_rate"], v["full_success"], v["avg_fraction_correct"]] 
        for v in results.values()
    ])

    n_samples = metrics.shape[0]

    # Auto-choose method if not specified
    if method is None:
        method = "pca" if n_samples <= 20 else "tsne"
    if method.lower() == "pca":
        reducer = PCA(n_components=2)
        method_name = "PCA"
    elif method.lower() == "tsne":
        reducer = TSNE(n_components=2, random_state=42, perplexity=max(1, min(30, n_samples-1)))
        method_name = "t-SNE"
    else:
        raise ValueError("method must be 'pca' or 'tsne'")

    reduced = reducer.fit_transform(metrics)
    # if PCA, we can now print component weights after fitting
    if method_name == "PCA":
        print("Component 1 weights:", reducer.components_[0])
        print("Component 2 weights:", reducer.components_[1])

    df_plot = pd.DataFrame({
        "x": reduced[:, 0],
        "y": reduced[:, 1],
        "model": model_names,
        "error_rate": [v["error_rate"] for v in results.values()],
        "full_success": [v["full_success"] for v in results.values()]
    })

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        df_plot["x"], df_plot["y"],
        c=df_plot["error_rate"], cmap="coolwarm",
        s=df_plot["full_success"] * 300 + 50,
        edgecolor="k"
    )

    for i, txt in enumerate(df_plot["model"]):
        plt.annotate(txt, (df_plot["x"][i]+0.01, df_plot["y"][i]+0.01))

    plt.colorbar(scatter, label="Error Rate")
    plt.title(f"Models Comparison ({method_name})\nMarker size = Full Success Rate")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()
    plt.show()

# -------------------------------------------------------------
# Main
# -------------------------------------------------------------
if __name__ == "__main__":
    results = evaluate_all_models(
        models_folder="trained_models",
        dict_folder="valid_dict",
        episodes=50
    )
    
    # save_results_to_json(results, filename="evaluation_results.json")
    plot_results_dimensionality(results)
    print_ranking_table(results, filename="ranking.csv")
    #plot_results_3d(results)
    
