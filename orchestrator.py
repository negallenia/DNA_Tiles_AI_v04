import copy
import json
import os
import random
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List, Optional
import textwrap

# ---------------------------------------------------------------------------
# PLACEHOLDER: Weights & Biases integration
# Install:  pip install wandb   then   wandb login
# Usage:    set WANDB_PROJECT env var or pass project= to wandb.init().
# When active, all sweep configs, per-episode rewards, and eval metrics will
# be logged automatically.  The _wandb_log() helper is the single call-site;
# swap the body for real wandb.log() calls once the project is configured.
# SLM TODO: use W&B sweep controller to drive sweep_and_select() config grid.
# ---------------------------------------------------------------------------
try:
    import wandb as _wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _wandb = None          # type: ignore
    _WANDB_AVAILABLE = False

import matplotlib.pyplot as plt
import numpy as np

from evolutionary_agent_env_v3 import SEED_TILES, DEFAULT_FITNESS_CONFIG, evolve, run_until_complete
from DQN_agent_env_v2_1 import TileAssemblyEnv, DQNAgent, train_policy_for_target
from fitness_primitives import run_simulation, score_correctness, score_output_fill, score_tile_efficiency, score_no_deadlock


class Orchestrator:
    """Orchestrator that connects natural language task input to EA and RL stages."""

    def __init__(self, seed: int = 2026):
        random.seed(seed)
        self.seed = seed

    def parse_task(self, task: str) -> Dict[str, Any]:
        """Extract a strategy request and fitness config from a natural language task."""
        task_lower = task.lower()
        config = DEFAULT_FITNESS_CONFIG.copy()
        strategy = "default"

        # All configs normalised to sum ≤ 1.0; no_deadlock=0.0 because the metric
        # is a stub (always 1.0) and a non-zero weight would bias every individual equally.
        if "sort" in task_lower or "sorting" in task_lower:
            strategy = "sorting"
            config.update({"correctness": 0.75, "output_fill": 0.25,
                           "tile_efficiency": 0.0, "no_deadlock": 0.0})
        elif "stability" in task_lower or "glue" in task_lower:
            strategy = "stability"
            config.update({"correctness": 0.5, "output_fill": 0.3,
                           "tile_efficiency": 0.0, "no_deadlock": 0.2})
        elif "speed" in task_lower or "fast" in task_lower:
            strategy = "speed"
            config.update({"correctness": 0.7, "output_fill": 0.3,
                           "tile_efficiency": 0.0, "no_deadlock": 0.0})

        return {
            "strategy": strategy,
            "fitness_config": config,
            "raw_task": task,
        }

    # ------------------------------------------------------------------
    # W&B helper — single hook point; replace body with wandb.log() call
    # ------------------------------------------------------------------
    @staticmethod
    def _wandb_log(data: Dict[str, Any], step: Optional[int] = None) -> None:
        # WANDB_HOOK: if _WANDB_AVAILABLE: _wandb.log(data, step=step)
        pass

    # ------------------------------------------------------------------
    # Env builder — reused by train_and_evaluate and sweep_and_select
    # ------------------------------------------------------------------
    def _build_env(
        self,
        tile_set: List[Dict[str, Any]],
        input_bits: List[int],
        max_steps: int = 200,
        ktam_equil_steps: int = 5,
    ) -> "TileAssemblyEnv":
        """Build a fully configured TileAssemblyEnv for a given tile set."""
        env = TileAssemblyEnv(
            input_bits=input_bits,
            width=len(input_bits) + 2,
            height=len(input_bits),
            max_steps=max_steps,
            ktam_equil_steps=ktam_equil_steps,
        )
        non_seed = [t for t in tile_set if not t["name"].startswith("Seed")]
        env.tile_set      = list(SEED_TILES) + non_seed
        env.non_seed_tiles = non_seed
        env.n_place_actions = len(non_seed) * env.width * env.height
        env.STOP_ACTION     = env.n_place_actions
        env.action_space    = type(env.action_space)(env.n_place_actions + 1)
        env._tile_name_to_idx = {t["name"]: i for i, t in enumerate(env.tile_set)}
        env._tile_w_bit = {
            t["name"]: env._glue_bit(t["glues"].get("W", (None,))[0])
            for t in env.non_seed_tiles
        }
        env.reset()
        return env

    def build_ea_solution(self, input_bits: List[int], fitness_config: Optional[Dict[str, float]] = None, generations: int = 20) -> List[Dict[str, Any]]:
        """Run the evolutionary agent to generate a tile set optimized for the task."""
        evolved = evolve(input_bits, generations=generations, fitness_config=fitness_config)
        return evolved

    def _load_reference_solution(self, task: str, input_bits: List[int]) -> tuple[Optional[List[Dict[str, Any]]], Optional[List[List[Optional[str]]]]]:
        """Load a built-in reference tile set for known sorting tasks when available."""
        task_lower = task.lower()
        if "sort" not in task_lower and "sorting" not in task_lower:
            return None, None

        module_name = f"valid_dict.tiles_dict_sorting_{len(input_bits)}bit"
        try:
            module = import_module(module_name)
        except Exception:
            return None, None

        return getattr(module, "tile_set", None), getattr(module, "target_grid", None)

    def run_deterministic_simulation(self, evolved_tile_set: List[Dict[str, Any]], input_bits: List[int], max_steps: int = 5000, seed: Optional[int] = None) -> Dict[str, Any]:
        """Run the deterministic kTAM simulation for the evolved tile set."""
        if seed is None:
            seed = self.seed

        random.seed(seed)
        np.random.seed(seed)

        model = run_simulation(evolved_tile_set, input_bits, max_steps=max_steps)
        metrics = {
            "correctness": score_correctness(model, input_bits),
            "output_fill": score_output_fill(model),
            "tile_efficiency": score_tile_efficiency(evolved_tile_set),
            "no_deadlock": score_no_deadlock(model),
            "tile_count": len(evolved_tile_set),
            "step_count": model.step_count,
        }

        final_grid = self._grid_to_name_matrix(model)
        success = float(metrics["correctness"]) >= 1.0 and float(metrics["output_fill"]) >= 1.0
        return {
            "metrics": metrics,
            "final_grid": final_grid,
            "step_count": model.step_count,
            "status": "success" if success else "failed",
            "success": success,
        }

    def _apply_glue_profile(self, tile_set: List[Dict[str, Any]], profile: float) -> List[Dict[str, Any]]:
        """Scale glue strengths for a tile set so RL can compare different glue policies."""
        adjusted = []
        for tile in tile_set:
            new_tile = copy.deepcopy(tile)
            if isinstance(new_tile.get("glues"), dict):
                scaled_glues = {}
                for glue_name, glue_spec in new_tile["glues"].items():
                    if isinstance(glue_spec, tuple) and len(glue_spec) >= 2:
                        glue_type, strength = glue_spec
                        scaled_glues[glue_name] = (glue_type, float(strength) * float(profile))
                    else:
                        scaled_glues[glue_name] = glue_spec
                new_tile["glues"] = scaled_glues
            adjusted.append(new_tile)
        return adjusted

    def _evaluate_glue_profile(self, tile_set: List[Dict[str, Any]], input_bits: List[int], profile: float, episodes: int = 3, seed_offset: int = 0) -> float:
        """Score a glue-strength profile by how well the adapted tile set assembles against the target objective."""
        adjusted_tiles = self._apply_glue_profile(tile_set, profile)
        try:
            model = run_simulation(adjusted_tiles, input_bits, max_steps=5000)
            correctness = score_correctness(model, input_bits)
            output_fill = score_output_fill(model)
            no_deadlock = score_no_deadlock(model)
            efficiency = score_tile_efficiency(adjusted_tiles)
            return float(0.45 * correctness + 0.3 * output_fill + 0.15 * no_deadlock + 0.1 * efficiency)
        except Exception:
            return 0.0

    def learn_glue_policy(self, tile_set: List[Dict[str, Any]], input_bits: List[int], candidate_profiles: Optional[List[float]] = None, episodes: int = 3, target_grid: Optional[List[List[Optional[str]]]] = None, seed_offset: int = 0) -> Dict[str, Any]:
        """Try a handful of glue-strength profiles and pick the one that best stabilizes the assembly."""
        profiles = candidate_profiles or [0.8, 1.0, 1.2]
        profile_scores = {}
        for profile in profiles:
            score = self._evaluate_glue_profile(tile_set, input_bits, profile, episodes=episodes, seed_offset=seed_offset)
            profile_scores[profile] = score

        best_profile = max(profile_scores, key=profile_scores.get, default=1.0)
        return {
            "best_profile": best_profile,
            "best_score": profile_scores.get(best_profile, 0.0),
            "profile_scores": profile_scores,
            "target_grid": target_grid,
        }

    def _build_dictionary_evaluations(self, dictionary_candidates: List[List[Dict[str, Any]]], input_bits: List[int], episodes: int = 3, target_grid: Optional[List[List[Optional[str]]]] = None) -> List[Dict[str, Any]]:
        evaluations = []
        for idx, candidate_tiles in enumerate(dictionary_candidates):
            policy = self.learn_glue_policy(candidate_tiles, input_bits, episodes=max(1, episodes), target_grid=target_grid)
            evaluations.append({
                "label": f"dictionary_{idx}",
                "tile_set_size": len(candidate_tiles),
                "best_profile": policy["best_profile"],
                "best_score": policy["best_score"],
                "profile_scores": policy["profile_scores"],
            })
        return evaluations

    def simulate_solution(self, evolved_tile_set: List[Dict[str, Any]], input_bits: List[int], target_grid: Optional[List[List[Optional[str]]]] = None, model_path: str = "trained_models/dqn_tile_assembly_model_v2.1_EA_05_10.pth", episodes: int = 5, dictionary_candidates: Optional[List[List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
        """Run the DQN agent on a known target grid and return evaluation metrics."""
        if target_grid is None:
            return {
                "rl_available": False,
                "message": "No target grid provided for RL evaluation.",
            }

        dictionary_candidates = dictionary_candidates or [evolved_tile_set]
        glue_policy = self.learn_glue_policy(evolved_tile_set, input_bits, episodes=max(1, episodes), target_grid=target_grid)
        adjusted_tile_set = self._apply_glue_profile(evolved_tile_set, glue_policy["best_profile"])

        env = TileAssemblyEnv(input_bits=input_bits, width=len(input_bits) + 2, height=len(input_bits), max_steps=200)
        env.tile_set = SEED_TILES + adjusted_tile_set
        env.target_grid = target_grid
        env.non_seed_tiles = [t for t in env.tile_set if not t["name"].startswith("Seed")]
        env.n_place_actions = len(env.non_seed_tiles) * env.width * env.height
        env.STOP_ACTION = env.n_place_actions
        env.action_space = type(env.action_space)(env.n_place_actions + 1)

        agent = DQNAgent(env, seed=self.seed)
        model_loaded = False
        load_error = None
        training_completed = False
        training_episodes = 0
        try:
            agent.load(model_path)
            model_loaded = True
        except Exception as exc:
            load_error = exc
            agent = DQNAgent(env, seed=self.seed)

        if episodes > 0:
            agent, training_rewards = train_policy_for_target(env, episodes=max(3, min(25, episodes * 2)), seed=self.seed)
            training_completed = True
            training_episodes = len(training_rewards)

        agent.epsilon = 0.0
        results = {
            "episodes": episodes,
            "total_rewards": [],
            "success_rate": 0.0,
            "best_structure": None,
            "tile_set_size": len(env.tile_set),
            "model_path": model_path,
            "model_loaded": model_loaded,
            "model_status": "trained_from_scratch" if training_completed else ("loaded" if model_loaded else "fresh_random_init"),
            "training_completed": training_completed,
            "training_episodes": training_episodes,
            "parameters": {
                "gamma": agent.gamma,
                "lr": agent.optimizer.param_groups[0]["lr"],
                "batch_size": agent.batch_size,
                "epsilon_decay": agent.epsilon_decay,
            },
            "best_glue_profile": glue_policy["best_profile"],
            "dictionary_evaluations": self._build_dictionary_evaluations(dictionary_candidates, input_bits, episodes=max(1, episodes), target_grid=target_grid),
        }

        if episodes <= 0:
            results["message"] = "RL evaluation skipped because episodes was 0."
            results["rl_available"] = True
            results["success_rate"] = 0.0
            return results

        successes = 0
        for ep in range(episodes):
            state, _ = env.reset()
            done = False
            total_reward = 0.0
            while not done:
                action = agent.act(state)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                done = terminated or truncated

            results["total_rewards"].append(total_reward)
            if self._is_full_success(state, env):
                successes += 1
            if results["best_structure"] is None or total_reward > results["best_structure"]["reward"]:
                results["best_structure"] = {
                    "reward": total_reward,
                    "grid": state.tolist(),
                }

        if not model_loaded and load_error is not None:
            results["message"] = f"RL checkpoint could not be loaded ({load_error}); using a fresh random-policy agent for evaluation."
        else:
            results["message"] = None

        results["rl_available"] = True
        results["success_rate"] = successes / episodes
        return results

    def evaluate_solution(self, evolved_tile_set: List[Dict[str, Any]], input_bits: List[int], fitness_config: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Evaluate a proposed tile set using fitness primitives."""
        model = run_simulation(evolved_tile_set, input_bits, max_steps=5000)
        return {
            "correctness": score_correctness(model, input_bits),
            "output_fill": score_output_fill(model),
            "tile_efficiency": score_tile_efficiency(evolved_tile_set),
            "no_deadlock": score_no_deadlock(model),
        }

    def train_and_evaluate(
        self,
        tile_set: List[Dict[str, Any]],
        input_bits: List[int],
        target_grid: List[List[Optional[str]]],
        training_episodes: int = 500,
        eval_episodes: int = 20,
        model_save_dir: str = "trained_models",
    ) -> Dict[str, Any]:
        """Train a fresh DQN on the EA tile set + target grid, then evaluate it."""
        env = self._build_env(tile_set, input_bits)

        print(f"\nTraining DQN: {training_episodes} episodes | "
              f"{len(env.tile_set)} tiles | {len(input_bits)}-bit grid")
        agent, training_rewards = train_policy_for_target(
            env, episodes=training_episodes, seed=self.seed
        )
        for ep_i, r in enumerate(training_rewards):
            self._wandb_log({"train/reward": r}, step=ep_i)

        os.makedirs(model_save_dir, exist_ok=True)
        bits_str = "".join(map(str, input_bits))
        model_path = os.path.join(
            model_save_dir, f"dqn_ea_{bits_str}_{len(input_bits)}bit.pth"
        )
        agent.save(model_path)
        print(f"Model saved: {model_path}")

        # Greedy evaluation on eval_episodes
        agent.epsilon = 0.0
        successes = 0
        episode_rewards = []
        best_grid = None
        best_reward = float("-inf")

        print(f"Evaluating: {eval_episodes} episodes (greedy policy)...")
        for _ in range(eval_episodes):
            state, _ = env.reset()
            done = False
            total_reward = 0.0
            while not done:
                action = agent.act(state)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                done = terminated or truncated
            episode_rewards.append(total_reward)
            if self._is_full_success(state, env):
                successes += 1
            if total_reward > best_reward:
                best_reward = total_reward
                best_grid = state.tolist()

        success_rate = successes / eval_episodes
        print(f"DQN success rate: {success_rate:.1%} ({successes}/{eval_episodes})")
        return {
            "training_episodes": training_episodes,
            "final_training_reward": training_rewards[-1] if training_rewards else None,
            "eval_episodes": eval_episodes,
            "success_rate": success_rate,
            "successes": successes,
            "mean_reward": sum(episode_rewards) / len(episode_rewards),
            "best_reward": best_reward,
            "best_grid": best_grid,
            "model_path": model_path,
        }

    def sweep_and_select(
        self,
        tile_set: List[Dict[str, Any]],
        input_bits: List[int],
        target_grid: List[List[Optional[str]]],
        training_episodes: int = 30,
        eval_episodes: int = 10,
        model_save_dir: str = "trained_models",
    ) -> Dict[str, Any]:
        """Train DQN under several hyperparameter configs, keep the best model.

        Current approach: static grid of (gamma, epsilon_decay, ktam_equil_steps).

        SLM TODO: replace SWEEP_GRID generation with physics-informed reasoning:
          - compute mean_glue_energy from tile_set → cap ktam_equil_steps so
            tiles with that energy survive at least 80% of equilibration steps
          - infer gamma from grid_size * expected_steps_per_tile (longer
            assembly trajectories need higher gamma to see terminal reward)
          - use W&B sweep controller (Bayesian) instead of grid enumeration:
            WANDB_HOOK: sweep_id = _wandb.sweep(sweep_config, project=...)
                        _wandb.agent(sweep_id, function=_train_one_config)
        """
        # ----------------------------------------------------------------
        # Static hyperparameter grid
        # SLM will replace this block with a data-driven config proposal
        # ----------------------------------------------------------------
        SWEEP_GRID = [
            {"gamma": 0.995, "epsilon_decay": 0.995, "ktam_equil_steps": 3},
            {"gamma": 0.995, "epsilon_decay": 0.995, "ktam_equil_steps": 7},
            {"gamma": 0.997, "epsilon_decay": 0.995, "ktam_equil_steps": 5},
            {"gamma": 0.990, "epsilon_decay": 0.990, "ktam_equil_steps": 5},
        ]

        os.makedirs(model_save_dir, exist_ok=True)
        bits_str = "".join(map(str, input_bits))

        # WANDB_HOOK: _wandb.init(project=os.getenv("WANDB_PROJECT", "dna-tiles"),
        #                         config={"input_bits": input_bits,
        #                                 "tile_count": len(tile_set)})

        best_success_rate = -1.0
        best_result: Optional[Dict[str, Any]] = None
        best_model_path: Optional[str] = None
        sweep_log: List[Dict[str, Any]] = []

        for ci, cfg in enumerate(SWEEP_GRID):
            print(f"  Sweep {ci+1}/{len(SWEEP_GRID)}: {cfg}")
            env = self._build_env(
                tile_set, input_bits, ktam_equil_steps=cfg["ktam_equil_steps"]
            )
            agent = DQNAgent(
                env,
                seed=self.seed + ci,
                gamma=cfg["gamma"],
                epsilon_decay=cfg["epsilon_decay"],
            )

            # Train
            train_rewards: List[float] = []
            for ep in range(training_episodes):
                state, _ = env.reset()
                done = False
                ep_reward = 0.0
                while not done:
                    action = agent.act(state)
                    next_s, r, term, trunc, _ = env.step(action)
                    agent.remember(state, action, r, next_s, term)
                    state = next_s
                    ep_reward += r
                    agent.replay()
                    done = term or trunc
                train_rewards.append(ep_reward)
                if ep % 5 == 0:
                    agent.target_model.load_state_dict(agent.model.state_dict())
                # WANDB_HOOK: self._wandb_log({"sweep/config": ci, "train/reward": ep_reward}, step=ep)

            # Evaluate greedily
            agent.epsilon = 0.0
            successes = 0
            eval_rewards: List[float] = []
            for _ in range(eval_episodes):
                state, _ = env.reset()
                done = False
                ep_reward = 0.0
                while not done:
                    action = agent.act(state)
                    state, r, term, trunc, _ = env.step(action)
                    ep_reward += r
                    done = term or trunc
                eval_rewards.append(ep_reward)
                if self._is_full_success(state, env):
                    successes += 1

            success_rate  = successes / eval_episodes
            mean_eval_rew = sum(eval_rewards) / len(eval_rewards)
            print(f"    success={success_rate:.1%}  mean_reward={mean_eval_rew:.2f}")
            # WANDB_HOOK: self._wandb_log({"sweep/config": ci,
            #                              "eval/success_rate": success_rate,
            #                              "eval/mean_reward": mean_eval_rew})

            result = {
                "config_index": ci,
                "config": cfg,
                "success_rate": success_rate,
                "mean_eval_reward": mean_eval_rew,
                "final_train_reward": train_rewards[-1] if train_rewards else None,
            }
            sweep_log.append(result)

            is_better = (
                success_rate > best_success_rate or (
                    success_rate == best_success_rate
                    and mean_eval_rew > (best_result or {}).get("mean_eval_reward", float("-inf"))
                )
            )
            if is_better:
                best_success_rate = success_rate
                best_result = result
                model_path = os.path.join(
                    model_save_dir,
                    f"dqn_sweep_{bits_str}_{len(input_bits)}bit_cfg{ci}.pth",
                )
                agent.save(model_path)
                best_model_path = model_path

        # WANDB_HOOK: _wandb.finish()

        print(f"  Best config: {best_result['config'] if best_result else None}  "
              f"success={best_success_rate:.1%}")
        print(f"  Best model: {best_model_path}")
        return {
            "sweep_log": sweep_log,
            "best_config": best_result["config"] if best_result else None,
            "best_success_rate": best_success_rate,
            "best_model_path": best_model_path,
        }

    def solve(self, task: str, input_bits: List[int], generations: int = 20,
              training_episodes: int = 500, eval_episodes: int = 20,
              model_save_dir: str = "trained_models",
              use_sweep: bool = False) -> Dict[str, Any]:
        """EA → deterministic simulation → train fresh DQN → evaluate.

        use_sweep=True runs sweep_and_select() instead of a single train_and_evaluate().
        SLM TODO: decide use_sweep automatically based on available compute budget
        and the complexity of the evolved tile set.
        """
        parsed = self.parse_task(task)
        fitness_config = parsed["fitness_config"]

        print("\n[1/3] Running EA (retrying until valid grid)...")
        bits_str = "".join(map(str, input_bits))
        dict_filename = os.path.join(
            model_save_dir, f"tiles_ea_{bits_str}_{len(input_bits)}bit.py"
        )
        os.makedirs(model_save_dir, exist_ok=True)
        ea_result = run_until_complete(
            input_bits,
            generations=generations,
            fitness_config=fitness_config,
            output_filename=dict_filename,
        )

        selected_tiles = None
        selected_target_grid = None
        solution_source = "ea"
        dictionary_name = None

        if ea_result is not None:
            selected_tiles, selected_target_grid = ea_result
            dictionary_name = dict_filename
        else:
            # EA exhausted all attempts — fall back to a known-good reference dict
            print("  EA failed; trying reference dictionary...")
            ref_tiles, ref_grid = self._load_reference_solution(task, input_bits)
            if ref_tiles is not None and ref_grid is not None:
                selected_tiles, selected_target_grid = ref_tiles, ref_grid
                solution_source = "reference"
            else:
                rl_results: Dict[str, Any] = {
                    "skipped": True,
                    "reason": "EA failed and no reference dictionary available.",
                }
                return {
                    "task": task, "strategy": parsed["strategy"],
                    "fitness_config": fitness_config, "evaluation": {},
                    "simulation": {"success": False, "metrics": {}, "final_grid": None},
                    "rl_results": rl_results, "evolved_solution": None,
                    "solution_source": "none", "selected_target_grid": None,
                    "used_dictionary": None,
                }

        print("\n[2/3] Computing simulation metrics on EA result...")
        ea_simulation = self.run_deterministic_simulation(
            selected_tiles, input_bits, seed=self.seed
        )
        ea_evaluation = self.evaluate_solution(selected_tiles, input_bits, fitness_config)

        print("\n[3/3] Training and evaluating DQN on EA result...")
        if use_sweep:
            # SLM TODO: pass a physics-informed sweep config instead of defaults
            rl_results: Dict[str, Any] = self.sweep_and_select(
                selected_tiles,
                input_bits,
                selected_target_grid,
                training_episodes=max(10, training_episodes // 10),
                eval_episodes=eval_episodes,
                model_save_dir=model_save_dir,
            )
        else:
            rl_results = self.train_and_evaluate(
                selected_tiles,
                input_bits,
                selected_target_grid,
                training_episodes=training_episodes,
                eval_episodes=eval_episodes,
                model_save_dir=model_save_dir,
            )

        return {
            "task": task,
            "strategy": parsed["strategy"],
            "fitness_config": fitness_config,
            "evaluation": ea_evaluation,
            "simulation": ea_simulation,
            "rl_results": rl_results,
            "evolved_solution": selected_tiles,
            "solution_source": solution_source,
            "selected_target_grid": selected_target_grid,
            "used_dictionary": dictionary_name,
        }

    def save_solution_dictionary(self, tile_set: List[Dict[str, Any]], input_bits: List[int], strategy: str, target_grid: Optional[List[List[Optional[str]]]], output_dir: Optional[Path] = None) -> Optional[Path]:
        """Persist a successful EA-derived dictionary into the valid_dict package for later reuse."""
        if not tile_set or target_grid is None:
            return None

        if output_dir is None:
            output_dir = Path("valid_dict")
        output_dir.mkdir(parents=True, exist_ok=True)

        stem = f"tiles_{strategy}_ea_{len(input_bits)}bit"
        path = output_dir / f"{stem}.py"
        module_text = textwrap.dedent(f"""
        input_bits = {input_bits}

        tile_set = [
        {tile_set}
        ]

        target_grid = [
        {target_grid}
        ]
        """).strip() + "\n"
        path.write_text(module_text, encoding="utf-8")
        return path

    def _build_target_grid(self, tile_set: List[Dict[str, Any]], size: int) -> List[List[Optional[str]]]:
        """Make a placeholder target grid from the current tile set if needed."""
        return [[None for _ in range(size)] for _ in range(size)]

    def _grid_to_name_matrix(self, model) -> List[List[Optional[str]]]:
        width = model.grid.width
        height = model.grid.height
        name_grid = [[None for _ in range(width)] for _ in range(height)]
        if hasattr(model, "tile_agents"):
            for agent in model.tile_agents:
                if agent.pos is None:
                    continue
                x, y = agent.pos
                name_grid[y][x] = agent.tile_type
            return name_grid

        if hasattr(model, "target_grid"):
            for y, row in enumerate(model.target_grid):
                for x, value in enumerate(row):
                    if value is not None:
                        name_grid[y][x] = value
            return name_grid

        return name_grid

    def plot_grid(self, name_grid: List[List[Optional[str]]], title: str = "Structure") -> None:
        """Plot a grid of tile names with text annotations."""
        height = len(name_grid)
        width = len(name_grid[0]) if height else 0
        label_grid = np.zeros((height, width), dtype=int)
        labels = {}
        next_val = 1

        for y in range(height):
            for x in range(width):
                name = name_grid[y][x]
                if name is None:
                    label_grid[y, x] = 0
                    continue
                if name not in labels:
                    labels[name] = next_val
                    next_val += 1
                label_grid[y, x] = labels[name]

        plt.figure(figsize=(width, height))
        plt.imshow(label_grid, cmap="tab20", interpolation="nearest")
        plt.title(title)
        plt.colorbar(ticks=range(next_val))

        for y in range(height):
            for x in range(width):
                name = name_grid[y][x]
                if name is not None:
                    plt.text(x, y, name, ha="center", va="center", fontsize=6)
        plt.xticks(range(width))
        plt.yticks(range(height))
        plt.gca().invert_yaxis()
        plt.show()

    def plot_metrics(self, metrics: Dict[str, Any], title: str = "Metrics") -> None:
        names = list(metrics.keys())
        values = [metrics[k] for k in names]
        plt.figure(figsize=(8, 4))
        plt.bar(names, values)
        plt.title(title)
        plt.ylabel("Value")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()

    def explain_task_questions(self, task: str) -> None:
        task_lower = task.lower()
        if "generation" in task_lower or "generations" in task_lower:
            print("Note: the EA stage uses a default of 20 generations unless you specify a different number.")
        if "episode" in task_lower or "rl" in task_lower or "dqn" in task_lower:
            print("Note: the RL evaluation uses a default of 5 episodes unless you specify otherwise.")
        if "valid_dict" in task_lower or "dictionary" in task_lower or "target grid" in task_lower:
            print("Note: RL evaluation requires a valid target grid from a valid_dict module.")
        if "default" in task_lower and ("generation" in task_lower or "episode" in task_lower):
            print("You can leave the generation or episode prompt blank to use the default.")

    def report_results(self, result: Dict[str, Any]) -> None:
        print("\n=== Solver Report ===")
        print(f"Task: {result['task']}")
        print(f"Strategy: {result['strategy']}")
        print(f"Solution source: {result.get('solution_source', 'unknown')}")
        if result.get('used_dictionary'):
            print(f"Dictionary saved: {result['used_dictionary']}")

        print("\nDeterministic simulation metrics:")
        for k, v in result['simulation']['metrics'].items():
            print(f"  {k}: {v}")

        rl = result['rl_results']
        if rl.get('skipped'):
            print(f"\nRL training skipped: {rl.get('reason')}")
        else:
            print("\nRL training + evaluation:")
            print(f"  Training episodes : {rl['training_episodes']}")
            print(f"  Final train reward: {rl['final_training_reward']:.2f}" if rl.get('final_training_reward') is not None else "  Final train reward: N/A")
            print(f"  Eval episodes     : {rl['eval_episodes']}")
            print(f"  Success rate      : {rl['success_rate']:.1%} ({rl['successes']}/{rl['eval_episodes']})")
            print(f"  Mean reward       : {rl['mean_reward']:.2f}")
            print(f"  Best reward       : {rl['best_reward']:.2f}")
            print(f"  Model saved to    : {rl['model_path']}")

        if result['simulation'].get('success'):
            print("\nPlotting deterministic result grid...")
            self.plot_grid(result['simulation']['final_grid'], title="Deterministic best structure")
            self.plot_metrics(result['simulation']['metrics'], title="Deterministic metrics")
        else:
            print("\nDeterministic simulation failed; skipping grid plot.")
            print(f"  Metrics: {result['simulation']['metrics']}")

        if not rl.get('skipped') and rl.get('best_grid'):
            print("\nPlotting RL best structure...")
            self.plot_grid(rl['best_grid'], title=f"RL best structure (reward {rl['best_reward']:.1f})")

    def _is_full_success(self, state, env) -> bool:
        correct_tiles = 0
        for y in range(env.height):
            for x in range(env.width):
                if y < len(env.target_grid) and x < len(env.target_grid[0]):
                    cell = state[y][x]
                    if 0 <= cell < len(env.tile_set):
                        tile_name = env.tile_set[cell]["name"]
                        if env.target_grid[y][x] == tile_name:
                            correct_tiles += 1
        return correct_tiles == env.width * env.height


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run the DNA tile orchestrator pipeline.")
    parser.add_argument("--task", type=str, default="Sort bits with a stable tile assembly")
    parser.add_argument("--input-bits", type=str, default="0110")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--training-episodes", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--model-save-dir", type=str, default="trained_models")
    parser.add_argument("--output", type=str, default="orchestrator_result.json")

    args = parser.parse_args()
    input_bits = [int(c) for c in args.input_bits if c in "01"]

    orchestrator = Orchestrator()

    if args.interactive:
        run_chatbot(orchestrator)
        return

    result = orchestrator.solve(
        args.task,
        input_bits,
        generations=args.generations,
        training_episodes=args.training_episodes,
        eval_episodes=args.eval_episodes,
        model_save_dir=args.model_save_dir,
    )

    orchestrator.report_results(result)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=4)

    print(f"Orchestration completed. Results saved to {args.output}")


def run_chatbot(orchestrator: Orchestrator):
    print("DNA Tiles Chatbot CLI")
    print("Type 'exit' to quit.")

    while True:
        task = input("Enter task: ").strip()
        if task.lower() in {"exit", "quit"}:
            break

        if not task:
            print("Please enter a valid task description.")
            continue

        bits_input = input("Enter input bits (e.g. 0110): ").strip()
        input_bits = [int(c) for c in bits_input if c in "01"] or [0, 1, 1, 0]
        print(f"Using bits: {input_bits}")

        orchestrator.explain_task_questions(task)
        try:
            generations_input = input("Generations for EA (default 20): ").strip()
            generations = int(generations_input) if generations_input else 20
        except ValueError:
            print("Invalid generations input, using default 20.")
            generations = 20

        try:
            episodes_input = input("RL evaluation episodes (default 5): ").strip()
            episodes = int(episodes_input) if episodes_input else 5
        except ValueError:
            print("Invalid episodes input, using default 5.")
            episodes = 5

        use_rl = input("Run RL evaluation? (y/n): ").strip().lower() == "y"
        target_grid = None
        if use_rl:
            use_prebuilt_dict = input("Use a prebuilt valid_dict for RL target? (y/n): ").strip().lower() == "y"
            if use_prebuilt_dict:
                dict_name = input("Enter valid_dict module name (default tiles_dict_by_evolution_v2_multitry_06): ").strip() or "tiles_dict_by_evolution_v2_multitry_06"
                try:
                    module = import_module(f"valid_dict.{dict_name}")
                    target_grid = module.target_grid
                    print(f"Loaded RL dictionary {dict_name}")
                    print("RL target mode: using the selected prebuilt dictionary.")
                except Exception as exc:
                    print(f"Failed to load target dict: {exc}")
                    target_grid = None
            else:
                print("No prebuilt dictionary supplied; RL will use the learned deterministic structure from this run.")
                print("RL target mode: using the EA-learned structure produced during this run.")

        parsed = orchestrator.parse_task(task)
        print("\n=== Execution plan ===")
        print(f"Strategy: {parsed['strategy']}")
        print(f"Fitness config: {parsed['fitness_config']}")
        print(f"EA generations: {generations}")
        print(f"RL episodes: {episodes}")
        if use_rl and target_grid is None:
            print("RL evaluation requested but target grid load failed; RL will be skipped.")

        result = orchestrator.solve(task, input_bits, generations=generations, episodes=episodes, target_grid=target_grid)
        orchestrator.report_results(result)

        refresh = input("Run another task? (y/n): ").strip().lower()
        if refresh != "y":
            break


if __name__ == "__main__":
    main()
