"""
DNA Tiles Orchestrator — CLI entry point

Strict deterministic flow (no LLM):
  User input → EA (evolve until valid grid) → deterministic simulation
  → DQN training / evaluation → terminal report

Future: replace parse_task() keyword matching with a fine-tuned LLM solver.


"""

from orchestrator import Orchestrator


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def _ask_n_bits() -> list:
    """Ask for the number of bits; return a canonical all-zeros list used only for sizing."""
    while True:
        txt = input("Number of bits to sort (e.g. 4): ").strip()
        if not txt:
            continue
        try:
            n = int(txt)
            if n < 2:
                print("  Need at least 2 bits.")
                continue
            return [0] * n  # actual patterns are sampled inside fitness()
        except ValueError:
            print("  Enter a positive integer.")


def _ask_int(prompt: str, default: int) -> int:
    txt = input(f"{prompt} [{default}]: ").strip()
    return int(txt) if txt else default


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main() -> None:
    print()
    print("=" * 44)
    print("  DNA Tiles Orchestrator")
    print("=" * 44)
    print()

    task = input("Task (sorting): ").strip().lower() or "sorting"
    if task != "sorting":
        print("Only 'sorting' is supported at this time.")
        return

    bits              = _ask_n_bits()
    generations       = _ask_int("EA generations", default=20)
    training_episodes = _ask_int("DQN training episodes", default=500)
    eval_episodes     = _ask_int("DQN evaluation episodes", default=20)

    print()
    print(f"Task            : {task}")
    print(f"Bits (n)        : {len(bits)}")
    print(f"Generations     : {generations}")
    print(f"Train episodes  : {training_episodes}")
    print(f"Eval episodes   : {eval_episodes}")
    print()

    orc = Orchestrator()
    result = orc.solve(
        task=task,
        input_bits=bits,
        generations=generations,
        training_episodes=training_episodes,
        eval_episodes=eval_episodes,
    )
    orc.report_results(result)


# ProcessPoolExecutor on Windows requires this guard to prevent recursive spawning
if __name__ == "__main__":
    main()
