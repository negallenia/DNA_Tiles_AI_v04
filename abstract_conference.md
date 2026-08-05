# Autonomous Design of DNA Tile Computing Structures via Language-Model-Guided Evolutionary and Reinforcement Learning

---

**Motivation.**
DNA tile self-assembly (Winfree 1998) encodes Boolean logic as spontaneously
crystallising two-dimensional lattices, where each tile's sticky-end glues
determine which neighbours bind.  Designing thermodynamically stable tile pools
for arbitrary algorithms is an open challenge: purely random evolutionary search
over glue-identity spaces of size 8^N is computationally intractable, while
hand-designed tile sets (Woods et al., Nature 2019) require expert derivation
per algorithm.  We present a machine learning framework that automates this
design process end-to-end.

**Method.**
Our system composes three AI layers on top of a kinetic Tile Assembly Model
(kTAM) simulator:

*(1) Language-model layer* translates a natural-language algorithm description
(e.g., "sort 4 bits") into a structured tile pool.  For sorting, the pool
encodes an odd-even transposition sort as AND/OR comparator gates.  The key
design: four **comparison-result signals** {V_s00, V_s01, V_s10, V_s11} on the
N/S glue faces uniquely identify each (lower-bit, upper-bit) input scenario.
The correct AND and OR tile for the same scenario share the same signal, forming
a cooperative two-bond configuration (W-glue bond + N/S signal bond) that is
thermodynamically stable.  Wrong tiles carry a mismatched signal, retain only
one bond, and are replaced by error correction within tens of simulation steps.

*(2) Evolutionary agent* optimises only the thermodynamic bond strengths in
[0.6, 2.4] arbitrary units.  With glue identities fixed by design, the search
space reduces to continuous strength tuning.  A population of 72 individuals
is evaluated on 4 random input patterns per generation using a composite fitness
(sorting correctness 0.50, output fill 0.10, assembly fill 0.40).  Early
stopping at fitness ≥ 0.999 typically triggers within 10 generations.

*(3) Dueling Double DQN agent* learns to physically place tiles in the kTAM
environment.  The 2-channel observation (tile index + E-glue bit value) gives
the agent information about which bit is exposed at each grid position.  Valid
actions are restricted to rightward growth with W-glue compatibility checks.
After each placement, 5 kTAM equilibration steps provide physics-aware reward.

**Results.**
For n=4 bits with a 4×6 grid (n+2 columns — the theoretical minimum for n
comparator stages, per Winfree 1998):

- EA reaches fitness 1.0 in ≤ 10 generations for all attempts tested
- Verified sorting correctness on all 2⁴ = 16 input permutations in 800 kTAM
  simulation steps per input
- DDQN achieves > 80% correct assembly rate after 200 training episodes

**Significance.**
The key insight — that **algorithm logic** (discovered by language model
reasoning) and **thermodynamic stability** (optimised by evolutionary search)
are separable — reduces automated molecular algorithm design from intractable
random search to efficient parameter optimisation.  The EA and DDQN pipeline
are fully algorithm-agnostic; changing the target algorithm requires only
replacing the language-model-provided tile pool function, with no other
modifications.  This provides a reusable substrate for arbitrary DNA tile
algorithms (XOR gates, binary counters, pattern recognition circuits).

**References.**  Winfree, E. (1998). *Algorithmic self-assembly of DNA*, STOC.
Rothemund, P. et al. (2004). *DNA Sierpinski triangles*, PLOS Biology.
Woods, D. et al. (2019). *Diverse and robust molecular algorithms*, Nature.

---
*Note on LLM use: Large language models were used for code assistance, editing,
and parameter reasoning during the development of this system.  The SLM
component described in the method is part of the proposed architecture and is
currently implemented as a rule-based orchestrator; full LLM integration is
future work.*
