from tile_assembly_ktam import TileAssemblyModel

# Canonical seed tiles — column 0; E-glues S_b0/S_b1 carry the input bit into column 1
SEED_TILES = [
    {"name": "Seed0", "glues": {"E": ("S_b0", 2.0)}, "role": "seed"},
    {"name": "Seed1", "glues": {"E": ("S_b1", 2.0)}, "role": "seed"},
]

# ======================================================
# Fitness Primitives 
# ======================================================

def _build_tile_set(evolved_tiles, input_bits):
    tile_set = list(evolved_tiles or [])
    required_seed_names = {f"Seed{bit}" for bit in set(input_bits)}
    has_required_seeds = all(any(tile.get("name") == name for tile in tile_set) for name in required_seed_names)

    if has_required_seeds:
        return tile_set

    return list(SEED_TILES) + tile_set


def run_simulation(evolved_tiles, input_bits, max_steps, max_idle_steps=80, seed=None):
    """Always runs the actual kTAM simulation; never short-circuits."""
    n = len(input_bits)
    width  = n + 2   # n comparator stages + seed + output
    height = n
    tile_set = _build_tile_set(evolved_tiles, input_bits)
    model = TileAssemblyModel(
        width=width,
        height=height,
        tile_set=tile_set,
        input_bits=input_bits,
        max_steps=max_steps,
        max_idle_steps=max_idle_steps,
        seed=seed,
    )
    while model.running:
        model.step()
    return model


def score_correctness(model, input_bits):
    """For sorting: compare flat output to sorted input."""
    # always read from the model's actual last column, regardless of grid width
    out_col = model.grid.width - 1
    height  = model.grid.height
    target  = sorted(input_bits)

    flat_output_bits = []
    for y in range(height):
        cell_tiles = model.grid.get_cell_list_contents([(out_col, y)])
        for t in cell_tiles:
            e_glue = t.glues.get("E", (None, 0))[0]
            if e_glue == "Out0_E":
                flat_output_bits.append(0)
            elif e_glue == "Out1_E":
                flat_output_bits.append(1)

    if len(flat_output_bits) == 0:
        return 0.0
    matches = sum(o == t for o, t in zip(flat_output_bits, target))
    return matches / len(target)


def score_output_fill(model):
    """Fraction of output column cells with *any* tile."""
    width = model.grid.width
    height = model.grid.height
    filled = sum(
        bool(model.grid.get_cell_list_contents([(width - 1, y)]))
        for y in range(height)
    )
    return filled / height


def score_assembly_fill(model):
    """Fraction of all non-seed cells (x > 0) that are occupied; rewards partial assembly."""
    width = model.grid.width
    height = model.grid.height
    total = (width - 1) * height
    if total == 0:
        return 0.0
    filled = sum(
        bool(model.grid.get_cell_list_contents([(x, y)]))
        for x in range(1, width)
        for y in range(height)
    )
    return filled / total

def score_tile_efficiency(evolved_tiles):
    """Incentivize fewer tiles (simpler solution)."""
    return 1.0 / (1.0 + len(evolved_tiles))

def score_no_deadlock(model):
    """Penalty if deadlock-like behavior detected."""
    # no flag for now, so just return 1.0
    return 1.0 if not getattr(model, "deadlocked", False) else 0.0
