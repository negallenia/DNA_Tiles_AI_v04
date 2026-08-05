# validation_util_sorting.py

from typing import List, Dict

# --------------------------
# Load tile dictionary
# --------------------------
def load_tile_dict(filename: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location("tile_dict", filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.input_bits, module.tile_set, module.target_grid

# --------------------------
# Check if grid is fully populated
# --------------------------
def check_complete(grid: List[List[str]]) -> bool:
    for row in grid:
        if None in row:
            return False
    return True

# --------------------------
# Propagate bits through the grid (ignoring glues)
# --------------------------
def propagate_bits(target_grid: List[List[str]], input_bits: List[int]) -> List[int]:
    width = len(target_grid[0])
    height = len(target_grid)
    
    # Start with input bits in column 0
    bits = [input_bits[y] for y in range(height)]
    
    # Go column by column
    for col in range(1, width):
        for row in range(height):
            tile_name = target_grid[row][col]
            if tile_name is None:
                continue
            # Check if this is a comparator tile
            if "comparator" in tile_name.lower():
                # Find the row below to compare (if exists)
                if row < height - 1:
                    top = bits[row]
                    bottom = bits[row + 1]
                    # Comparator logic: sort top/bottom
                    bits[row] = min(top, bottom)
                    bits[row + 1] = max(top, bottom)
            # Output tiles do nothing, just carry bit
            elif "output" in tile_name.lower():
                continue
            else:
                # Seeds just carry bits
                continue
    
    return bits

# --------------------------
# Check if bits are sorted
# --------------------------
def check_sorted(bits: List[int], input_bits: List[int]) -> bool:
    return bits == sorted(input_bits)

# --------------------------
# Validate the grid
# --------------------------
def validate_grid(filename: str) -> bool:
    input_bits, tile_set, target_grid = load_tile_dict(filename)
    
    complete = check_complete(target_grid)
    output_bits = propagate_bits(target_grid, input_bits)
    sorted_correctly = check_sorted(output_bits, input_bits)
    
    print(f"Grid complete: {complete}")
    print(f"Output bits: {output_bits}")
    print(f"Sorted correctly: {sorted_correctly}")
    
    return complete and sorted_correctly

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    # Put the filename here directly
    filename = "tiles_dict_by_evolution_v2_multitry.py"
    valid = validate_grid(filename)
    print(f"Grid valid for sorting: {valid} for file {filename}")
