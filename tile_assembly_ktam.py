from mesa import Model, Agent
from mesa.space import MultiGrid
import random
import numpy as np
import math

# uncomment next import for visualisation, also uncomment last parts (runs server and defines visualisation)
#from valid_dict.tiles_dict_by_evolution_v2_multitry_05 import tile_set, input_bits 


# ======================================================
# Tile Agent
# ======================================================
class TileAgent(Agent):
    def __init__(self, unique_id, model, tile_type, glues, permanent=False):
        super().__init__(unique_id, model)
        self.tile_type = tile_type
        self.glues = glues or {}
        self.permanent = permanent

    def step(self):
        if self.permanent:
            return

        x, y = self.pos
        total_energy = 0.0

        # Only check energy from neighbors (kTAM local energy)
        for dx, dy, dir_from, dir_to in [
            (0,1,'N','S'), (1,0,'E','W'),
            (0,-1,'S','N'), (-1,0,'W','E')
        ]:
            nx, ny = x + dx, y + dy
            if self.model.grid.out_of_bounds((nx, ny)):
                continue
            cell_contents = self.model.grid.get_cell_list_contents([(nx, ny)])
            if not cell_contents:
                continue
            neighbor = cell_contents[0]

            my_glue = self.glues.get(dir_from)
            neighbor_glue = neighbor.glues.get(dir_to)

            if my_glue and neighbor_glue and my_glue[0] == neighbor_glue[0]:
                total_energy += my_glue[1]

        # Standard kTAM detachment rule
        c_i = self.model.conc(self.tile_type)
        k_on = self.model.k_f * c_i
        k_off = k_on * math.exp(-self.model.beta * total_energy)
        p_detach = 1 - math.exp(-k_off * self.model.delta_t)

        if random.random() < p_detach:
            self.model.grid.remove_agent(self)
            self.model.tile_agents.discard(self)
            # return tile to solution (mass conservation)
            self.model.soup[self.tile_type] = self.model.soup.get(self.tile_type, 0) + 1


# ======================================================
# Tile Assembly Model
# Deterministic Geometry → +x growth only
# ======================================================
class TileAssemblyModel(Model):
    def __init__(self, width, height, tile_set,
                 k_f=1.0, delta_t=1.0, soup_attempts=10000,
                 soup=None, input_bits=None, conc_unit=1e-3, beta=2.5,
                 max_idle_steps=80, max_steps=None, seed=None):

        super().__init__()
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.grid = MultiGrid(width, height, torus=False)
        self.tile_set = tile_set
        self.tile_id = 0
        self.tile_agents = set()  # set for O(1) add/discard

        self.k_f = k_f
        self.delta_t = delta_t
        self.soup_attempts = soup_attempts

        self.soup = soup or {t['name']: 10000 for t in tile_set if not t['name'].startswith("Seed")}
        self.conc_unit = conc_unit
        self.beta = beta

        if input_bits is None:
            raise ValueError("input_bits must be provided.")

        self.input_bits = input_bits

        self.max_idle_steps = max_idle_steps
        self.idle_steps = 0
        # None means no step limit (only idle-steps limit applies)
        self.max_steps = max_steps
        self.step_count = 0
        self.running = True

        # map from name → tile-type dict
        self.tile_types_by_name = {t['name']: t for t in tile_set}

        # Create the vertical seed column
        self.init_seed()


    # --------------------------
    # Concentration function
    # --------------------------
    def conc(self, tile_name):
        return self.soup.get(tile_name, 0) * self.conc_unit


    # --------------------------
    # Seed initialization
    # Vertical column at x=0
    # --------------------------
    def init_seed(self):
        x = 0
        for y, bit in enumerate(self.input_bits):

            tile_name = f"Seed{bit}"
            tile_type = self.tile_types_by_name[tile_name]

            agent = TileAgent(self.tile_id, self, tile_name, tile_type['glues'], permanent=True)
            self.grid.place_agent(agent, (x, y))
            agent.pos = (x, y)

            self.tile_agents.add(agent)
            self.tile_id += 1


    # --------------------------
    # Energy for attachment
    # --------------------------
    def compute_total_energy_for_tile_at(self, tile_type, pos):
        x, y = pos
        total = 0.0

        for dx, dy, dir_from, dir_to in [
            (0,1,'N','S'), (1,0,'E','W'),
            (0,-1,'S','N'), (-1,0,'W','E')
        ]:
            nx, ny = x + dx, y + dy
            if self.grid.out_of_bounds((nx, ny)):
                continue

            neighbors = self.grid.get_cell_list_contents([(nx, ny)])
            if not neighbors:
                continue

            neighbor = neighbors[0]

            my_glue = tile_type['glues'].get(dir_from)
            neighbor_glue = neighbor.glues.get(dir_to)

            if my_glue and neighbor_glue and my_glue[0] == neighbor_glue[0]:
                total += my_glue[1]

        return total


    # --------------------------
    # Growth: rightward (+x) only.
    # All rows in the next column are exposed simultaneously once their
    # left neighbor is filled; ordering within a column is stochastic (kTAM).
    # Diagonal / top-down ordering is not enforced here because kTAM tiles
    # can detach: strict sequential exposure causes cascading collapses.
    # N/S comparator coordination is achieved through energy stability instead.
    # --------------------------
    def exposed_positions(self):
        positions = set()
        for tile in self.tile_agents:
            x, y = tile.pos
            nx, ny = x + 1, y
            if not self.grid.out_of_bounds((nx, ny)) and self.grid.is_cell_empty((nx, ny)):
                positions.add((nx, ny))

        return positions


    # --------------------------
    # One simulation step
    # --------------------------
    def step(self):

        if not self.running:
            return

        # Shuffle positions once; each is tried at most once per step
        candidate_positions = list(self.exposed_positions())
        random.shuffle(candidate_positions)
        any_attachment = False

        # Build available-names list once before the position loop
        names = [name for name, count in self.soup.items() if count > 0]

        for pos in candidate_positions:
            if not names:
                break

            weights = [self.soup[n] for n in names]
            chosen_name = random.choices(names, weights=weights, k=1)[0]
            tile_type = self.tile_types_by_name[chosen_name]

            c_i = self.conc(chosen_name)
            k_on = self.k_f * c_i
            p_attach = 1 - math.exp(-k_on * self.delta_t)

            total_energy = self.compute_total_energy_for_tile_at(tile_type, pos)

            if total_energy > 0 and random.random() < p_attach:
                new_tile = TileAgent(self.tile_id, self, chosen_name, tile_type['glues'])
                self.grid.place_agent(new_tile, pos)
                new_tile.pos = pos

                self.tile_agents.add(new_tile)
                self.tile_id += 1

                self.soup[chosen_name] -= 1
                any_attachment = True
                # Refresh names list after a soup change
                names = [name for name, count in self.soup.items() if count > 0]

        # Detachment step: shuffle agents for randomness without a scheduler
        agents_snapshot = list(self.tile_agents)
        random.shuffle(agents_snapshot)
        for agent in agents_snapshot:
            agent.step()

        self.step_count += 1

        # Quiescence detection
        if any_attachment:
            self.idle_steps = 0
        else:
            self.idle_steps += 1

        if self.idle_steps >= self.max_idle_steps or (
            self.max_steps is not None and self.step_count >= self.max_steps
        ):
            self.running = False

