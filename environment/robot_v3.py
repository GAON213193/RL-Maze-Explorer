"""Near junction detail (0..3 forward cells), far axial range only."""
from .robot import RobotEnv, DIRECTIONS, UNKNOWN, OPEN, WALL, GOAL, STATION


class RangeRobotEnv(RobotEnv):
    def _observe(self):
        n = self.maze.size
        px, py = self.position
        dx, dy = DIRECTIONS[self.direction]
        rx, ry = -dy, dx
        self.visible = set()
        self.forward_range = 0
        new = 0

        def reveal(x, y, detail):
            nonlocal new
            if not (0 <= x < n and 0 <= y < n):
                return
            self.visible.add((x, y))
            if self.memory[y][x] == UNKNOWN:
                new += 1
            if detail:
                self.memory[y][x] = (STATION if (x, y) == self.maze.start else
                                     GOAL if (x, y) == self.maze.goal else self.maze.grid[y][x])
            elif self.memory[y][x] == UNKNOWN:
                # Far range reveals traversability, not new semantic landmarks.
                self.memory[y][x] = self.maze.grid[y][x]

        reveal(px, py, True)
        # Immediate left/right openings are visible, but nothing beyond that cell.
        for side in (-1, 1):
            reveal(px + side*rx, py + side*ry, True)
        for distance in range(1, n):
            x, y = px + distance*dx, py + distance*dy
            if not (0 <= x < n and 0 <= y < n):
                break
            reveal(x, y, distance <= 3)
            if not self.maze.is_open((x, y)):
                break
            self.forward_range = distance
            if distance <= 3:
                for side in (-1, 1):
                    reveal(x + side*rx, y + side*ry, True)
        return new

    def observation(self):
        obs = super().observation()
        obs['forward_range'] = self.forward_range
        return obs


class FullMapRobotEnv(RangeRobotEnv):
    """Public topology, hidden exit identity, goal-independent battery."""
    def reset(self, seed=None, maze=None, direction=None):
        from .maze_generator import generate_maze
        from .robot import inward_direction
        from collections import deque
        import random
        if maze is None:
            maze = generate_maze(self.config.size, self.config.algorithm, seed)
            rng = random.Random(seed)
            n = maze.size
            ports = [maze.goal]
            for x,y in [(k,0) for k in range(1,n-1)] + [(k,n-1) for k in range(1,n-1)] + [(0,k) for k in range(1,n-1)] + [(n-1,k) for k in range(1,n-1)]:
                if (x,y) == maze.start or (x,y) == maze.goal: continue
                dx = 1 if x == 0 else -1 if x == n-1 else 0
                dy = 1 if y == 0 else -1 if y == n-1 else 0
                if maze.is_open((x+dx,y+dy)):
                    ports.append((x,y))
            extras = ports[1:]
            rng.shuffle(extras)
            candidates = [ports[0]] + extras[:7]
            for x,y in candidates: maze.grid[y][x] = 0
            maze.goal = rng.choice(candidates)
        obs = super().reset(seed=seed, maze=maze, direction=direction)
        # Compute maximum round-trip cost to public boundary candidates, not the secret goal.
        from .gym_v3 import energy_route
        n = self.maze.size
        candidates = [(x,y) for y in range(n) for x in range(n)
                      if (x in (0,n-1) or y in (0,n-1)) and (x,y) != self.maze.start and self.maze.is_open((x,y))]
        costs = []
        for target in candidates:
            out, actions = energy_route(self.maze, self.maze.start, self.direction, target)
            d = self.direction
            for action in actions:
                if action == 1: d = (d-1)%4
                elif action == 2: d = (d+1)%4
            back, _ = energy_route(self.maze, target, d, self.maze.start)
            costs.append(out+back)
        import math
        self.capacity_units = max(1, math.ceil(1.5*max(costs, default=2)))
        self.energy_units = self.capacity_units
        return self.observation()

    def _observe(self):
        new = super()._observe()
        for y,row in enumerate(self.maze.grid):
            for x,value in enumerate(row):
                if self.memory[y][x] == UNKNOWN:
                    self.memory[y][x] = value
        return new


class ExplorationRobotV6(RangeRobotEnv):
    """Sensor-only memory; capacity based on maze size, not hidden exit."""
    def reset(self, seed=None, maze=None, direction=None):
        super().reset(seed=seed, maze=maze, direction=direction)
        # Bound the round trip to any potential boundary exit using only
        # interior topology, not the actual exit identity.
        from .gym_v3 import energy_route
        import math
        n = self.maze.size
        costs = []
        for y in range(1,n-1):
            for x in range(1,n-1):
                if x not in (1,n-2) and y not in (1,n-2): continue
                if not self.maze.is_open((x,y)): continue
                out, actions = energy_route(self.maze, self.maze.start, self.direction, (x,y))
                d = self.direction
                for a in actions:
                    if a == 1: d = (d-1)%4
                    elif a == 2: d = (d+1)%4
                back, _ = energy_route(self.maze, (x,y), d, self.maze.start)
                costs.append(out+back+8)
        self.capacity_units = max(20, math.ceil(1.5*max(costs, default=20)))
        self.energy_units = self.capacity_units
        return self.observation()
