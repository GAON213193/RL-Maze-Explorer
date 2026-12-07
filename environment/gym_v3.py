"""Range vision, two-turn recharge, mixed navigation/return practice.

Lesson generation may use evaluator paths to construct a solvable situation.
These paths and the lesson label are NEVER part of policy observations.
"""
from collections import deque
import heapq
import math
import numpy as np
from gymnasium import spaces
from .gym_v2 import ExplorationEnv
from .robot_v3 import ExplorationRobotV6
from .robot import Config, DIRECTIONS, FORWARD, LEFT, RIGHT, CHARGE, OPEN, STATION, GOAL

PROFILE = 'sensor-map-v6'

class KnownMap:
    def __init__(self, memory):
        self.memory = memory
    def is_open(self, position):
        x, y = position
        return 0 <= y < len(self.memory) and 0 <= x < len(self.memory[y]) and self.memory[y][x] in (OPEN, STATION, GOAL)
REVISIT_WINDOW = 64


def energy_route(maze, position, direction, target):
    """Evaluator-only shortest energy path in half units, with rotations."""
    start = (*position, direction)
    queue = [(0, start)]
    costs, previous = {start: 0}, {}
    while queue:
        cost, state = heapq.heappop(queue)
        if cost != costs[state]: continue
        x, y, d = state
        if (x, y) == target:
            actions = []
            while state != start:
                state, action = previous[state]
                actions.append(action)
            return cost, actions[::-1]
        dx, dy = DIRECTIONS[d]
        options = [(LEFT, (x,y,(d-1)%4), 1), (RIGHT, (x,y,(d+1)%4), 1)]
        if maze.is_open((x+dx,y+dy)):
            options.append((FORWARD, (x+dx,y+dy,d), 2))
        for action, nxt, step in options:
            if cost+step < costs.get(nxt, math.inf):
                costs[nxt] = cost+step
                previous[nxt] = (state, action)
                heapq.heappush(queue, (cost+step, nxt))
    raise ValueError('Target is unreachable')


class RangeChargeEnv(ExplorationEnv):
    def __init__(self, config=None, lesson_probability=0.3):
        config = config or Config(size=64, charge_turns=2, charge_threshold=0.5)
        if config.charge_turns != 2:
            raise ValueError('v3 requires charge_turns=2')
        if not 0 <= lesson_probability <= 1:
            raise ValueError('lesson_probability must be between 0 and 1')
        super().__init__(config)
        self.robot = ExplorationRobotV6(config)
        self.observation_space.spaces['map'] = spaces.Box(0, 1, (64*64*7,), np.float32)
        if self.config.size > 64: raise ValueError('Full map supports sizes up to 64')
        self.lesson_probability = lesson_probability
        self.observation_space.spaces['state'] = spaces.Box(-1, 1, (16,), np.float32)
        self.scenario = 'navigation'
        self.returned = False
        self.charged_after_return = False
        self.left_station = False
        self.moves_after_charge = 0
        self.recent_headings = deque(maxlen=REVISIT_WINDOW)
        self._return_cache = {}

    def _encode(self, obs):
        encoded = super()._encode(obs)
        encoded['state'] = np.append(encoded['state'], np.float32(obs['forward_range']/(obs['size']-1))).astype(np.float32)
        # Reuse relative station direction slots for the next known route direction.
        cost, actions = self._known_return()
        if actions:
            turn = actions[0]
            encoded['state'][11] = 1.0 if turn == FORWARD else 0.0
            encoded['state'][12] = -1.0 if turn == LEFT else (1.0 if turn == RIGHT else 0.0)
        # Replace saturated capacity feature with return energy slack.
        encoded['state'][9] = np.clip((self.robot.energy_units-cost)/max(1,self.robot.capacity_units), -1, 1)
        n = obs['size']
        grid = np.zeros((64,64,7), dtype=np.float32)
        grid[:n,:n,0] = np.asarray(obs['memory']) == 1
        grid[:n,:n,1] = np.isin(np.asarray(obs['memory']), [OPEN, STATION, GOAL])
        for x,y in self.visited: grid[y,x,2] = 1
        x,y = obs['position']; grid[y,x,3] = 1
        grid[:n,:n,4] = np.asarray(obs['memory']) == GOAL
        grid[:n,:n,5] = np.asarray(obs['memory']) == -1
        sx,sy = obs['start']; grid[sy,sx,6] = 1
        encoded['map'] = grid.reshape(-1)
        return encoded

    def _known_return(self):
        key = (self.robot.position, self.robot.direction)
        signature = tuple(map(tuple,self.robot.memory))
        if signature != getattr(self, '_memory_signature', None):
            self._return_cache.clear()
            self._memory_signature = signature
        if key in self._return_cache: return self._return_cache[key]
        try:
            result = energy_route(KnownMap(self.robot.memory), self.robot.position, self.robot.direction, self.robot.maze.start)
            self._return_cache[key] = result
            return result
        except ValueError:
            return self.robot.capacity_units, []

    def reset(self, *, seed=None, options=None):
        # Parent seeds Gymnasium and clears episode memory.
        self._return_cache.clear()
        super().reset(seed=seed)
        choice = (options or {}).get('scenario')
        if choice not in (None, 'navigation', 'return_practice'):
            raise ValueError('Unknown scenario')
        practice = choice == 'return_practice' or (choice is None and self.np_random.random() < self.lesson_probability)
        self.scenario = 'navigation'
        if practice and self._prepare_return():
            self.scenario = 'return_practice'
        self._return_cache.clear()
        self.visited = set(self.robot.trajectory)
        self.no_move = self.turn_streak = self.forward_moves = 0
        self.left_station = self.robot.position != self.robot.maze.start
        self.returned = False
        self.charged_after_return = False
        self.moves_after_charge = 0
        self.recent_headings.clear()
        self.charge_visit_counts = []
        self.action_trace = []
        self.return_margin_min = None
        self.last_charge_visits = len(self.visited)
        return self._encode(self.robot.observation()), {'scenario': self.scenario}

    def _prepare_return(self):
        """Walk 2..5 cells away, then lower charge enough to require a return.

        No agent learning actions occur here. Memory contains only the observed
        outbound walk. If no suitable feasible state is found, reset to normal.
        """
        robot = self.robot
        original_maze = robot.maze
        target_moves = int(self.np_random.integers(2, 6))
        walked = 0
        previous = None
        for _ in range(target_moves):
            x,y = robot.position
            options = [(d,(x+dx,y+dy)) for d,(dx,dy) in enumerate(DIRECTIONS)
                       if robot.maze.is_open((x+dx,y+dy)) and (x+dx,y+dy) != robot.maze.goal]
            fresh = [item for item in options if item[1] not in robot.trajectory]
            if fresh: options = fresh
            elif previous is not None:
                options = [item for item in options if item[1] != previous] or options
            if not options: break
            direction, target = options[int(self.np_random.integers(len(options)))]
            turns = (direction-robot.direction)%4
            rotations = [LEFT] if turns == 3 else [RIGHT]*turns
            for action in rotations + [FORWARD]:
                if robot.terminated or robot.truncated: break
                robot.step(action)
            if robot.terminated or robot.truncated: break
            previous = (x,y)
            walked += 1
        if walked >= 2 and not (robot.terminated or robot.truncated):
            back_cost, back_actions = energy_route(robot.maze, robot.position, robot.direction, robot.maze.start)
            goal_cost, _ = energy_route(robot.maze, robot.position, robot.direction, robot.maze.goal)
            energy = min(back_cost + int(self.np_random.integers(12, 25)), goal_cost - 1, robot.capacity_units // 2)  # up to six units spare
            if energy <= back_cost:
                robot.reset(maze=original_maze)
                return False
            end_direction = robot.direction
            for action in back_actions:
                if action == LEFT: end_direction = (end_direction-1)%4
                elif action == RIGHT: end_direction = (end_direction+1)%4
            after_charge, _ = energy_route(robot.maze, robot.maze.start, end_direction, robot.maze.goal)
            if energy < goal_cost and energy < robot.capacity_units :
                robot.energy_units = energy
                # Warm-up walk is context, not scored episode time/actions.
                robot.turns = robot.collisions = robot.charges = 0
                robot.last_collision = False
                robot._observe()
                return True
        robot.reset(maze=original_maze)
        return False

    def step(self, action):
        before = self.robot.position
        charged_before = self.robot.charges
        cost_before, _ = self._known_return()
        low_before = self.robot.energy_units <= cost_before + 8
        visited_before = len(self.visited)
        obs,reward,terminated,truncated,info = super().step(action)
        # Recent repeats remain visible even when a new cell is discovered.
        # Old visits expire so occasional returns need not incur a penalty.
        charged = self.robot.charges > charged_before
        if not charged and not (terminated or truncated):
            state = self.robot.position, self.robot.direction
            self.recent_headings.append(state)
            if self.recent_headings.count(state) >= 4:
                reward -= 0.02
        at_station = self.robot.position == self.robot.maze.start
        if low_before and not charged and not (terminated or truncated):
            cost_after, _ = self._known_return()
            reward += 0.02 * float(np.clip(cost_before-cost_after, -2, 2))
        if self.robot.charges and len(self.visited) > visited_before:
            reward += 0.05
        # Reward sensor discoveries only once; no oracle route to the exit.
        if self.robot.position != before and len(self.visited) == visited_before and not low_before:
            reward -= 0.005
        if self.robot.position != before:
            if self.robot.charges > 0: self.moves_after_charge += 1
            if at_station and self.left_station: self.returned = True
            if not at_station: self.left_station = True
        if charged:
            self.charge_visit_counts.append(len(self.visited)-self.last_charge_visits)
            self.last_charge_visits = len(self.visited)
        if charged and self.returned:
            self.charged_after_return = True
            if charged_before == 0:
                reward += 1.0
        cost_after, _ = self._known_return()
        margin = self.robot.energy_units-cost_after
        self.return_margin_min = margin if self.return_margin_min is None else min(self.return_margin_min, margin)
        self.action_trace.append([int(action), *self.robot.position, self.robot.direction, self.robot.energy_units, cost_after])
        info.update(action_trace=self.action_trace if terminated or truncated else [],
                    min_return_margin=self.return_margin_min,
                    scenario=self.scenario, charges=self.robot.charges,
                    returned_to_station=self.returned,
                    charged_after_return=self.charged_after_return,
                    success_after_charge=info['is_success'] and self.robot.charges > 0,
                    moves_after_charge=self.moves_after_charge,
                    charge_completed=charged, new_cells_between_charges=list(self.charge_visit_counts),
                    new_cells_since_charge=len(self.visited)-self.last_charge_visits)
        return obs,reward,terminated,truncated,info
