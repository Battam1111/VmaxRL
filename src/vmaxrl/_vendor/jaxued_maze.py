# Copyright the jaxued authors: Samuel Coward, Michael Beukman, Jakob Foerster.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License.  You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the
# License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied.  See the License for the specific language governing
# permissions and limitations under the License.
#
# ORIGIN.  https://github.com/DramaCow/jaxued, commit 0f8f1284677375b889e4f13a32c9617cd009f8c4
# (2025-09-08): the maze package's env, level and util modules (from util, only
# make_level_generator).  The same code ships on PyPI as jaxued==0.0.1.  The licence is
# stated in that project's pyproject.toml and PyPI metadata (Apache-2.0); the repository
# carries no LICENSE or NOTICE file of its own.  Please cite: Coward, Beukman, Foerster,
# "JaxUED: A simple and useable UED library in Jax", arXiv:2403.13091.
#
# THIS FILE WAS MODIFIED BY VMAXRL (2026-10-05).  What changed, and nothing else:
#   1. flax.struct dataclasses -> typing.NamedTuple (same fields, same order); chex type hints
#      and the gymnax action space removed.  No third-party import is left but jax/numpy.
#   2. The UnderspecifiedEnv base class and its jit-decorated step/reset_to_level methods are
#      replaced by plain functions (step_agent, init_state_from_level, get_obs_*), so the
#      caller decides what is compiled and the environment parameters can be program inputs.
#   3. step_agent returns (state, reached_goal) instead of (state, reward): the reward and the
#      time limit are decided by vmaxrl/envs_taskpool.py from per-lane slot values.  The
#      penalize_time reward of the original is not carried.
#   4. normalize_obs is not carried (observations stay uint8; the consumer scales them).
#   5. Not carried: the renderer, the level mutators, Level.pad_to_shape/stack/load_prefabs,
#      and all prefab levels but four (TrivialMaze, SixteenRooms, Labyrinth, StandardMaze).
#   6. init_state_from_level creates `time` and `terminal` as int32 and bool arrays (the
#      original stores the Python values 0 and False, which jit turns into the same values).
#   7. max_height, max_width and agent_view_size are function arguments instead of attributes.
# The arithmetic of every carried function is unchanged, operation for operation; the
# equivalence with jaxued==0.0.1 is checked by tests/test_envs_taskpool.py (it runs where
# jaxued is installed).
"""Maze (a minigrid-style navigation task) from jaxued, carried in the package."""
from enum import IntEnum
from typing import Any, Callable, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp


class Actions(IntEnum):
    left = 0    # Turn left
    right = 1   # Turn right
    forward = 2  # Move forward
    pickup = 3  # Pick up an object
    drop = 4    # Drop an object
    toggle = 5  # Toggle/activate an object
    done = 6    # Done completing task


N_ACTIONS = len(Actions)

OBJECT_TO_INDEX = {
    "unseen": 0,
    "empty": 1,
    "wall": 2,
    "floor": 3,
    "door": 4,
    "key": 5,
    "ball": 6,
    "box": 7,
    "goal": 8,
    "lava": 9,
    "agent": 10,
}

COLOR_TO_INDEX = {
    'red': 0,
    'green': 1,
    'blue': 2,
    'purple': 3,
    'yellow': 4,
    'grey': 5,
}

# Map of agent direction indices to vectors
DIR_TO_VEC = jnp.array([
    (1, 0),   # right
    (0, 1),   # down
    (-1, 0),  # left
    (0, -1),  # up
], dtype=jnp.int8)


class Level(NamedTuple):
    """One level (or, with a leading axis, a stack of levels).  wall_map (H, W) bool;
    goal_pos and agent_pos (2,) uint32 as (x, y); agent_dir uint8; width, height ints."""
    wall_map: Any
    goal_pos: Any
    agent_pos: Any
    agent_dir: Any
    width: Any
    height: Any

    def replace(self, **kw):
        return self._replace(**kw)

    def is_well_formatted(self):
        wall_map_is_binary = jnp.all((self.wall_map == 0) | (self.wall_map == 1))
        agent_goal_pos_distinct = ~(jnp.all(self.agent_pos == self.goal_pos))
        agent_dir_valid = (0 <= self.agent_dir) & (self.agent_dir <= 4)
        agent_not_on_wall = ~(self.wall_map[self.agent_pos[1], self.agent_pos[0]])
        goal_not_on_wall = ~(self.wall_map[self.goal_pos[1], self.goal_pos[0]])
        agent_within_bounds = ((0 <= self.agent_pos[0]) & (self.agent_pos[0] < self.width)
                               & (0 <= self.agent_pos[1]) & (self.agent_pos[1] < self.height))
        goal_within_bounds = ((0 <= self.goal_pos[0]) & (self.goal_pos[0] < self.width)
                              & (0 <= self.goal_pos[1]) & (self.goal_pos[1] < self.height))
        return (wall_map_is_binary & agent_goal_pos_distinct & agent_dir_valid
                & agent_not_on_wall & goal_not_on_wall & agent_within_bounds
                & goal_within_bounds)

    @classmethod
    def from_str(cls, level_str):
        level_str = level_str.strip()
        rows = level_str.split('\n')
        nrows = len(rows)
        assert all(len(row) == len(rows[0]) for row in rows), "All rows must have same length"
        ncols = len(rows[0])

        wall_map = np.zeros((nrows, ncols), dtype=bool)
        goal_pos = []
        agent_pos = None
        agent_dir = None

        for y, row in enumerate(rows):
            for x, c in enumerate(row):
                if c == '#':
                    wall_map[y, x] = True
                elif c == 'G':
                    goal_pos.append((x, y))
                elif c == '>':
                    assert agent_pos is None, "Agent position can only be set once."
                    agent_pos, agent_dir = (x, y), 0
                elif c == 'v':
                    assert agent_pos is None, "Agent position can only be set once."
                    agent_pos, agent_dir = (x, y), 1
                elif c == '<':
                    assert agent_pos is None, "Agent position can only be set once."
                    agent_pos, agent_dir = (x, y), 2
                elif c == '^':
                    assert agent_pos is None, "Agent position can only be set once."
                    agent_pos, agent_dir = (x, y), 3
                elif c == '.':
                    pass
                else:
                    raise Exception("Unexpected character.")

        assert len(goal_pos) > 0, "Goal position not set."
        assert agent_pos is not None, "Agent position not set."

        return Level(jnp.array(wall_map),
                     *map(lambda x: jnp.array(x, dtype=jnp.uint32), (goal_pos[0], agent_pos)),
                     jnp.array(agent_dir, dtype=jnp.uint8), ncols, nrows)


class EnvState(NamedTuple):
    agent_pos: Any
    agent_dir: Any
    goal_pos: Any
    wall_map: Any
    maze_map: Any
    time: Any
    terminal: Any

    def replace(self, **kw):
        return self._replace(**kw)


# ---- level generation (util module, make_level_generator) ------------------------------------
def make_level_generator(height: int, width: int, n_walls: int) -> Callable[[Any], Level]:
    """This takes in a height, width and number of walls and returns a function that takes in a
    PRNGKey and returns a level."""
    def sample(rng) -> Level:
        max_w, max_h = width, height
        all_pos = jnp.arange(max_w * max_h, dtype=jnp.uint32)
        valid_mask = (all_pos % max_w < width) & (all_pos < max_w * height)

        rng_wall, rng_agent_pos, rng_agent_dir, rng_goal = jax.random.split(rng, 4)

        choices = jax.random.choice(rng_wall, max_w * max_h, shape=(max_w * max_h,),
                                    p=valid_mask, replace=True)
        choices = jnp.where(all_pos < n_walls, choices, choices[0])
        occupied_mask = jnp.zeros(max_w * max_h, dtype=jnp.bool_).at[choices].set(
            n_walls > 0) | ~valid_mask
        wall_map = occupied_mask.reshape(max_h, max_w)

        # Reset agent position + dir
        agent_idx = jax.random.choice(rng_agent_pos, all_pos, shape=(1,),
                                      p=(~occupied_mask).astype(jnp.float32))
        occupied_mask = occupied_mask.at[agent_idx].set(True)
        agent_pos = jnp.array([agent_idx % max_w, agent_idx // max_w], dtype=jnp.uint32).flatten()

        # Reset agent direction
        agent_dir = jax.random.choice(rng_agent_dir, jnp.arange(len(DIR_TO_VEC), dtype=jnp.uint8))

        # Reset goal position
        goal_idx = jax.random.choice(rng_goal, all_pos, shape=(1,),
                                     p=(~occupied_mask).astype(jnp.float32))
        goal_pos = jnp.array([goal_idx % max_w, goal_idx // max_w], dtype=jnp.uint32).flatten()

        return Level(wall_map, goal_pos, agent_pos, agent_dir, width, height)

    return sample


# ---- env module --------------------------------------------------------------------------
def make_maze_map(level: Level, padding=0, ignore_goal=False):
    """A single array map of the entire level: walls and the goal, not the agent."""
    # Expand maze map to H x W x C
    empty = jnp.array([OBJECT_TO_INDEX['empty'], 0, 0], dtype=jnp.uint8)
    wall = jnp.array([OBJECT_TO_INDEX['wall'], COLOR_TO_INDEX['grey'], 0], dtype=jnp.uint8)
    maze_map = jnp.array(jnp.expand_dims(level.wall_map, -1), dtype=jnp.uint8)
    maze_map = jnp.where(maze_map > 0, wall, empty)

    goal = jnp.array([OBJECT_TO_INDEX['goal'], COLOR_TO_INDEX['green'], 0], dtype=jnp.uint8)
    goal_x, goal_y = level.goal_pos
    maze_map = jax.lax.select(ignore_goal, maze_map, maze_map.at[goal_y, goal_x, :].set(goal))

    if padding > 0:
        maze_map_padded = jnp.tile(wall.reshape((1, 1, *empty.shape)),
                                   (maze_map.shape[0] + 2 * padding,
                                    maze_map.shape[1] + 2 * padding, 1))
        maze_map_padded = maze_map_padded.at[padding:-padding, padding:-padding, :].set(maze_map)

        # Add surrounding walls
        wall_start = padding - 1  # start index for walls
        wall_end_y = maze_map_padded.shape[0] - wall_start - 1
        wall_end_x = maze_map_padded.shape[1] - wall_start - 1
        maze_map_padded = maze_map_padded.at[wall_start, wall_start:wall_end_x + 1, :].set(wall)
        maze_map_padded = maze_map_padded.at[wall_end_y, wall_start:wall_end_x + 1, :].set(wall)
        maze_map_padded = maze_map_padded.at[wall_start:wall_end_y + 1, wall_start, :].set(wall)
        maze_map_padded = maze_map_padded.at[wall_start:wall_end_y + 1, wall_end_x, :].set(wall)

        return maze_map_padded
    else:
        return maze_map


def init_state_from_level(level: Level, agent_view_size: int = 5) -> EnvState:
    maze_map = make_maze_map(level, agent_view_size - 1)
    return EnvState(
        agent_pos=jnp.array(level.agent_pos, dtype=jnp.uint32),
        agent_dir=jnp.array(level.agent_dir, dtype=jnp.uint8),
        goal_pos=jnp.array(level.goal_pos, dtype=jnp.uint32),
        wall_map=jnp.array(level.wall_map, dtype=jnp.bool_),
        maze_map=maze_map,
        time=jnp.int32(0),
        terminal=jnp.bool_(False),
    )


def get_full_obs_image(state: EnvState, max_height=13, max_width=13, agent_view_size=5):
    """The complete grid (max_height, max_width, 3) uint8, agent drawn in with its direction."""
    padding = agent_view_size - 1
    obs = jax.lax.dynamic_slice(state.maze_map, (padding, padding, 0), (max_height, max_width, 3))
    obs = obs.at[state.agent_pos[1], state.agent_pos[0]].set(
        jnp.array([OBJECT_TO_INDEX['agent'], COLOR_TO_INDEX['red'], state.agent_dir],
                  dtype=jnp.uint8))
    return obs.astype(jnp.uint8)


def get_partial_obs_image(state: EnvState, agent_view_size=5, see_agent=False):
    """The (agent_view_size, agent_view_size, 3) uint8 view ahead of the agent."""
    dir_vec = DIR_TO_VEC[state.agent_dir]

    obs_fwd_bound1 = state.agent_pos
    obs_fwd_bound2 = state.agent_pos + dir_vec * (agent_view_size - 1)

    side_offset = agent_view_size // 2
    obs_side_bound1 = state.agent_pos + (dir_vec == 0) * side_offset
    obs_side_bound2 = state.agent_pos - (dir_vec == 0) * side_offset

    all_bounds = jnp.stack([obs_fwd_bound1, obs_fwd_bound2, obs_side_bound1, obs_side_bound2])

    # Clip obs to grid bounds appropriately
    padding = agent_view_size - 1
    xmin, ymin = jnp.min(all_bounds, 0) + padding
    obs = jax.lax.dynamic_slice(state.maze_map, (ymin, xmin, 0),
                                (agent_view_size, agent_view_size, 3))

    obs = (state.agent_dir == 0) * jnp.rot90(obs, 1) + \
          (state.agent_dir == 1) * jnp.rot90(obs, 2) + \
          (state.agent_dir == 2) * jnp.rot90(obs, 3) + \
          (state.agent_dir == 3) * jnp.rot90(obs, 4)

    if see_agent:
        obs = obs.at[-1, side_offset].set(
            jnp.array([OBJECT_TO_INDEX['agent'], COLOR_TO_INDEX['red'], state.agent_dir],
                      dtype=jnp.uint8))

    image = obs.astype(jnp.uint8)
    return image.transpose(1, 0, 2)


def step_agent(state: EnvState, action, max_height=13, max_width=13):
    """-> (state with the new position/direction/terminal, reached_goal bool).

    The original _step_agent, minus the reward (see the header, change 3)."""
    # Update agent position (forward action)
    fwd_pos = jnp.minimum(
        jnp.maximum(state.agent_pos + (action == Actions.forward) * DIR_TO_VEC[state.agent_dir], 0),
        jnp.array([max_width - 1, max_height - 1], dtype=jnp.uint32)
    )

    # Can't go past wall or goal
    fwd_pos_has_wall = state.wall_map[fwd_pos[1], fwd_pos[0]]
    fwd_pos_has_goal = jnp.logical_and(fwd_pos[0] == state.goal_pos[0],
                                       fwd_pos[1] == state.goal_pos[1])
    fwd_pos_blocked = jnp.logical_or(fwd_pos_has_wall, fwd_pos_has_goal)
    agent_pos = (fwd_pos_blocked * state.agent_pos + (~fwd_pos_blocked) * fwd_pos).astype(jnp.uint32)

    # Update agent direction (left_turn or right_turn action)
    agent_dir_offset = 0 + (action == Actions.right) - (action == Actions.left)
    agent_dir = (state.agent_dir + agent_dir_offset) % 4

    return (state.replace(agent_pos=agent_pos, agent_dir=agent_dir, terminal=fwd_pos_has_goal),
            fwd_pos_has_goal)


# ---- prefabs (level module), kept for tests and examples --------------------------------------
TrivialMaze = """
...
.#.
>#G
"""

SixteenRooms = """
...#..#..#...
.>.......#...
...#..#......
#.###.##.###.
...#.........
......#..#...
##.#.##.###.#
...#.....#...
...#..#......
.####.##.#.##
...#..#..#...
......#....G.
...#.....#...
"""

Labyrinth = """
.............
.###########.
.#.........#.
.#.#######.#.
.#.#.....#.#.
.#.#.###.#.#.
.#.#.#G#.#.#.
.#.#.#.#.#.#.
.#...#...#.#.
.#########.#.
.....#.....#.
####.#.#####.
>....#.......
"""

StandardMaze = """
.....#>...#..
.###.####.##.
.#...........
.########.###
........#....
######.#####.
....#..#.....
.##...##.####
..#.#..#...#.
#.#.##.###.#.
#.#..#...#...
#.##.###.###.
...#..G#.#...
"""

prefabs = {
    "TrivialMaze": TrivialMaze.strip(),
    "SixteenRooms": SixteenRooms.strip(),
    "Labyrinth": Labyrinth.strip(),
    "StandardMaze": StandardMaze.strip(),
}
