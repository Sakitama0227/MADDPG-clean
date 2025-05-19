from pettingzoo.utils import ParallelEnv
from gymnasium.spaces import Discrete, Box
import numpy as np

print("GridWorldEnv is loaded")

NUM_AGENTS = 2
GRID_SIZE = 30
NUM_ACTIONS = 9

# 9 个动作映射：上下左右、对角、不动
ACTION_MAP = {
    0: (-1, 0),   # 上
    1: (1, 0),    # 下
    2: (0, -1),   # 左
    3: (0, 1),    # 右
    4: (-1, -1),  # ↖
    5: (-1, 1),   # ↗
    6: (1, -1),   # ↙
    7: (1, 1),    # ↘
    8: (0, 0),    # 原地
}

class GridWorldEnv(ParallelEnv):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        self.agents = [f"agent_{i}" for i in range(NUM_AGENTS)]
        self.possible_agents = self.agents[:]

        self.grid_size = GRID_SIZE
        self.render_mode = render_mode

        # 动作空间
        self.action_spaces = {agent: Discrete(NUM_ACTIONS) for agent in self.agents}

        # 观测空间：自己的坐标（2），另一个agent相对坐标（2），目标点相对坐标（2）=> 共6维
        self.observation_spaces = {
            agent: Box(low=-GRID_SIZE, high=GRID_SIZE, shape=(6,), dtype=np.int32)
            for agent in self.agents
        }

        self.reset()

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.positions = {}
        self.goals = {}
        self.terminated = {agent: False for agent in self.agents}

        for agent in self.agents:
            # 随机起点
            self.positions[agent] = np.random.randint(0, self.grid_size, size=(2,))
            # 随机终点，确保与起点不同
            while True:
                goal = np.random.randint(0, self.grid_size, size=(2,))
                if not np.array_equal(goal, self.positions[agent]):
                    break
            self.goals[agent] = goal

        observations = {agent: self._get_observation(agent) for agent in self.agents}
        return observations

    def step(self, actions):
        rewards = {}
        observations = {}
        terminations = {}
        truncations = {}
        infos = {}

        # 更新每个 agent 的位置
        for agent, action in actions.items():
            move = ACTION_MAP[action]
            new_pos = self.positions[agent] + np.array(move)
            new_pos = np.clip(new_pos, 0, self.grid_size - 1)  # 防止越界
            self.positions[agent] = new_pos

        # 计算观测和奖励
        for agent in self.agents:
            obs = self._get_observation(agent)
            goal = self.goals[agent]
            pos = self.positions[agent]
            dist = np.linalg.norm(goal - pos)

            # 奖励可以自定义：这里简单用负距离
            reward = -dist

            # 可加入终点判定逻辑
            done = np.array_equal(pos, goal)
            self.terminated[agent] = done

            observations[agent] = obs
            rewards[agent] = reward
            terminations[agent] = done
            truncations[agent] = False
            infos[agent] = {"goal": goal, "position": pos}

        return observations, rewards, terminations, truncations, infos

    def _get_observation(self, agent):
        """返回包括自身坐标、与另一个 agent 的相对位置、与目标的相对位置"""
        self_pos = self.positions[agent]
        goal_pos = self.goals[agent]
        other_agent = [a for a in self.agents if a != agent][0]
        other_pos = self.positions[other_agent]
        relative_to_other = other_pos - self_pos
        relative_to_goal = goal_pos - self_pos
        return np.concatenate([self_pos, relative_to_other, relative_to_goal])

    def render(self):
        grid = np.full((self.grid_size, self.grid_size), ".", dtype=str)

        for agent, pos in self.positions.items():
            x, y = pos
            grid[x, y] = agent[-1]  # 用编号表示
        print("\n".join(" ".join(row) for row in grid))
        print()
