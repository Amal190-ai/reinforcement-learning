import numpy as np
import gymnasium as gym
from gymnasium import spaces

class MovingGoalGridWorldEnv(gym.Env):
    """
    Environnement Grid World avec goal mobile
    - Goal bouge aléatoirement entre épisodes ou pendant l'épisode
    - Deux modes: move_between_episodes, move_during_episode
    """
    
    def __init__(self, grid_size=5, obstacles=None, goal_move_prob=0.1, 
                 move_mode='between_episodes'):
        super(MovingGoalGridWorldEnv, self).__init__()
        
        self.grid_size = grid_size
        self.obstacles = obstacles if obstacles else [(1, 1), (2, 2), (3, 3)]
        self.goal_move_prob = goal_move_prob
        self.move_mode = move_mode  # 'between_episodes' ou 'during_episode'
        
        # Espaces
        self.action_space = spaces.Discrete(4)  # 0:Haut, 1:Bas, 2:Gauche, 3:Droite
        self.observation_space = spaces.Dict({
            'agent_pos': spaces.Box(low=0, high=grid_size-1, shape=(2,), dtype=np.int32),
            'goal_pos': spaces.Box(low=0, high=grid_size-1, shape=(2,), dtype=np.int32)
        })
        
        # Actions
        self.action_to_direction = {
            0: (-1, 0),  # Haut
            1: (1, 0),   # Bas
            2: (0, -1),  # Gauche
            3: (0, 1)    # Droite
        }
        
        self.agent_pos = None
        self.goal_pos = None
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Position initiale aléatoire de l'agent
        while True:
            self.agent_pos = (
                self.np_random.integers(0, self.grid_size),
                self.np_random.integers(0, self.grid_size)
            )
            if (self.agent_pos not in self.obstacles):
                break
        
        # Position initiale du goal (différente de l'agent et des obstacles)
        self._place_random_goal()
        
        return self._get_observation(), {}
    
    def _place_random_goal(self):
        """Place le goal à une position valide aléatoire"""
        while True:
            self.goal_pos = (
                self.np_random.integers(0, self.grid_size),
                self.np_random.integers(0, self.grid_size)
            )
            if (self.goal_pos not in self.obstacles and 
                self.goal_pos != self.agent_pos):
                break
    
    def step(self, action):
        # 1. Bouger l'agent
        direction = self.action_to_direction[action]
        new_agent_pos = (
            self.agent_pos[0] + direction[0],
            self.agent_pos[1] + direction[1]
        )
        
        if self._is_valid_position(new_agent_pos):
            self.agent_pos = new_agent_pos
        
        # 2. Bouger le goal (si mode during_episode)
        goal_moved = False
        if self.move_mode == 'during_episode':
            if self.np_random.random() < self.goal_move_prob:
                old_goal = self.goal_pos
                self._move_goal_randomly()
                goal_moved = True
                # CORRECTION ICI : convertir en tuple pour l'affichage
                print(f"Goal moved: {tuple(old_goal)} -> {tuple(self.goal_pos)}")
        
        # 3. Calculer récompense
        reward = self._get_reward()
        terminated = (self.agent_pos == self.goal_pos)
        truncated = False
        
        info = {
            'goal_moved': goal_moved,
            'distance_to_goal': self._manhattan_distance(self.agent_pos, self.goal_pos)
        }
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _move_goal_randomly(self):
        """Bouge le goal à une position adjacente valide"""
        possible_moves = []
        for direction in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            new_pos = (
                self.goal_pos[0] + direction[0],
                self.goal_pos[1] + direction[1]
            )
            if self._is_valid_position(new_pos) and new_pos != self.agent_pos:
                possible_moves.append(new_pos)
        
        if possible_moves:
            self.goal_pos = possible_moves[self.np_random.integers(len(possible_moves))]
    
    def _is_valid_position(self, pos):
        """Vérifie si la position est valide"""
        row, col = pos
        if row < 0 or row >= self.grid_size or col < 0 or col >= self.grid_size:
            return False
        if pos in self.obstacles:
            return False
        return True
    
    def _get_reward(self):
        """Calcule la récompense"""
        if self.agent_pos == self.goal_pos:
            return 100.0
        elif self.agent_pos in self.obstacles:
            return -50.0
        else:
            # Récompense basée sur la distance (pénalité pour être loin)
            distance = self._manhattan_distance(self.agent_pos, self.goal_pos)
            return -0.1 * distance - 0.1  # Pénalité de base + pénalité distance
    
    def _manhattan_distance(self, pos1, pos2):
        """Distance de Manhattan entre deux positions"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def _get_observation(self):
        """Retourne l'observation"""
        return {
            'agent_pos': np.array(self.agent_pos, dtype=np.int32),
            'goal_pos': np.array(self.goal_pos, dtype=np.int32)
        }
    
    def get_state_key(self, obs):
        """Convertit une observation en clé de dictionnaire"""
        return (tuple(obs['agent_pos']), tuple(obs['goal_pos']))
    
    def render(self):
        """Affiche l'état actuel"""
        grid = np.full((self.grid_size, self.grid_size), '.')
        
        for obs in self.obstacles:
            grid[obs] = 'X'
        
        grid[self.goal_pos] = 'G'
        grid[self.agent_pos] = 'A'
        
        print("\n" + "=" * (self.grid_size * 2))
        for row in grid:
            print(" ".join(row))
        print("=" * (self.grid_size * 2))
        print(f"Agent: {self.agent_pos}, Goal: {self.goal_pos}")