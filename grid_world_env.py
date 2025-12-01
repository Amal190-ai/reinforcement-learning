import numpy as np
import gymnasium as gym
from gymnasium import spaces

class GridWorldEnv(gym.Env):
    """
    Environnement Grid World avec Gymnasium
    - Agent : position à apprendre
    - Goal : objectif à atteindre
    - Obstacles : cases interdites
    """
    
    def __init__(self, grid_size=5, goal_pos=None, obstacles=None):
        super(GridWorldEnv, self).__init__()
        
        self.grid_size = grid_size
        self.goal_pos = goal_pos if goal_pos else (grid_size-1, grid_size-1)
        self.obstacles = obstacles if obstacles else [(1, 1), (2, 2)]
        
        # Espaces d'action et d'observation
        self.action_space = spaces.Discrete(4)  # Haut, Bas, Gauche, Droite
        self.observation_space = spaces.Box(
            low=0, high=grid_size-1, shape=(2,), dtype=np.int32
        )
        
        # Actions : 0=Haut, 1=Bas, 2=Gauche, 3=Droite
        self.action_to_direction = {
            0: (-1, 0),  # Haut
            1: (1, 0),   # Bas
            2: (0, -1),  # Gauche
            3: (0, 1)    # Droite
        }
        
        self.agent_pos = None
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Position initiale aléatoire (pas sur obstacle ou goal)
        while True:
            self.agent_pos = (
                self.np_random.integers(0, self.grid_size),
                self.np_random.integers(0, self.grid_size)
            )
            if (self.agent_pos not in self.obstacles and 
                self.agent_pos != self.goal_pos):
                break
        
        return np.array(self.agent_pos, dtype=np.int32), {}
    
    def step(self, action):
        # Calculer nouvelle position
        direction = self.action_to_direction[action]
        new_pos = (
            self.agent_pos[0] + direction[0],
            self.agent_pos[1] + direction[1]
        )
        
        # Vérifier les limites et obstacles
        if self._is_valid_position(new_pos):
            self.agent_pos = new_pos
        
        # Calculer récompense
        reward = self._get_reward()
        terminated = (self.agent_pos == self.goal_pos)
        truncated = False
        
        return np.array(self.agent_pos, dtype=np.int32), reward, terminated, truncated, {}
    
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
            return -100.0
        else:
            return -1.0
    
    def get_all_states(self):
        """Retourne tous les états possibles"""
        states = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if (i, j) not in self.obstacles:
                    states.append((i, j))
        return states
    
    def get_transition_prob(self, state, action):
        """
        Retourne les probabilités de transition
        Format: [(probabilité, nouvel_état, récompense, terminé)]
        """
        direction = self.action_to_direction[action]
        new_state = (state[0] + direction[0], state[1] + direction[1])
        
        if not self._is_valid_position(new_state):
            new_state = state  # Reste sur place si mouvement invalide
        
        # Récompense
        if new_state == self.goal_pos:
            reward = 100.0
            done = True
        else:
            reward = -1.0
            done = False
        
        # Probabilité déterministe (100% de succès)
        return [(1.0, new_state, reward, done)]