import numpy as np

class ValueIteration:
    """
    Algorithme Value Iteration pour résoudre un MDP
    """
    
    def __init__(self, env, gamma=0.99, theta=1e-6):
        """
        Args:
            env: Environnement GridWorld
            gamma: Facteur de discount
            theta: Seuil de convergence
        """
        self.env = env
        self.gamma = gamma
        self.theta = theta
        
        # Initialiser les value states à 0
        self.V = {}
        for state in self.env.get_all_states():
            self.V[state] = 0.0
        
        # Policy optimale
        self.policy = {}
    
    def iterate(self, max_iterations=1000):
        """
        Exécute l'algorithme de Value Iteration
        Retourne l'historique des value states pour visualisation
        """
        history = []
        
        for iteration in range(max_iterations):
            delta = 0
            V_old = self.V.copy()
            
            # Pour chaque état
            for state in self.env.get_all_states():
                if state == self.env.goal_pos:
                    self.V[state] = 0.0  # État terminal
                    continue
                
                # Calculer la valeur pour chaque action
                action_values = []
                for action in range(self.env.action_space.n):
                    action_value = 0.0
                    
                    # Obtenir les transitions possibles
                    transitions = self.env.get_transition_prob(state, action)
                    
                    for prob, next_state, reward, done in transitions:
                        if done:
                            action_value += prob * reward
                        else:
                            action_value += prob * (reward + self.gamma * V_old[next_state])
                    
                    action_values.append(action_value)
                
                # Mettre à jour avec la meilleure action
                self.V[state] = max(action_values)
                delta = max(delta, abs(V_old[state] - self.V[state]))
            
            # Sauvegarder l'historique
            history.append(self.V.copy())
            
            # Vérifier convergence
            if delta < self.theta:
                print(f"Convergence atteinte après {iteration+1} itérations")
                break
            
            if (iteration + 1) % 10 == 0:
                print(f"Itération {iteration+1}, Delta: {delta:.6f}")
        
        # Extraire la policy optimale
        self._extract_policy()
        
        return history
    
    def _extract_policy(self):
        """Extrait la policy optimale à partir des value states"""
        for state in self.env.get_all_states():
            if state == self.env.goal_pos:
                self.policy[state] = None
                continue
            
            action_values = []
            for action in range(self.env.action_space.n):
                action_value = 0.0
                transitions = self.env.get_transition_prob(state, action)
                
                for prob, next_state, reward, done in transitions:
                    if done:
                        action_value += prob * reward
                    else:
                        action_value += prob * (reward + self.gamma * self.V[next_state])
                
                action_values.append(action_value)
            
            self.policy[state] = np.argmax(action_values)
    
    def get_action(self, state):
        """Retourne l'action optimale pour un état donné"""
        return self.policy.get(tuple(state), 0)
    
    def evaluate_policy(self, env, num_episodes=10):
        """Évalue la policy apprise"""
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done and steps < 100:
                action = self.get_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                
                total_reward += reward
                steps += 1
                done = terminated or truncated
                state = next_state
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
        
        return {
            'rewards': episode_rewards,
            'lengths': episode_lengths,
            'mean_reward': np.mean(episode_rewards),
            'mean_length': np.mean(episode_lengths)
        }