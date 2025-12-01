import numpy as np

class RandomAgent:
    """
    Agent qui choisit des actions aléatoires
    """
    
    def __init__(self, action_space):
        self.action_space = action_space
    
    def select_action(self, state):
        """Sélectionne une action aléatoire"""
        return self.action_space.sample()
    
    def train(self, env, num_episodes=10):
        """
        Entraîne l'agent (pour l'agent random, c'est juste une exécution)
        Retourne les statistiques
        """
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done and steps < 100:  # Limite de 100 steps
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                
                total_reward += reward
                steps += 1
                done = terminated or truncated
                state = next_state
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            if (episode + 1) % 5 == 0:
                print(f"Episode {episode+1}/{num_episodes} - "
                      f"Reward: {total_reward:.2f}, Steps: {steps}")
        
        return {
            'rewards': episode_rewards,
            'lengths': episode_lengths,
            'mean_reward': np.mean(episode_rewards),
            'mean_length': np.mean(episode_lengths)
        }