import numpy as np
import random
from collections import defaultdict
import matplotlib.pyplot as plt

class QLearningAgent:
    """
    Agent Q-Learning avec exploration ε-greedy
    Équation de Bellman: 
    Q(s,a) ← (1-α) * Q(s,a) + α * [r + γ * max_a' Q(s',a')]
    """
    
    def __init__(self, action_space, learning_rate=0.1, discount_factor=0.95,
                 exploration_rate=1.0, exploration_decay=0.995, min_exploration=0.01):
        """
        Args:
            learning_rate (α): Taux d'apprentissage
            discount_factor (γ): Facteur d'actualisation
            exploration_rate (ε): Taux d'exploration initial
            exploration_decay: Décroissance de ε
            min_exploration: ε minimum
        """
        self.action_space = action_space
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_decay = exploration_decay
        self.epsilon_min = min_exploration
        
        # Table Q: dict[state] -> array[actions]
        self.Q = defaultdict(lambda: np.zeros(action_space.n))
        
        # Historique pour visualisation
        self.rewards_history = []
        self.epsilon_history = []
        self.q_values_history = []
        
        self.training_step = 0
    
    def get_state_key(self, observation):
        """Convertit une observation en clé d'état"""
        if isinstance(observation, dict):
            # Pour MovingGoalGridWorldEnv
            return (tuple(observation['agent_pos']), tuple(observation['goal_pos']))
        else:
            # Pour GridWorldEnv standard
            return tuple(observation)
    
    def select_action(self, state, training=True):
        """
        Sélectionne une action avec stratégie ε-greedy
        """
        state_key = self.get_state_key(state)
        
        if training and random.random() < self.epsilon:
            # Exploration: action aléatoire
            return self.action_space.sample()
        else:
            # Exploitation: meilleure action selon Q
            q_values = self.Q[state_key]
            # Gérer les égalités
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, done):
        """
        Met à jour la table Q avec l'équation de Bellman
        Q(s,a) ← (1-α) * Q(s,a) + α * [r + γ * max_a' Q(s',a')]
        """
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        
        # Valeur Q courante
        current_q = self.Q[state_key][action]
        
        if done:
            # État terminal: pas de futur reward
            target = reward
        else:
            # Meilleure valeur Q pour le prochain état
            next_max_q = np.max(self.Q[next_state_key])
            target = reward + self.gamma * next_max_q
        
        # Mise à jour Q-learning
        new_q = (1 - self.alpha) * current_q + self.alpha * target
        self.Q[state_key][action] = new_q
        
        # Mettre à jour l'exploration
        if self.training_step % 100 == 0:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        self.training_step += 1
        
        return new_q
    
    def train(self, env, num_episodes=1000, max_steps_per_episode=100,
              log_interval=100, render_interval=None):
        """
        Entraîne l'agent avec Q-Learning
        """
        episode_rewards = []
        episode_lengths = []
        goal_reached = 0
        
        print(f"🔬 Début de l'entraînement Q-Learning ({num_episodes} épisodes)")
        print(f"   α={self.alpha}, γ={self.gamma}, ε₀={self.epsilon}")
        print("="*60)
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done and steps < max_steps_per_episode:
                # Sélectionner l'action
                action = self.select_action(state, training=True)
                
                # Exécuter l'action
                next_state, reward, terminated, truncated, info = env.step(action)
                
                # Mettre à jour Q
                self.update(state, action, reward, next_state, terminated)
                
                total_reward += reward
                steps += 1
                state = next_state
                done = terminated or truncated
            
            # Statistiques
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            if terminated:
                goal_reached += 1
            
            # Logging
            if (episode + 1) % log_interval == 0:
                avg_reward = np.mean(episode_rewards[-log_interval:])
                avg_length = np.mean(episode_lengths[-log_interval:])
                success_rate = goal_reached / log_interval if episode >= log_interval else 0
                
                print(f"📊 Episode {episode+1:4d}/{num_episodes} | "
                      f"ε={self.epsilon:.3f} | "
                      f"Récompense moyenne: {avg_reward:7.2f} | "
                      f"Steps moyens: {avg_length:5.1f} | "
                      f"Succès: {success_rate:.1%}")
            
            # Rendu occasionnel
            if render_interval and (episode + 1) % render_interval == 0:
                env.render()
        
        # Sauvegarder l'historique
        self.rewards_history = episode_rewards
        self.epsilon_history = [max(self.epsilon_min, self.epsilon * (self.epsilon_decay ** (i//100))) 
                               for i in range(num_episodes)]
        
        print("\n" + "="*60)
        print("✅ Entraînement terminé !")
        print(f"   Épisodes: {num_episodes}")
        print(f"   Goal atteint: {goal_reached} fois ({goal_reached/num_episodes:.1%})")
        print(f"   Récompense moyenne finale: {np.mean(episode_rewards[-100:]):.2f}")
        print(f"   Taille table Q: {len(self.Q)} états")
        
        return {
            'rewards': episode_rewards,
            'lengths': episode_lengths,
            'goal_reached': goal_reached,
            'q_table_size': len(self.Q),
            'final_epsilon': self.epsilon
        }
    
    def evaluate(self, env, num_episodes=10, render=False):
        """
        Évalue l'agent sans exploration
        """
        print(f"\n🧪 Évaluation de l'agent ({num_episodes} épisodes)...")
        
        episode_rewards = []
        episode_lengths = []
        goal_reached = 0
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            if render:
                print(f"\nEpisode {episode+1}:")
                env.render()
            
            while not done and steps < 100:
                # Action gourmande (pas d'exploration)
                action = self.select_action(state, training=False)
                next_state, reward, terminated, truncated, info = env.step(action)
                
                total_reward += reward
                steps += 1
                state = next_state
                done = terminated or truncated
                
                if render and steps % 5 == 0:
                    env.render()
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            if terminated:
                goal_reached += 1
                if render:
                    print(f"✅ Goal atteint en {steps} steps!")
            elif render:
                print(f"❌ Goal non atteint (steps: {steps})")
        
        print(f"\n📊 Résultats évaluation:")
        print(f"   Goal atteint: {goal_reached}/{num_episodes} ({goal_reached/num_episodes:.1%})")
        print(f"   Récompense moyenne: {np.mean(episode_rewards):.2f}")
        print(f"   Steps moyens: {np.mean(episode_lengths):.1f}")
        
        return {
            'rewards': episode_rewards,
            'lengths': episode_lengths,
            'goal_reached': goal_reached
        }
    
    def get_q_value_stats(self):
        """Retourne des statistiques sur les valeurs Q"""
        all_q_values = []
        for state_q in self.Q.values():
            all_q_values.extend(state_q)
        
        if not all_q_values:
            return {}
        
        all_q_values = np.array(all_q_values)
        
        return {
            'mean': np.mean(all_q_values),
            'std': np.std(all_q_values),
            'min': np.min(all_q_values),
            'max': np.max(all_q_values),
            'num_states': len(self.Q),
            'num_q_values': len(all_q_values)
        }