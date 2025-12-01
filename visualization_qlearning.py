import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors, patches
import matplotlib.gridspec as gridspec

class QLearningVisualizer:
    """
    Visualisation spécifique pour Q-Learning
    """
    
    def __init__(self, env):
        self.env = env
        self.grid_size = env.grid_size if hasattr(env, 'grid_size') else 5
    
    def _draw_grid_with_positions(self, ax, env, state):
        """Dessine la grille avec les positions actuelles"""
        ax.clear()
        
        grid = np.zeros((self.grid_size, self.grid_size))
        
        # Marquer les obstacles
        if hasattr(env, 'obstacles'):
            for obs in env.obstacles:
                grid[obs] = -1
        
        # Marquer le goal
        if isinstance(state, dict):
            goal_pos = tuple(state['goal_pos'])
            agent_pos = tuple(state['agent_pos'])
        else:
            # Pour les environnements simples
            goal_pos = env.goal_pos if hasattr(env, 'goal_pos') else (self.grid_size-1, self.grid_size-1)
            agent_pos = tuple(state)
        
        grid[goal_pos] = 2
        grid[agent_pos] = 1
        
        # Créer une colormap personnalisée
        cmap = colors.ListedColormap(['white', 'blue', 'green', 'red'])
        bounds = [-1.5, -0.5, 0.5, 1.5, 2.5]
        norm = colors.BoundaryNorm(bounds, cmap.N)
        
        # Afficher la grille
        im = ax.imshow(grid, cmap=cmap, norm=norm, alpha=0.8)
        
        # Ajouter une grille
        ax.set_xticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
        ax.tick_params(which="minor", size=0)
        
        # Cacher les ticks principaux
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Ajouter les textes
        ax.text(0.02, 0.98, f"Agent: {agent_pos}\nGoal: {goal_pos}",
               transform=ax.transAxes, fontsize=10,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        return im
    
    def plot_training_progress(self, rewards_history, epsilon_history=None, 
                               window_size=50, title="Progression de l'entraînement"):
        """Affiche la progression de l'entraînement"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Récompenses par épisode
        axes[0, 0].plot(rewards_history, 'b-', alpha=0.6, linewidth=0.8)
        axes[0, 0].set_xlabel('Épisode')
        axes[0, 0].set_ylabel('Récompense')
        axes[0, 0].set_title('Récompenses par épisode', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Récompenses moyennes (fenêtre glissante)
        if len(rewards_history) >= window_size:
            moving_avg = np.convolve(rewards_history, np.ones(window_size)/window_size, mode='valid')
            axes[0, 1].plot(range(window_size-1, len(rewards_history)), moving_avg, 
                          'r-', linewidth=2)
            axes[0, 1].set_xlabel('Épisode')
            axes[0, 1].set_ylabel(f'Récompense moyenne ({window_size} épisodes)')
            axes[0, 1].set_title('Récompense moyenne (fenêtre glissante)', fontweight='bold')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Exploration rate ε
        if epsilon_history:
            axes[1, 0].plot(epsilon_history, 'g-', linewidth=2)
            axes[1, 0].set_xlabel('Épisode')
            axes[1, 0].set_ylabel('Taux d\'exploration (ε)')
            axes[1, 0].set_title('Décroissance du taux d\'exploration', fontweight='bold')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Distribution des récompenses
        axes[1, 1].hist(rewards_history, bins=30, edgecolor='black', alpha=0.7)
        axes[1, 1].set_xlabel('Récompense')
        axes[1, 1].set_ylabel('Fréquence')
        axes[1, 1].set_title('Distribution des récompenses', fontweight='bold')
        axes[1, 1].axvline(x=np.mean(rewards_history), color='red', linestyle='--', 
                          label=f'Moyenne: {np.mean(rewards_history):.2f}')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    def plot_q_value_heatmap(self, agent, fixed_goal=None, title="Heatmap des valeurs Q"):
        """
        Affiche une heatmap des valeurs Q
        Si fixed_goal est None, prend la moyenne sur tous les goals
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 15))
        
        # Pour chaque action
        action_names = ['Haut', 'Bas', 'Gauche', 'Droite']
        
        for action_idx, action_name in enumerate(action_names):
            ax = axes[action_idx // 2, action_idx % 2]
            
            # Créer une grille pour les valeurs Q
            q_grid = np.zeros((self.grid_size, self.grid_size))
            count_grid = np.zeros((self.grid_size, self.grid_size))
            
            # Récupérer toutes les valeurs Q pour cette action
            for state_key, q_values in agent.Q.items():
                if isinstance(state_key[0], tuple):  # (agent_pos, goal_pos)
                    agent_pos, goal_pos = state_key
                    
                    # Filtrer par goal si spécifié
                    if fixed_goal is None or goal_pos == fixed_goal:
                        row, col = agent_pos
                        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
                            q_grid[row, col] += q_values[action_idx]
                            count_grid[row, col] += 1
            
            # Moyenne
            mask = count_grid > 0
            q_grid[mask] = q_grid[mask] / count_grid[mask]
            
            # Heatmap
            im = ax.imshow(q_grid, cmap='RdYlGn', vmin=-10, vmax=100)
            
            # Textes
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if mask[i, j]:
                        ax.text(j, i, f'{q_grid[i, j]:.1f}',
                               ha='center', va='center',
                               color='black' if -5 < q_grid[i, j] < 50 else 'white',
                               fontsize=8)
            
            ax.set_title(f'Valeurs Q - Action: {action_name}', fontweight='bold')
            ax.set_xticks(range(self.grid_size))
            ax.set_yticks(range(self.grid_size))
            ax.grid(True, color='gray', alpha=0.3)
            
            # Barre de couleur
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        goal_text = f"Goal: {fixed_goal}" if fixed_goal else "Moyenne sur tous les goals"
        fig.suptitle(f"{title}\n{goal_text}", fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    def plot_policy_arrows(self, agent, fixed_goal=None, title="Policy apprise"):
        """Affiche la politique apprise avec des flèches"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Dessiner la grille
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                facecolor = 'white'
                
                # Vérifier si c'est un obstacle
                if hasattr(self.env, 'obstacles') and (i, j) in self.env.obstacles:
                    facecolor = '#FF9999'
                
                rect = patches.Rectangle((j, i), 1, 1,
                                       linewidth=2, edgecolor='black',
                                       facecolor=facecolor, alpha=0.8)
                ax.add_patch(rect)
                
                # Ajouter les coordonnées
                ax.text(j + 0.5, i + 0.5, f'({i},{j})',
                       ha='center', va='center',
                       fontsize=8, color='gray')
        
        # Ajouter les flèches de la politique
        arrows_added = 0
        
        for state_key, q_values in agent.Q.items():
            if isinstance(state_key[0], tuple):  # (agent_pos, goal_pos)
                agent_pos, goal_pos = state_key
                
                # Filtrer par goal si spécifié
                if fixed_goal is None or goal_pos == fixed_goal:
                    i, j = agent_pos
                    
                    # Éviter les obstacles et les goals
                    if hasattr(self.env, 'obstacles') and (i, j) in self.env.obstacles:
                        continue
                    
                    # Meilleure action
                    best_action = np.argmax(q_values)
                    
                    # Flèche
                    dx, dy = 0, 0
                    if best_action == 0:  # Haut
                        dy = -0.4
                    elif best_action == 1:  # Bas
                        dy = 0.4
                    elif best_action == 2:  # Gauche
                        dx = -0.4
                    elif best_action == 3:  # Droite
                        dx = 0.4
                    
                    arrow = patches.FancyArrow(j + 0.5, i + 0.5, dx, dy,
                                             width=0.15, head_width=0.3, head_length=0.3,
                                             facecolor='blue', edgecolor='darkblue',
                                             alpha=0.7)
                    ax.add_patch(arrow)
                    arrows_added += 1
        
        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(0, self.grid_size)
        ax.set_aspect('equal')
        ax.invert_yaxis()  # (0,0) en haut à gauche
        
        goal_text = f" (Goal fixe: {fixed_goal})" if fixed_goal else " (Tous goals)"
        ax.set_title(f"{title}{goal_text}\nFlèches: {arrows_added}", 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def animate_qlearning_episode(self, agent, env, title="Épisode Q-Learning", max_steps=30):
        """Anime un épisode avec visualisation des valeurs Q"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
        plt.ion()  # Mode interactif
        
        state, _ = env.reset()
        done = False
        step = 0
        total_reward = 0
        
        print(f"\n🎬 Début de l'animation (max {max_steps} steps)...")
        
        while not done and step < max_steps:
            # Nettoyer les axes
            ax1.clear()
            ax2.clear()
            
            # 1. Grille avec positions
            self._draw_grid_with_positions(ax1, env, state)
            ax1.set_title(f"{title}\nStep: {step}, Reward total: {total_reward:.1f}")
            
            # 2. Valeurs Q pour l'état courant
            if hasattr(agent, 'Q'):
                state_key = agent.get_state_key(state)
                if state_key in agent.Q:
                    q_values = agent.Q[state_key]
                    
                    bars = ax2.bar(['Haut', 'Bas', 'Gauche', 'Droite'], q_values,
                                 color=['lightblue', 'lightgreen', 'lightcoral', 'lightsalmon'])
                    
                    # Mettre en évidence la meilleure action
                    best_action = np.argmax(q_values)
                    bars[best_action].set_color('gold')
                    bars[best_action].set_edgecolor('darkorange')
                    bars[best_action].set_linewidth(2)
                    
                    ax2.set_title('Valeurs Q pour l\'état courant')
                    ax2.set_ylabel('Valeur Q')
                    ax2.grid(True, alpha=0.3)
                    
                    # Afficher les valeurs numériques
                    for i, (bar, val) in enumerate(zip(bars, q_values)):
                        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                                f'{val:.2f}', ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            plt.pause(0.5)
            
            # Sélectionner et exécuter l'action
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            # Afficher les informations de step
            agent_pos = tuple(state['agent_pos']) if isinstance(state, dict) else tuple(state)
            next_agent_pos = tuple(next_state['agent_pos']) if isinstance(next_state, dict) else tuple(next_state)
            
            print(f"  Step {step}: État {agent_pos} → Action {action} → État {next_agent_pos}, "
                  f"Reward: {reward:.2f}, Goal moved: {info.get('goal_moved', False)}")
            
            total_reward += reward
            step += 1
            state = next_state
            done = terminated or truncated
            
            if done:
                if terminated:
                    print(f"  ✅ Goal atteint! Total reward: {total_reward:.1f}")
                else:
                    print(f"  ⏱️  Limite de steps atteinte")
        
        plt.ioff()  # Désactiver le mode interactif
        plt.show(block=True)  # Garder la fenêtre ouverte
        
        return total_reward, step