import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import colors
import time

class GridWorldVisualizer:
    """
    Classe pour visualiser le GridWorld et les résultats
    """
    
    def __init__(self, env):
        self.env = env
        self.grid_size = env.grid_size
        self.fig = None
        self.ax = None
        
    def plot_grid(self, agent_pos=None, title="Grid World"):
        """
        Affiche la grille avec obstacles, goal et agent
        """
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        
        # Créer une grille vide
        grid = np.zeros((self.grid_size, self.grid_size))
        
        # Marquer les obstacles
        for obs in self.env.obstacles:
            grid[obs] = -1
        
        # Marquer le goal
        grid[self.env.goal_pos] = 2
        
        # Marquer l'agent si fourni
        if agent_pos is not None:
            grid[agent_pos] = 1
        
        # Créer une colormap personnalisée
        cmap = colors.ListedColormap(['white', 'blue', 'green', 'red'])
        bounds = [-1.5, -0.5, 0.5, 1.5, 2.5]
        norm = colors.BoundaryNorm(bounds, cmap.N)
        
        # Afficher la grille
        im = self.ax.imshow(grid, cmap=cmap, norm=norm)
        
        # Ajouter une grille
        self.ax.set_xticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        self.ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
        self.ax.tick_params(which="minor", size=0)
        
        # Cacher les ticks principaux
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        
        # Légende
        legend_elements = [
            patches.Patch(facecolor='white', edgecolor='black', label='Case libre'),
            patches.Patch(facecolor='red', edgecolor='black', label='Obstacle'),
            patches.Patch(facecolor='blue', edgecolor='black', label='Agent'),
            patches.Patch(facecolor='green', edgecolor='black', label='Goal')
        ]
        self.ax.legend(handles=legend_elements, loc='upper right')
        
        self.ax.set_title(title)
        plt.tight_layout()
        
        return self.fig, self.ax
    
    def plot_value_function(self, V, title="Value Function"):
        """
        Affiche la fonction de valeur
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Créer une matrice pour les valeurs
        value_grid = np.full((self.grid_size, self.grid_size), np.nan)
        
        for (i, j), value in V.items():
            value_grid[i, j] = value
        
        # Afficher les valeurs
        im = ax.imshow(value_grid, cmap='viridis')
        
        # Ajouter les valeurs textuelles
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if not np.isnan(value_grid[i, j]):
                    text = ax.text(j, i, f'{value_grid[i, j]:.1f}',
                                 ha="center", va="center", 
                                 color="white", fontweight='bold')
        
        # Ajouter une grille
        ax.set_xticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.grid_size, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle='-', linewidth=2)
        ax.tick_params(which="minor", size=0)
        
        # Cacher les ticks principaux
        ax.set_xticks([])
        ax.set_yticks([])
        
        plt.colorbar(im, ax=ax, label='Valeur de l\'état')
        ax.set_title(title)
        plt.tight_layout()
        
        return fig, ax
    
    def plot_policy(self, policy, title="Policy Optimale"):
        """
        Affiche la politique optimale avec des flèches
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Dessiner la grille
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(-0.5, self.grid_size - 0.5)
        
        # Dessiner les cases
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # Définir la couleur
                if (i, j) in self.env.obstacles:
                    facecolor = 'red'
                elif (i, j) == self.env.goal_pos:
                    facecolor = 'green'
                else:
                    facecolor = 'white'
                
                rect = patches.Rectangle((j-0.5, i-0.5), 1, 1,
                                       linewidth=2, edgecolor='black',
                                       facecolor=facecolor)
                ax.add_patch(rect)
                
                # Ajouter les flèches pour la politique
                if (i, j) not in self.env.obstacles and (i, j) != self.env.goal_pos:
                    action = policy.get((i, j), None)
                    if action is not None:
                        dx, dy = 0, 0
                        if action == 0:  # Haut
                            dy = 0.3
                        elif action == 1:  # Bas
                            dy = -0.3
                        elif action == 2:  # Gauche
                            dx = -0.3
                        elif action == 3:  # Droite
                            dx = 0.3
                        
                        if dx != 0 or dy != 0:
                            ax.arrow(j, i, dx, dy, head_width=0.2,
                                    head_length=0.2, fc='blue', ec='blue')
        
        ax.set_aspect('equal')
        ax.set_xticks(range(self.grid_size))
        ax.set_yticks(range(self.grid_size))
        ax.invert_yaxis()  # Pour avoir (0,0) en haut à gauche
        ax.grid(True)
        ax.set_title(title)
        
        return fig, ax
    
    def plot_learning_curve(self, rewards_history, title="Courbe d'apprentissage"):
        """
        Affiche l'évolution des récompenses
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(rewards_history, 'b-', linewidth=2)
        ax.axhline(y=np.mean(rewards_history), color='r', linestyle='--',
                  label=f'Moyenne: {np.mean(rewards_history):.2f}')
        
        ax.set_xlabel('Épisode')
        ax.set_ylabel('Récompense totale')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig, ax
    
    def plot_value_convergence(self, value_history, title="Convergence des Value States"):
        """
        Affiche la convergence des valeurs
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculer la variation moyenne
        changes = []
        for i in range(1, len(value_history)):
            change = 0
            for state in value_history[i]:
                change += abs(value_history[i][state] - value_history[i-1][state])
            changes.append(change / len(value_history[i]))
        
        ax.plot(changes, 'g-', linewidth=2)
        ax.set_xlabel('Itération')
        ax.set_ylabel('Changement moyen des valeurs')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')  # Échelle log pour mieux voir la convergence
        
        return fig, ax
    
    def setup_grid(self, agent_pos=None, title="Grid World"):
        """Alias pour plot_grid pour compatibilité"""
        return self.plot_grid(agent_pos, title)
    
    def animate_episode(self, agent, max_steps=50, title="Épisode en cours"):
        """Anime un épisode (version simplifiée)"""
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        
        state, _ = self.env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        print(f"\n🎬 Animation de l'épisode (max {max_steps} steps)...")
        
        while not done and steps < max_steps:
            # Clear et redessiner
            self.ax.clear()
            
            # Créer la grille
            grid = np.zeros((self.grid_size, self.grid_size))
            
            for obs in self.env.obstacles:
                grid[obs] = -1
            
            grid[self.env.goal_pos] = 2
            grid[tuple(state)] = 1
            
            # Afficher
            cmap = colors.ListedColormap(['white', 'blue', 'green', 'red'])
            bounds = [-1.5, -0.5, 0.5, 1.5, 2.5]
            norm = colors.BoundaryNorm(bounds, cmap.N)
            
            self.ax.imshow(grid, cmap=cmap, norm=norm)
            
            # Grille
            self.ax.set_xticks(np.arange(-0.5, self.grid_size, 1), minor=True)
            self.ax.set_yticks(np.arange(-0.5, self.grid_size, 1), minor=True)
            self.ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
            self.ax.tick_params(which="minor", size=0)
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            
            self.ax.set_title(f"{title}\nStep: {steps}, Reward: {total_reward:.1f}")
            
            plt.draw()
            plt.pause(0.3)
            
            # Action
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            
            print(f"  Step {steps}: {tuple(state)} → {action} → {tuple(next_state)}, "
                  f"Reward: {reward:.1f}")
            
            total_reward += reward
            steps += 1
            state = next_state
            done = terminated or truncated
        
        plt.close()
        
        if done and terminated:
            print(f"  🎉 Goal atteint! Total reward: {total_reward:.1f}")
        else:
            print(f"  ⏱️  Limite de steps atteinte")
        
        return total_reward, steps