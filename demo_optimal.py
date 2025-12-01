# demo_optimal.py - Démo avec chemin optimal et couleurs claires
import numpy as np
import matplotlib.pyplot as plt
import time

# Forcer l'affichage interactif
plt.ion()

from grid_world_env import GridWorldEnv
from random_agent import RandomAgent
from value_iteration import ValueIteration
from visualization import GridWorldVisualizer

def generate_random_path(env, agent, start_pos, max_steps=20):
    """Génère un chemin aléatoire"""
    state = start_pos
    path = [state]
    
    for _ in range(max_steps):
        action = agent.select_action(state)
        direction = env.action_to_direction[action]
        next_state = (state[0] + direction[0], state[1] + direction[1])
        
        if not env._is_valid_position(next_state):
            next_state = state
        
        path.append(next_state)
        state = next_state
        
        if state == env.goal_pos:
            break
    
    return path

def generate_optimal_path(env, policy, start_pos):
    """Génère le chemin optimal depuis la politique"""
    state = start_pos
    path = [state]
    visited = set()
    
    while state != env.goal_pos and len(path) < env.grid_size * 2:
        visited.add(state)
        
        if state in policy:
            action = policy[state]
        else:
            break
        
        direction = env.action_to_direction[action]
        next_state = (state[0] + direction[0], state[1] + direction[1])
        
        if not env._is_valid_position(next_state):
            next_state = state
        
        # Éviter les cycles
        if next_state in visited and len(visited) > 1:
            break
        
        path.append(next_state)
        state = next_state
    
    return path

def main_demo():
    """Démonstration principale"""
    print("="*70)
    print("🎮 DÉMONSTRATION GRIDWORLD - CHEMIN OPTIMAL")
    print("="*70)
    
    # Configuration
    grid_size = 6
    start_pos = (0, 0)
    
    # Créer l'environnement avec des obstacles intéressants
    env = GridWorldEnv(
        grid_size=grid_size,
        goal_pos=(grid_size-1, grid_size-1),
        obstacles=[(1, 1), (2, 2), (3, 3), (1, 4), (4, 1)]
    )
    
    # Créer les agents et visualiseur
    random_agent = RandomAgent(env.action_space)
    visualizer = GridWorldVisualizer(env)
    
    print(f"\n📊 CONFIGURATION:")
    print(f"   Taille de grille: {grid_size}x{grid_size}")
    print(f"   Position de départ: {start_pos}")
    print(f"   Goal: {env.goal_pos}")
    print(f"   Obstacles: {env.obstacles}")
    
    # 1. Afficher la grille de base
    print("\n1. 📍 Affichage de la grille avec récompenses...")
    visualizer.setup_grid()
    plt.show(block=False)
    plt.pause(3)
    plt.close()
    
    # 2. Chemin aléatoire
    print("\n2. 🎲 Chemin aléatoire (agent non entraîné)...")
    random_path = generate_random_path(env, random_agent, start_pos, max_steps=15)
    print(f"   Chemin généré: {len(random_path)} steps")
    print(f"   Dernière position: {random_path[-1]}")
    
    # Réafficher la grille
    visualizer.setup_grid()
    
    # Tracer le chemin aléatoire
    random_array = np.array(random_path)
    plt.plot(random_array[:, 1] + 0.5, random_array[:, 0] + 0.5, 
            'o-', color='#FF6666', linewidth=3, markersize=8,
            markerfacecolor='#FF6666', markeredgecolor='white',
            markeredgewidth=2, zorder=10, label='Chemin aléatoire')
    
    # Ajouter les numéros
    for i, (y, x) in enumerate(random_path):
        plt.text(x + 0.5, y + 0.7, str(i),
                ha='center', va='bottom', fontsize=8,
                fontweight='bold', color='black')
    
    plt.legend(loc='upper left')
    plt.title("Chemin Aléatoire", fontsize=14, fontweight='bold')
    plt.show(block=False)
    plt.pause(3)
    plt.close()
    
    # 3. Value Iteration pour trouver la politique optimale
    print("\n3. 🧠 Calcul de la politique optimale avec Value Iteration...")
    vi = ValueIteration(env, gamma=0.95, theta=1e-4)
    value_history = vi.iterate(max_iterations=1000)
    
    print(f"   ✓ Convergence atteinte")
    print(f"   ✓ Policy calculée pour {len(vi.policy)} états")
    
    # 4. Afficher les value states
    print("\n4. 📈 Affichage des value states...")
    visualizer.show_value_grid(vi.V, title="Value States - Convergence")
    plt.pause(2)
    
    # 5. Chemin optimal
    print("\n5. 🎯 Chemin optimal depuis la politique...")
    optimal_path = generate_optimal_path(env, vi.policy, start_pos)
    print(f"   Chemin optimal: {len(optimal_path)} steps")
    print(f"   Goal atteint: {optimal_path[-1] == env.goal_pos}")
    
    # Animation du chemin optimal
    print("\n6. 🎬 Animation du chemin optimal...")
    steps = visualizer.animate_optimal_path(
        vi.policy, 
        start_pos=start_pos,
        title="Chemin Optimal - Value Iteration"
    )
    
    if steps:
        print(f"   ✅ Goal atteint en {steps} steps!")
    else:
        print("   ⚠️  Goal non atteint")
    
    # 7. Comparaison côte à côte
    print("\n7. 🔄 Comparaison des chemins...")
    visualizer.compare_paths(
        random_path, 
        optimal_path,
        title="Comparaison: Aléatoire vs Optimal"
    )
    
    # 8. Statistiques
    print("\n" + "="*70)
    print("📊 STATISTIQUES FINALES")
    print("="*70)
    
    # Tester l'agent random sur plusieurs épisodes
    random_stats = random_agent.train(env, num_episodes=10)
    
    # Tester la politique optimale
    vi_stats = vi.evaluate_policy(env, num_episodes=10)
    
    print(f"\n🔴 AGENT ALÉATOIRE:")
    print(f"   • Récompense moyenne: {random_stats['mean_reward']:.2f}")
    print(f"   • Steps moyens: {random_stats['mean_length']:.2f}")
    print(f"   • Goal atteint: {sum(1 for r in random_stats['rewards'] if r > 0)}/10 fois")
    
    print(f"\n🟢 AGENT OPTIMAL (Value Iteration):")
    print(f"   • Récompense moyenne: {vi_stats['mean_reward']:.2f}")
    print(f"   • Steps moyens: {vi_stats['mean_length']:.2f}")
    print(f"   • Goal atteint: {sum(1 for r in vi_stats['rewards'] if r > 0)}/10 fois")
    
    improvement = ((vi_stats['mean_reward'] - random_stats['mean_reward']) 
                   / abs(random_stats['mean_reward'] + 1e-10) * 100)
    
    print(f"\n📈 AMÉLIORATION: {improvement:.1f}%")
    
    print("\n" + "="*70)
    print("🎉 DÉMONSTRATION TERMINÉE AVEC SUCCÈS!")
    print("="*70)

if __name__ == "__main__":
    main_demo()