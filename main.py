import numpy as np
import argparse
import sys
import os
import matplotlib
# Utiliser le backend TkAgg pour l'interactivité
matplotlib.use('TkAgg')

# Ajouter le chemin courant pour les imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from grid_world_env import GridWorldEnv
from random_agent import RandomAgent
from value_iteration import ValueIteration
from visualization import GridWorldVisualizer

def interactive_demo():
    """Démonstration interactive"""
    print("\n" + "="*60)
    print("🎮 DÉMONSTRATION INTERACTIVE GRIDWORLD")
    print("="*60)
    
    # Créer l'environnement
    env = GridWorldEnv(
        grid_size=6,
        goal_pos=(5, 5),
        obstacles=[(1, 1), (2, 2), (3, 3), (4, 1)]
    )
    
    visualizer = GridWorldVisualizer(env)
    
    # 1. Montrer l'environnement vide
    print("\n1. Configuration de l'environnement...")
    visualizer.setup_grid()
    plt.pause(2)
    plt.close()
    
    # 2. Agent aléatoire en action
    print("\n2. Agent aléatoire en action...")
    random_agent = RandomAgent(env.action_space)
    reward, steps = visualizer.animate_episode(
        random_agent, 
        max_steps=30,
        title="Agent Aléatoire"
    )
    plt.close()
    
    # 3. Value Iteration
    print("\n3. Calcul de la politique optimale (Value Iteration)...")
    vi = ValueIteration(env, gamma=0.95)
    value_history = vi.iterate(max_iterations=200)
    
    # 4. Afficher la heatmap des valeurs
    print("\n4. Affichage des value states...")
    visualizer.show_value_heatmap(vi.V, title="Value States - Convergence")
    
    # 5. Afficher la politique optimale
    print("\n5. Affichage de la politique optimale...")
    visualizer.show_policy_arrows(vi.policy, title="Policy Optimale")
    
    # 6. Tester la politique optimale
    print("\n6. Test de la politique optimale...")
    
    # Créer un agent qui suit la politique optimale
    class OptimalAgent:
        def __init__(self, policy):
            self.policy = policy
        
        def select_action(self, state):
            return self.policy.get(tuple(state), 0)
    
    optimal_agent = OptimalAgent(vi.policy)
    reward, steps = visualizer.animate_episode(
        optimal_agent,
        max_steps=20,
        title="Agent Optimal (Value Iteration)"
    )
    plt.close()
    
    # 7. Comparaison côte à côte
    print("\n7. Comparaison agent aléatoire vs agent optimal...")
    
    # Statistiques pour l'agent aléatoire
    print("\n" + "-"*40)
    print("COMPARAISON DES PERFORMANCES")
    print("-"*40)
    
    random_stats = random_agent.train(env, num_episodes=20)
    vi_stats = vi.evaluate_policy(env, num_episodes=20)
    
    print(f"\n🔹 AGENT ALÉATOIRE:")
    print(f"   Récompense moyenne: {random_stats['mean_reward']:.2f}")
    print(f"   Steps moyens: {random_stats['mean_length']:.2f}")
    
    print(f"\n✅ AGENT OPTIMAL (Value Iteration):")
    print(f"   Récompense moyenne: {vi_stats['mean_reward']:.2f}")
    print(f"   Steps moyens: {vi_stats['mean_length']:.2f}")
    
    improvement = ((vi_stats['mean_reward'] - random_stats['mean_reward']) 
                   / abs(random_stats['mean_reward']) * 100)
    print(f"\n📈 AMÉLIORATION: {improvement:.1f}%")
    
    # 8. Entraînement en temps réel
    print("\n8. Démonstration d'entraînement en temps réel...")
    rewards = visualizer.real_time_training(random_agent, num_episodes=3)
    
    print("\n" + "="*60)
    print("🎉 DÉMONSTRATION TERMINÉE AVEC SUCCÈS!")
    print("="*60)
    
    return {
        'env': env,
        'random_stats': random_stats,
        'optimal_stats': vi_stats,
        'improvement': improvement
    }

def main():
    parser = argparse.ArgumentParser(description="GridWorld RL Project - Version Interactive")
    parser.add_argument('--mode', type=str, default='demo', 
                       choices=['demo', 'train', 'test'],
                       help='Mode d\'exécution')
    parser.add_argument('--grid_size', type=int, default=6, help='Taille de la grille')
    parser.add_argument('--episodes', type=int, default=10, help='Nombre d\'épisodes')
    parser.add_argument('--gamma', type=float, default=0.95, help='Facteur de discount')
    
    args = parser.parse_args()
    
    if args.mode == 'demo':
        results = interactive_demo()
    elif args.mode == 'train':
        print("Mode entraînement...")
        env = GridWorldEnv(grid_size=args.grid_size)
        
        # Value Iteration
        vi = ValueIteration(env, gamma=args.gamma)
        vi.iterate()
        
        # Visualiser
        visualizer = GridWorldVisualizer(env)
        visualizer.show_value_heatmap(vi.V)
        visualizer.show_policy_arrows(vi.policy)
        
    elif args.mode == 'test':
        print("Mode test...")
        env = GridWorldEnv(grid_size=args.grid_size)
        
        # Test rapide
        agent = RandomAgent(env.action_space)
        visualizer = GridWorldVisualizer(env)
        visualizer.animate_episode(agent, title="Test rapide")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    main()