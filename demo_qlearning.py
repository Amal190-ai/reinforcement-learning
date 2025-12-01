import numpy as np
import matplotlib.pyplot as plt
import time

from moving_goal_env import MovingGoalGridWorldEnv
from q_learning_agent import QLearningAgent
from visualization_qlearning import QLearningVisualizer

def demo_qlearning_static_goal():
    """Démonstration Q-Learning avec goal statique"""
    print("="*70)
    print("🎯 Q-LEARNING - GOAL STATIQUE")
    print("="*70)
    
    # Environnement avec goal statique
    env = MovingGoalGridWorldEnv(
        grid_size=6,
        obstacles=[(1, 1), (2, 2), (3, 3), (4, 1)],
        move_mode='between_episodes',  # Goal change entre épisodes
        goal_move_prob=0.0  # Pas de mouvement pendant l'épisode
    )
    
    # Agent Q-Learning
    agent = QLearningAgent(
        action_space=env.action_space,
        learning_rate=0.2,      # α
        discount_factor=0.95,   # γ
        exploration_rate=0.8,   # ε initial
        exploration_decay=0.995,
        min_exploration=0.01
    )
    
    visualizer = QLearningVisualizer(env)
    
    # Phase 1: Entraînement
    print("\n1. 🧠 PHASE D'ENTRAÎNEMENT")
    print("   " + "-"*40)
    
    training_stats = agent.train(
        env=env,
        num_episodes=500,
        max_steps_per_episode=100,
        log_interval=50
    )
    
    # Phase 2: Visualisation des résultats
    print("\n2. 📊 VISUALISATION DES RÉSULTATS")
    print("   " + "-"*40)
    
    visualizer.plot_training_progress(
        training_stats['rewards'],
        epsilon_history=agent.epsilon_history,
        title="Progression Q-Learning (Goal statique)"
    )
    
    # Phase 3: Évaluation
    print("\n3. 🧪 ÉVALUATION DE L'AGENT")
    print("   " + "-"*40)
    
    eval_stats = agent.evaluate(env, num_episodes=20, render=False)
    
    # Phase 4: Visualisation de la politique
    print("\n4. 🎨 VISUALISATION DE LA POLITIQUE")
    print("   " + "-"*40)
    
    # Prendre un goal aléatoire pour visualisation
    env.reset()
    fixed_goal = tuple(env.goal_pos)
    
    visualizer.plot_q_value_heatmap(
        agent,
        fixed_goal=fixed_goal,
        title="Heatmap Q-Learning (Goal statique)"
    )
    
    visualizer.plot_policy_arrows(
        agent,
        fixed_goal=fixed_goal,
        title="Policy apprise - Q-Learning"
    )
    
    print("\n" + "="*70)
    print("✅ DÉMONSTRATION TERMINÉE - GOAL STATIQUE")
    print("="*70)
    
    return agent, env, training_stats

def demo_qlearning_moving_goal():
    """Démonstration Q-Learning avec goal mobile PENDANT l'épisode"""
    print("\n" + "="*70)
    print("🎯 Q-LEARNING - GOAL MOBILE PENDANT L'ÉPISODE")
    print("="*70)
    
    # Environnement avec goal mobile PENDANT l'épisode
    env_moving = MovingGoalGridWorldEnv(
        grid_size=5,
        obstacles=[(1, 1), (2, 2), (3, 1)],
        move_mode='during_episode',  # Goal bouge pendant l'épisode!
        goal_move_prob=0.05  # 5% de chance de bouger à chaque step
    )
    
    # Nouvel agent pour l'environnement mobile
    agent_moving = QLearningAgent(
        action_space=env_moving.action_space,
        learning_rate=0.15,     # α plus petit pour plus de stabilité
        discount_factor=0.9,    # γ plus petit car futur moins certain
        exploration_rate=0.9,   # Plus d'exploration initiale
        exploration_decay=0.998, # Décroissance plus lente
        min_exploration=0.05    # Exploration minimale plus élevée
    )
    
    visualizer_moving = QLearningVisualizer(env_moving)
    
    # Entraînement avec goal mobile
    print("\n🧠 ENTRAÎNEMENT AVEC GOAL MOBILE")
    print("   (Le goal bouge avec 5% de probabilité à chaque step)")
    
    training_stats_moving = agent_moving.train(
        env=env_moving,
        num_episodes=1000,  # Plus d'épisodes car plus difficile
        max_steps_per_episode=100,
        log_interval=100
    )
    
    # Visualisation
    visualizer_moving.plot_training_progress(
        training_stats_moving['rewards'],
        epsilon_history=agent_moving.epsilon_history,
        title="Progression Q-Learning (Goal mobile)"
    )
    
    # Évaluation
    print("\n🧪 ÉVALUATION AVEC GOAL MOBILE")
    eval_stats_moving = agent_moving.evaluate(env_moving, num_episodes=20, render=False)
    
    # Statistiques Q
    q_stats = agent_moving.get_q_value_stats()
    print("\n📈 STATISTIQUES DE LA TABLE Q:")
    print(f"   États uniques: {q_stats['num_states']}")
    print(f"   Valeur Q moyenne: {q_stats['mean']:.3f}")
    print(f"   Valeur Q max: {q_stats['max']:.3f}")
    print(f"   Valeur Q min: {q_stats['min']:.3f}")
    
    # Démonstration d'un épisode avec visualisation
    print("\n🎬 DÉMONSTRATION D'UN ÉPISODE")
    print("   (Le goal peut bouger pendant l'épisode!)")
    
    # Créer un environnement pour la démo (avec rendering)
    env_demo = MovingGoalGridWorldEnv(
        grid_size=5,
        obstacles=[(1, 1), (2, 2), (3, 1)],
        move_mode='during_episode',
        goal_move_prob=0.1  # 10% pour la démo
    )
    
    total_reward, steps = visualizer_moving.animate_qlearning_episode(
        agent_moving, env_demo, title="Q-Learning avec Goal Mobile", max_steps=20
    )
    
    print(f"\n   Résultat démo: {steps} steps, Récompense: {total_reward:.1f}")
    
    print("\n" + "="*70)
    print("✅ DÉMONSTRATION TERMINÉE - GOAL MOBILE")
    print("="*70)
    
    return agent_moving, env_moving, training_stats_moving

def compare_static_vs_moving():
    """Compare les performances avec goal statique vs mobile"""
    print("\n" + "="*70)
    print("📊 COMPARAISON: GOAL STATIQUE VS MOBILE")
    print("="*70)
    
    # Configuration commune
    grid_size = 5
    
    # Environnement statique
    env_static = MovingGoalGridWorldEnv(
        grid_size=grid_size,
        obstacles=[(1, 1), (2, 2)],
        move_mode='between_episodes',
        goal_move_prob=0.0
    )
    
    # Environnement mobile
    env_moving = MovingGoalGridWorldEnv(
        grid_size=grid_size,
        obstacles=[(1, 1), (2, 2)],
        move_mode='during_episode',
        goal_move_prob=0.05
    )
    
    # Agents
    agent_static = QLearningAgent(env_static.action_space, learning_rate=0.2)
    agent_moving = QLearningAgent(env_moving.action_space, learning_rate=0.2)
    
    # Entraînement court pour comparaison
    print("\n🧠 Entraînement comparatif (200 épisodes chacun)...")
    
    stats_static = agent_static.train(env_static, num_episodes=200, log_interval=50)
    stats_moving = agent_moving.train(env_moving, num_episodes=200, log_interval=50)
    
    # Graphique comparatif
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Récompenses comparées
    window = 20
    moving_avg_static = np.convolve(stats_static['rewards'], 
                                   np.ones(window)/window, mode='valid')
    moving_avg_moving = np.convolve(stats_moving['rewards'], 
                                   np.ones(window)/window, mode='valid')
    
    axes[0, 0].plot(moving_avg_static, 'b-', label='Goal statique', linewidth=2)
    axes[0, 0].plot(moving_avg_moving, 'r-', label='Goal mobile', linewidth=2)
    axes[0, 0].set_xlabel('Épisode')
    axes[0, 0].set_ylabel(f'Récompense moyenne ({window} épisodes)')
    axes[0, 0].set_title('Comparaison des récompenses', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Taux de succès
    success_rate_static = np.array([1 if r > 50 else 0 for r in stats_static['rewards']])
    success_rate_moving = np.array([1 if r > 50 else 0 for r in stats_moving['rewards']])
    
    success_moving_avg_static = np.convolve(success_rate_static, 
                                           np.ones(50)/50, mode='valid')
    success_moving_avg_moving = np.convolve(success_rate_moving, 
                                           np.ones(50)/50, mode='valid')
    
    axes[0, 1].plot(success_moving_avg_static, 'b-', label='Goal statique', linewidth=2)
    axes[0, 1].plot(success_moving_avg_moving, 'r-', label='Goal mobile', linewidth=2)
    axes[0, 1].set_xlabel('Épisode')
    axes[0, 1].set_ylabel(f'Taux de succès ({50} épisodes)')
    axes[0, 1].set_title('Comparaison du taux de succès', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Taille de la table Q
    axes[1, 0].bar(['Goal statique', 'Goal mobile'], 
                  [stats_static['q_table_size'], stats_moving['q_table_size']],
                  color=['blue', 'red'])
    axes[1, 0].set_ylabel('Nombre d\'états dans Q-table')
    axes[1, 0].set_title('Taille de la table Q', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Steps moyens
    axes[1, 1].bar(['Goal statique', 'Goal mobile'], 
                  [np.mean(stats_static['lengths'][-50:]), 
                   np.mean(stats_moving['lengths'][-50:])],
                  color=['blue', 'red'])
    axes[1, 1].set_ylabel('Steps moyens (50 derniers épisodes)')
    axes[1, 1].set_title('Efficacité', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    fig.suptitle('Comparaison: Q-Learning avec Goal Statique vs Mobile', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()
    
    print("\n📈 RÉSULTATS DE LA COMPARAISON:")
    print(f"   Goal statique: {stats_static['goal_reached']}/200 succès "
          f"({stats_static['goal_reached']/200:.1%})")
    print(f"   Goal mobile: {stats_moving['goal_reached']}/200 succès "
          f"({stats_moving['goal_reached']/200:.1%})")
    print(f"\n   Taille Q-table statique: {stats_static['q_table_size']} états")
    print(f"   Taille Q-table mobile: {stats_moving['q_table_size']} états")
    
    print("\n" + "="*70)

def main():
    """Fonction principale"""
    print("\n" + "="*70)
    print("🤖 PROJET GRIDWORLD - Q-LEARNING AVEC GOAL MOBILE")
    print("="*70)
    
    while True:
        print("\nChoisissez une option:")
        print("1. Q-Learning avec goal statique (entre épisodes)")
        print("2. Q-Learning avec goal mobile (pendant l'épisode)")
        print("3. Comparaison goal statique vs mobile")
        print("4. Quitter")
        
        choice = input("\nVotre choix (1-4): ").strip()
        
        if choice == '1':
            demo_qlearning_static_goal()
        elif choice == '2':
            demo_qlearning_moving_goal()
        elif choice == '3':
            compare_static_vs_moving()
        elif choice == '4':
            print("\n👋 Au revoir!")
            break
        else:
            print("❌ Choix invalide. Essayez encore.")

if __name__ == "__main__":
    # Configurer matplotlib pour l'interactivité
    plt.ion()
    
    # Démarrer le programme
    main()
    
    # Garder les fenêtres ouvertes
    input("\n👆 Appuyez sur Entrée pour quitter...")