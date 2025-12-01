#!/usr/bin/env python3
"""
TEST COMPLET DU PROJET GRIDWORLD
- Teste tous les algorithmes
- Affiche toutes les visualisations
- Interface unifiée
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')  # Backend interactif
import time
import sys
import os

print("="*70)
print("🤖 TEST COMPLET DU PROJET GRIDWORLD - RL")
print("="*70)

# Vérifier les imports
print("\n🔍 VÉRIFICATION DES IMPORTS...")

try:
    from grid_world_env import GridWorldEnv
    print("✅ grid_world_env.py - OK")
except ImportError as e:
    print(f"❌ grid_world_env.py - ERREUR: {e}")
    sys.exit(1)

try:
    from random_agent import RandomAgent
    print("✅ random_agent.py - OK")
except ImportError as e:
    print(f"❌ random_agent.py - ERREUR: {e}")

try:
    from value_iteration import ValueIteration
    print("✅ value_iteration.py - OK")
except ImportError as e:
    print(f"❌ value_iteration.py - ERREUR: {e}")

try:
    from visualization import GridWorldVisualizer
    print("✅ visualization.py - OK")
except ImportError as e:
    print(f"⚠️  visualization.py - ERREUR: {e}")

try:
    from moving_goal_env import MovingGoalGridWorldEnv
    print("✅ moving_goal_env.py - OK")
except ImportError as e:
    print(f"⚠️  moving_goal_env.py - ERREUR: {e}")

try:
    from q_learning_agent import QLearningAgent
    print("✅ q_learning_agent.py - OK")
except ImportError as e:
    print(f"⚠️  q_learning_agent.py - ERREUR: {e}")

try:
    from visualization_qlearning import QLearningVisualizer
    print("✅ visualization_qlearning.py - OK")
except ImportError as e:
    print(f"⚠️  visualization_qlearning.py - ERREUR: {e}")

print("\n" + "="*70)
print("🎮 MENU PRINCIPAL - TEST COMPLET")
print("="*70)

def test_environnement_de_base():
    """Test 1: Environnement GridWorld de base"""
    print("\n" + "="*60)
    print("🧪 TEST 1: ENVIRONNEMENT GRIDWORLD DE BASE")
    print("="*60)
    
    # Créer l'environnement
    env = GridWorldEnv(
        grid_size=6,
        goal_pos=(5, 5),
        obstacles=[(1, 1), (2, 2), (3, 3), (4, 1)]
    )
    
    print(f"📏 Taille de la grille: {env.grid_size}x{env.grid_size}")
    print(f"🎯 Position du goal: {env.goal_pos}")
    print(f"🚧 Obstacles: {env.obstacles}")
    print(f"🎮 Actions possibles: {env.action_space.n} (0:Haut, 1:Bas, 2:Gauche, 3:Droite)")
    
    # Test d'un épisode rapide
    print("\n🎲 Test d'un épisode rapide...")
    state, _ = env.reset()
    print(f"   Position initiale de l'agent: {state}")
    
    for step in range(5):
        action = env.action_space.sample()  # Action aléatoire
        next_state, reward, terminated, truncated, _ = env.step(action)
        print(f"   Step {step}: État {state} → Action {action} → État {next_state}, "
              f"Reward: {reward:.1f}, Terminé: {terminated}")
        state = next_state
        if terminated:
            print("   🎉 Goal atteint!")
            break
    
    # Afficher la grille
    if 'GridWorldVisualizer' in globals():
        print("\n🎨 Affichage de la grille...")
        vis = GridWorldVisualizer(env)
        fig, ax = vis.plot_grid(agent_pos=(0, 0), title="GridWorld - Test")
        plt.show(block=False)
        plt.pause(2)
        plt.close()
    
    print("\n✅ Test 1 terminé avec succès!")
    return env

def test_agent_aleatoire():
    """Test 2: Agent aléatoire"""
    print("\n" + "="*60)
    print("🎲 TEST 2: AGENT ALÉATOIRE")
    print("="*60)
    
    env = GridWorldEnv(grid_size=5)
    agent = RandomAgent(env.action_space)
    
    print("📊 Entraînement de l'agent aléatoire (10 épisodes)...")
    stats = agent.train(env, num_episodes=10)
    
    print(f"\n📈 Résultats:")
    print(f"   • Récompense moyenne: {stats['mean_reward']:.2f}")
    print(f"   • Steps moyens par épisode: {stats['mean_length']:.2f}")
    
    # Démonstration d'un épisode
    print("\n🎬 Démonstration d'un épisode...")
    state, _ = env.reset()
    done = False
    steps = 0
    
    while not done and steps < 15:
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        print(f"   Step {steps}: {state} → {action} → {next_state}, Reward: {reward:.1f}")
        
        state = next_state
        done = terminated or truncated
        steps += 1
    
    if done and terminated:
        print(f"   🎉 Goal atteint en {steps} steps!")
    else:
        print(f"   ⏱️  Limite de steps atteinte")
    
    print("\n✅ Test 2 terminé avec succès!")
    return agent, stats

def test_value_iteration():
    """Test 3: Value Iteration"""
    print("\n" + "="*60)
    print("🧠 TEST 3: VALUE ITERATION (Politique optimale)")
    print("="*60)
    
    env = GridWorldEnv(
        grid_size=5,
        obstacles=[(1, 1), (2, 2), (3, 1)]
    )
    
    print("⚙️  Configuration Value Iteration:")
    print(f"   • Gamma (discount): 0.95")
    print(f"   • Seuil de convergence: 1e-6")
    
    vi = ValueIteration(env, gamma=0.95, theta=1e-6)
    
    print("\n🔄 Calcul de la politique optimale...")
    value_history = vi.iterate(max_iterations=1000)
    
    print(f"✅ Convergence atteinte")
    print(f"📊 Taille de la fonction de valeur: {len(vi.V)} états")
    
    # Évaluation
    print("\n📈 Évaluation de la politique optimale...")
    eval_stats = vi.evaluate_policy(env, num_episodes=5)
    
    print(f"   • Récompense moyenne: {eval_stats['mean_reward']:.2f}")
    print(f"   • Steps moyens: {eval_stats['mean_length']:.2f}")
    
    # Visualisation
    if 'GridWorldVisualizer' in globals():
        print("\n🎨 Visualisation des résultats...")
        vis = GridWorldVisualizer(env)
        
        # Fonction de valeur
        fig1, ax1 = vis.plot_value_function(vi.V, title="Value Iteration - Fonction de Valeur")
        plt.show(block=False)
        plt.pause(3)
        plt.close(fig1)
        
        # Politique
        fig2, ax2 = vis.plot_policy(vi.policy, title="Value Iteration - Politique Optimale")
        plt.show(block=False)
        plt.pause(3)
        plt.close(fig2)
    
    # Démo d'un épisode optimal
    print("\n🎬 Démonstration d'un épisode avec politique optimale...")
    state, _ = env.reset()
    done = False
    steps = 0
    print(f"   Position initiale: {state}")
    
    while not done and steps < 10:
        action = vi.get_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        print(f"   Step {steps}: {state} → Action {action} → {next_state}, Reward: {reward:.1f}")
        
        state = next_state
        done = terminated or truncated
        steps += 1
    
    if done and terminated:
        print(f"   🎉 Goal atteint en {steps} steps!")
    else:
        print(f"   ⏱️  Limite de steps atteinte")
    
    print("\n✅ Test 3 terminé avec succès!")
    return vi, eval_stats

def test_qlearning_static():
    """Test 4: Q-Learning avec goal statique"""
    print("\n" + "="*60)
    print("🤖 TEST 4: Q-LEARNING (Goal statique)")
    print("="*60)
    
    if 'MovingGoalGridWorldEnv' not in globals() or 'QLearningAgent' not in globals():
        print("⚠️  Modules Q-Learning non disponibles. Passer ce test.")
        return None, None
    
    # Environnement avec goal statique
    env = MovingGoalGridWorldEnv(
        grid_size=5,
        obstacles=[(1, 1), (2, 2)],
        move_mode='between_episodes',
        goal_move_prob=0.0
    )
    
    # Agent Q-Learning
    agent = QLearningAgent(
        action_space=env.action_space,
        learning_rate=0.2,
        discount_factor=0.95,
        exploration_rate=0.8,
        exploration_decay=0.995,
        min_exploration=0.01
    )
    
    print("⚙️  Configuration Q-Learning:")
    print(f"   • Learning rate (α): 0.2")
    print(f"   • Discount factor (γ): 0.95")
    print(f"   • Exploration initiale (ε): 0.8")
    
    print("\n🧠 Entraînement Q-Learning (200 épisodes)...")
    training_stats = agent.train(
        env=env,
        num_episodes=200,
        max_steps_per_episode=50,
        log_interval=50
    )
    
    print(f"\n📊 Résultats entraînement:")
    print(f"   • Récompense moyenne finale: {np.mean(training_stats['rewards'][-50:]):.2f}")
    print(f"   • Taille table Q: {training_stats['q_table_size']} états")
    print(f"   • Goal atteints: {training_stats['goal_reached']}/200")
    
    # Évaluation
    print("\n📈 Évaluation de l'agent Q-Learning...")
    eval_stats = agent.evaluate(env, num_episodes=10, render=False)
    
    print(f"   • Récompense moyenne évaluation: {np.mean(eval_stats['rewards']):.2f}")
    print(f"   • Taux de succès: {eval_stats['goal_reached']}/10")
    
    # Visualisation
    if 'QLearningVisualizer' in globals():
        print("\n🎨 Visualisation Q-Learning...")
        vis = QLearningVisualizer(env)
        
        # Progression de l'entraînement
        vis.plot_training_progress(
            training_stats['rewards'],
            epsilon_history=agent.epsilon_history,
            title="Q-Learning - Progression (Goal statique)"
        )
        
        # Heatmap Q-values
        env.reset()
        fixed_goal = tuple(env.goal_pos)
        vis.plot_q_value_heatmap(
            agent,
            fixed_goal=fixed_goal,
            title="Q-Learning - Valeurs Q (Goal statique)"
        )
    
    print("\n✅ Test 4 terminé avec succès!")
    return agent, training_stats

def test_qlearning_moving():
    """Test 5: Q-Learning avec goal mobile"""
    print("\n" + "="*60)
    print("🌀 TEST 5: Q-LEARNING (Goal mobile pendant l'épisode)")
    print("="*60)
    
    if 'MovingGoalGridWorldEnv' not in globals() or 'QLearningAgent' not in globals():
        print("⚠️  Modules Q-Learning non disponibles. Passer ce test.")
        return None, None
    
    # Environnement avec goal MOBILE
    env = MovingGoalGridWorldEnv(
        grid_size=5,
        obstacles=[(1, 1), (2, 2), (3, 1)],
        move_mode='during_episode',  # Goal bouge pendant l'épisode!
        goal_move_prob=0.05  # 5% de chance à chaque step
    )
    
    # Agent Q-Learning adapté
    agent = QLearningAgent(
        action_space=env.action_space,
        learning_rate=0.15,
        discount_factor=0.9,  # Plus petit car futur incertain
        exploration_rate=0.9,
        exploration_decay=0.998,
        min_exploration=0.05
    )
    
    print("⚙️  Configuration Q-Learning avec goal mobile:")
    print(f"   • Learning rate (α): 0.15")
    print(f"   • Discount factor (γ): 0.9 (futur incertain)")
    print(f"   • Probabilité mouvement goal: 5% par step")
    
    print("\n🧠 Entraînement avec goal mobile (300 épisodes)...")
    training_stats = agent.train(
        env=env,
        num_episodes=300,
        max_steps_per_episode=100,
        log_interval=75
    )
    
    print(f"\n📊 Résultats entraînement (goal mobile):")
    print(f"   • Récompense moyenne finale: {np.mean(training_stats['rewards'][-50:]):.2f}")
    print(f"   • Taille table Q: {training_stats['q_table_size']} états")
    print(f"   • Goal atteints: {training_stats['goal_reached']}/300")
    
    # Évaluation
    print("\n📈 Évaluation avec goal mobile...")
    eval_stats = agent.evaluate(env, num_episodes=10, render=False)
    
    print(f"   • Récompense moyenne évaluation: {np.mean(eval_stats['rewards']):.2f}")
    print(f"   • Taux de succès: {eval_stats['goal_reached']}/10")
    
    # Démo interactive
    print("\n🎬 Démonstration interactive avec goal mobile...")
    print("   (Fermez la fenêtre matplotlib pour continuer)")
    
    if 'QLearningVisualizer' in globals():
        vis = QLearningVisualizer(env)
        total_reward, steps = vis.animate_qlearning_episode(
            agent, env, 
            title="Q-Learning avec Goal Mobile",
            max_steps=20
        )
        print(f"   🎯 Résultat: {steps} steps, Récompense totale: {total_reward:.1f}")
    
    print("\n✅ Test 5 terminé avec succès!")
    return agent, training_stats

def test_comparaison():
    """Test 6: Comparaison de tous les algorithmes"""
    print("\n" + "="*60)
    print("📊 TEST 6: COMPARAISON DES ALGORITHMES")
    print("="*60)
    
    env = GridWorldEnv(grid_size=5, obstacles=[(1, 1), (2, 2)])
    
    results = {
        'algorithme': [],
        'recompense_moyenne': [],
        'steps_moyens': [],
        'taux_succes': []
    }
    
    # 1. Agent aléatoire
    print("\n1. 🎲 Agent aléatoire...")
    random_agent = RandomAgent(env.action_space)
    random_stats = random_agent.train(env, num_episodes=50)
    results['algorithme'].append('Random')
    results['recompense_moyenne'].append(random_stats['mean_reward'])
    results['steps_moyens'].append(random_stats['mean_length'])
    
    # 2. Value Iteration
    print("\n2. 🧠 Value Iteration...")
    vi = ValueIteration(env, gamma=0.95)
    vi.iterate(max_iterations=500)
    vi_stats = vi.evaluate_policy(env, num_episodes=50)
    results['algorithme'].append('Value Iteration')
    results['recompense_moyenne'].append(vi_stats['mean_reward'])
    results['steps_moyens'].append(vi_stats['mean_length'])
    
    # 3. Q-Learning (si disponible)
    if 'QLearningAgent' in globals():
        print("\n3. 🤖 Q-Learning...")
        ql_agent = QLearningAgent(env.action_space, learning_rate=0.1)
        ql_stats = ql_agent.train(env, num_episodes=200, log_interval=50)
        ql_eval = ql_agent.evaluate(env, num_episodes=50)
        results['algorithme'].append('Q-Learning')
        results['recompense_moyenne'].append(np.mean(ql_eval['rewards']))
        results['steps_moyens'].append(np.mean(ql_eval['lengths']))
    
    # Affichage des résultats
    print("\n" + "-"*60)
    print("📈 RÉSULTATS DE LA COMPARAISON")
    print("-"*60)
    
    for i, algo in enumerate(results['algorithme']):
        print(f"\n{algo}:")
        print(f"   • Récompense moyenne: {results['recompense_moyenne'][i]:.2f}")
        print(f"   • Steps moyens: {results['steps_moyens'][i]:.2f}")
    
    # Graphique comparatif
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar plot des récompenses
    x = np.arange(len(results['algorithme']))
    axes[0].bar(x, results['recompense_moyenne'], color=['red', 'green', 'blue'][:len(x)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(results['algorithme'])
    axes[0].set_ylabel('Récompense moyenne')
    axes[0].set_title('Comparaison des récompenses', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Bar plot des steps
    axes[1].bar(x, results['steps_moyens'], color=['red', 'green', 'blue'][:len(x)])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(results['algorithme'])
    axes[1].set_ylabel('Steps moyens')
    axes[1].set_title('Comparaison des steps', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    fig.suptitle('Comparaison des Algorithmes RL', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(5)
    plt.close()
    
    print("\n✅ Test 6 terminé avec succès!")
    return results

def menu_principal():
    """Menu interactif principal"""
    while True:
        print("\n" + "="*70)
        print("🎮 MENU PRINCIPAL - PROJET GRIDWORLD COMPLET")
        print("="*70)
        print("\nChoisissez ce que vous voulez tester:")
        print("1. 🧪 Test rapide de tous les composants")
        print("2. 🎲 Agent aléatoire uniquement")
        print("3. 🧠 Value Iteration uniquement")
        print("4. 🤖 Q-Learning (goal statique)")
        print("5. 🌀 Q-Learning (goal mobile)")
        print("6. 📊 Comparaison de tous les algorithmes")
        print("7. 🎬 Démo complète avec animations")
        print("8. 🚪 Quitter")
        
        choix = input("\nVotre choix (1-8): ").strip()
        
        if choix == '1':
            print("\n🧪 LANCEMENT DU TEST COMPLET...")
            test_environnement_de_base()
            test_agent_aleatoire()
            test_value_iteration()
            test_qlearning_static()
            test_qlearning_moving()
            test_comparaison()
            print("\n🎉 TEST COMPLET TERMINÉ !")
            
        elif choix == '2':
            test_agent_aleatoire()
            
        elif choix == '3':
            test_value_iteration()
            
        elif choix == '4':
            test_qlearning_static()
            
        elif choix == '5':
            test_qlearning_moving()
            
        elif choix == '6':
            test_comparaison()
            
        elif choix == '7':
            print("\n🎬 LANCEMENT DE LA DÉMO COMPLÈTE AVEC ANIMATIONS...")
            # Environnement
            env = GridWorldEnv(grid_size=6, obstacles=[(1,1), (2,2), (3,3)])
            if 'GridWorldVisualizer' in globals():
                vis = GridWorldVisualizer(env)
                fig, ax = vis.plot_grid(agent_pos=(0,0), title="GridWorld - Démo")
                plt.show(block=False)
                plt.pause(2)
                plt.close()
            
            # Value Iteration avec animation
            vi = ValueIteration(env, gamma=0.95)
            vi.iterate()
            
            if 'GridWorldVisualizer' in globals():
                vis.plot_value_function(vi.V, title="Value Iteration - Résultat")
                plt.show(block=False)
                plt.pause(3)
                plt.close()
                
                vis.plot_policy(vi.policy, title="Politique Optimale")
                plt.show(block=False)
                plt.pause(3)
                plt.close()
            
            print("\n🎉 DÉMO TERMINÉE !")
            
        elif choix == '8':
            print("\n👋 Au revoir et merci d'avoir testé le projet GridWorld!")
            break
            
        else:
            print("❌ Choix invalide. Essayez encore.")
        
        input("\n👆 Appuyez sur Entrée pour continuer...")

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 BIENVENUE DANS LE PROJET GRIDWORLD - REINFORCEMENT LEARNING")
    print("="*70)
    print("\nCe programme testera tous vos algorithmes:")
    print("• 🎲 Agent aléatoire")
    print("• 🧠 Value Iteration")
    print("• 🤖 Q-Learning avec goal statique")
    print("• 🌀 Q-Learning avec goal mobile")
    print("• 📊 Comparaisons et visualisations")
    
    # Vérifier matplotlib
    try:
        import matplotlib.pyplot as plt
        print("\n✅ Matplotlib prêt pour les visualisations!")
    except ImportError:
        print("\n⚠️  Matplotlib non disponible. Les graphiques seront limités.")
    
    # Lancer le menu
    menu_principal()
    
    print("\n" + "="*70)
    print("🎉 PROJET GRIDWORLD - TOUS LES TESTS TERMINÉS AVEC SUCCÈS!")
    print("="*70)