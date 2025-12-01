#!/usr/bin/env python3
"""
Lanceur simple pour tester rapidement
"""

print("🚀 LANCEUR SIMPLE - PROJET GRIDWORLD")
print("="*50)

print("\nOptions disponibles:")
print("1. python test_complet.py    - Test intégral de tout")
print("2. python demo_qlearning.py  - Q-Learning avec menu")
print("3. python main.py            - Value Iteration original")
print("4. python demo_optimal.py    - Chemin optimal avec animation")

import subprocess
import sys

choix = input("\nQue voulez-vous exécuter? (1-4): ").strip()

if choix == '1':
    print("\n🎬 Lancement du test complet...")
    subprocess.run([sys.executable, "test_complet.py"])
    
elif choix == '2':
    print("\n🧠 Lancement de Q-Learning...")
    subprocess.run([sys.executable, "demo_qlearning.py"])
    
elif choix == '3':
    print("\n⚡ Lancement de Value Iteration...")
    subprocess.run([sys.executable, "main.py"])
    
elif choix == '4':
    print("\n🎯 Lancement de l'animation du chemin optimal...")
    subprocess.run([sys.executable, "demo_optimal.py"])
    
else:
    print("❌ Choix invalide")