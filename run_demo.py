# run_demo.py - Exécute la démo directement
import matplotlib
# Utiliser backend interactif
matplotlib.use('TkAgg')

from demo_optimal import main_demo

if __name__ == "__main__":
    print("🚀 Lancement de la démonstration GridWorld...")
    main_demo()
    
    # Garder les fenêtres ouvertes
    input("\n👆 Appuyez sur Entrée pour quitter...")