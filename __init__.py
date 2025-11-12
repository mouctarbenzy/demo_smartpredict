
"""SmartPredict: maintenance prédictive des transformateurs (demo hackathon).

Modules:
- simulate: génération de données physiques (multi-transformateurs, dérives)
- features: extraction d'indicateurs physiques
- labeling: création de labels supervision (panne < 48h)
- model: apprentissage IA (RandomForest) + règle de persistance
- plots: visualisations prêtes pour la démo
"""
__all__ = ["simulate", "features", "labeling", "model", "plots"]
