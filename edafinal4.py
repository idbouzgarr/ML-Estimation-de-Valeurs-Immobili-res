# =============================================================================
# ÉTAPE 4 — PREMIER MODÈLE : RÉGRESSION LINÉAIRE
# Projet : Prédiction de Valeur Immobilière
# Dataset : Ames Housing (Kaggle)
# =============================================================================
#
# OBJECTIF :
# Entraîner notre PREMIER modèle ML : la Régression Linéaire.
# C'est le modèle le plus simple qui existe → parfait pour commencer.
#
# La régression linéaire cherche la meilleure droite (ou hyperplan)
# qui relie les variables au prix.
# Formule : Prix = a1×Surface + a2×Qualité + a3×Année + ... + b
#
# FICHIER D'ENTRÉE  : ames_encoded.csv  (créé par edafinal3.py)
# FICHIER DE SORTIE : resultats_lineaire.csv
#
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print(" Bibliothèques importées")


# -----------------------------------------------------------------------------
# PARTIE 1 — CHARGEMENT ET PRÉPARATION
# -----------------------------------------------------------------------------

df = pd.read_csv('ames_encoded.csv')
print(f" Dataset chargé : {df.shape[0]} maisons × {df.shape[1]} colonnes")

# Séparation X (variables explicatives) et y (variable cible)
#
# X = toutes les colonnes SAUF SalePrice et SalePrice_log
#   → ce sont les informations qu'on donne au modèle
#
# y = SalePrice_log
#   → c'est ce que le modèle doit prédire
#   → on utilise la version log car elle est plus symétrique

X = df.drop(columns=['SalePrice', 'SalePrice_log'])
y = df['SalePrice_log']

print(f"\n   X (variables explicatives) : {X.shape[1]} colonnes")
print(f"   y (variable cible)          : SalePrice_log")


# -----------------------------------------------------------------------------
# PARTIE 2 — TRAIN / TEST SPLIT
# -----------------------------------------------------------------------------
#
# On divise le dataset en deux parties :
#
#   Train set (80%) → le modèle APPREND sur ces données
#   Test set  (20%) → on ÉVALUE le modèle sur ces données
#
# random_state=42 → fixe le hasard pour obtenir la même séparation à chaque fois

print("\n" + "="*60)
print("PARTIE 2 — TRAIN / TEST SPLIT")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% pour le test
    random_state=42     # reproductibilité
)

print(f"\n   Train set : {X_train.shape[0]} maisons (80%)")
print(f"   Test set  : {X_test.shape[0]} maisons (20%)")


# -----------------------------------------------------------------------------
# PARTIE 3 — STANDARDISATION (StandardScaler)
# -----------------------------------------------------------------------------
#
# La régression linéaire est sensible à l'ÉCHELLE des variables.
# GrLivArea varie entre 400 et 4000 (ft²)
# OverallQual varie entre 1 et 10
# Ces échelles très différentes peuvent biaiser le modèle.
#
# StandardScaler → transforme chaque colonne pour qu'elle ait :
#   → moyenne = 0
#   → écart-type = 1
#
# Formule : valeur_standardisée = (valeur - moyenne) / écart-type
#
# RÈGLE IMPORTANTE :
# On calcule la moyenne et l'écart-type UNIQUEMENT sur le train set.
# On applique ensuite cette transformation sur le test set.
# Pourquoi ? Le test set simule des données "futures" qu'on ne connaît pas.
# Si on utilisait les stats du test set, on "tricherait".

print("\n" + "="*60)
print("PARTIE 3 — STANDARDISATION")
print("="*60)

scaler = StandardScaler()

# fit_transform → calcule les stats (fit) ET applique la transformation (transform)
# sur le train set en une seule étape
X_train_sc = scaler.fit_transform(X_train)

# transform seulement (pas de fit) → utilise les stats calculées sur le train
X_test_sc = scaler.transform(X_test)

print(f"\n   Avant standardisation — GrLivArea : min={X_train['GrLivArea'].min()}, max={X_train['GrLivArea'].max()}")
print(f"   Après standardisation — GrLivArea : min={X_train_sc[:,0].min():.2f}, max={X_train_sc[:,0].max():.2f}")
print(" Standardisation OK — toutes les variables sur la même échelle")


# -----------------------------------------------------------------------------
# PARTIE 4 — ENTRAÎNEMENT DU MODÈLE
# -----------------------------------------------------------------------------
#
# La régression linéaire cherche les coefficients a1, a2, a3... et b tels que :
# SalePrice_log = a1×GrLivArea + a2×OverallQual + a3×YearBuilt + ... + b
#
# .fit(X_train, y_train) → le modèle apprend les meilleurs coefficients
# C'est la phase d'APPRENTISSAGE.

print("\n" + "="*60)
print("PARTIE 4 — ENTRAÎNEMENT")
print("="*60)

modele = LinearRegression()
modele.fit(X_train_sc, y_train)

print(" Modèle entraîné !")

# Afficher les 5 coefficients les plus importants
coefs = pd.Series(modele.coef_, index=X.columns)
top5 = coefs.abs().sort_values(ascending=False).head(5)
print(f"\n   Top 5 variables les plus importantes :")
for col, val in top5.items():
    signe = '+' if coefs[col] > 0 else '-'
    print(f"   {signe} {col:25s} coefficient = {coefs[col]:+.4f}")


# -----------------------------------------------------------------------------
# PARTIE 5 — PRÉDICTIONS ET ÉVALUATION
# -----------------------------------------------------------------------------
#
# MÉTRIQUES D'ÉVALUATION :
#
# RMSE (Root Mean Square Error) = Racine de l'Erreur Quadratique Moyenne
#   → Mesure l'erreur moyenne de prédiction EN DOLLARS
#   → Plus petit = mieux
#   → Ex: RMSE = 25 000$ → le modèle se trompe en moyenne de 25 000$
#
# R² Score (coefficient de détermination)
#   → Mesure la proportion de la variance expliquée par le modèle
#   → Entre 0 et 1. Plus proche de 1 = mieux.
#   → Ex: R² = 0.85 → le modèle explique 85% de la variation des prix
#
# les prédictions sont en log(prix).
# On reconvertit en dollars avec np.expm1() [inverse de np.log1p()]

print("\n" + "="*60)
print("PARTIE 5 — PRÉDICTIONS ET ÉVALUATION")
print("="*60)

# Prédictions sur le test set (données que le modèle n'a JAMAIS vues)
y_pred_log = modele.predict(X_test_sc)

# Reconversion log → dollars
y_pred_dollars = np.expm1(y_pred_log)
y_test_dollars = np.expm1(y_test)

# Calcul des métriques
rmse_log     = np.sqrt(mean_squared_error(y_test, y_pred_log))
r2           = r2_score(y_test, y_pred_log)
rmse_dollars = np.sqrt(mean_squared_error(y_test_dollars, y_pred_dollars))

print(f"\n   RÉSULTATS — Régression Linéaire")
print(f"   {'─'*40}")
print(f"   RMSE (log)    : {rmse_log:.4f}")
print(f"   R² Score      : {r2:.4f}  ({r2*100:.1f}% de variance expliquée)")
print(f"   RMSE ($)      : ${rmse_dollars:,.0f}")
print(f"   {'─'*40}")
print(f"\n   Interprétation :")
print(f"   → Le modèle se trompe en moyenne de ${rmse_dollars:,.0f}")
print(f"   → Il explique {r2*100:.1f}% des variations de prix")

# Sauvegarde des résultats pour la comparaison finale (Étape 6)
resultats = pd.DataFrame({
    'Modele': ['Régression Linéaire'],
    'RMSE_log': [round(rmse_log, 4)],
    'R2': [round(r2, 4)],
    'RMSE_dollars': [round(rmse_dollars, 0)]
})
resultats.to_csv('resultats_lineaire.csv', index=False)


# -----------------------------------------------------------------------------
# PARTIE 6 — VISUALISATIONS
# -----------------------------------------------------------------------------

fig = plt.figure(figsize=(16, 11))
fig.patch.set_facecolor('#F8F9FA')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

BLEU   = '#2C7BB6'
VERT   = '#1A9850'
ORANGE = '#F46D43'
ROUGE  = '#D73027'

# ── Graphique 1 : Prédictions vs Réel ─────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
ax1.scatter(y_test_dollars, y_pred_dollars, alpha=0.35, s=12, color=BLEU)
lims = [y_test_dollars.min(), y_test_dollars.max()]
ax1.plot(lims, lims, 'r--', linewidth=2, label='Prédiction parfaite')
ax1.set_title(f'Prédictions vs Valeurs Réelles\nR² = {r2:.4f} | RMSE = ${rmse_dollars:,.0f}',
              fontsize=12, fontweight='bold')
ax1.set_xlabel('Prix Réel ($)')
ax1.set_ylabel('Prix Prédit ($)')
ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1000:.0f}K'))
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1000:.0f}K'))
ax1.legend()

# ── Graphique 2 : Distribution des résidus ────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
residus = y_test.values - y_pred_log
ax2.hist(residus, bins=40, color=BLEU, edgecolor='white', alpha=0.85)
ax2.axvline(0, color='red', linestyle='--', linewidth=2)
ax2.set_title('Distribution des Résidus\n(erreurs du modèle)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Résidu (réel - prédit)')
ax2.set_ylabel('Fréquence')
ax2.text(0.05, 0.92, f'Moyenne: {residus.mean():.4f}',
         transform=ax2.transAxes, fontsize=9,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

# ── Graphique 3 : Top 10 coefficients ─────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, :2])
top10 = coefs.abs().sort_values(ascending=False).head(10)
top10_vals = coefs[top10.index]
colors_coef = [VERT if v > 0 else ROUGE for v in top10_vals.values]
ax3.barh(top10.index, top10_vals.values, color=colors_coef, alpha=0.85, edgecolor='white')
ax3.axvline(0, color='black', linewidth=0.8)
ax3.set_title('Top 10 Coefficients du Modèle\n(vert = augmente le prix | rouge = diminue le prix)',
              fontsize=12, fontweight='bold')
ax3.set_xlabel('Valeur du coefficient')
ax3.invert_yaxis()

# ── Graphique 4 : Résidu vs Prédit ────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
ax4.scatter(y_pred_log, residus, alpha=0.35, s=10, color=ORANGE)
ax4.axhline(0, color='red', linestyle='--', linewidth=1.5)
ax4.set_title('Résidus vs Prédictions\n(doit être centré sur 0)', fontsize=12, fontweight='bold')
ax4.set_xlabel('Valeurs prédites (log)')
ax4.set_ylabel('Résidus')

fig.suptitle('Étape 4 — Régression Linéaire', fontsize=15, fontweight='bold', y=1.01)
plt.savefig('etape4_regression_lineaire.png', dpi=130, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print("\n Graphique sauvegardé : etape4_regression_lineaire.png")


# -----------------------------------------------------------------------------
# RÉSUMÉ FINAL
# -----------------------------------------------------------------------------

print("\n" + "="*60)
print("ÉTAPE 4 TERMINÉE — RÉSUMÉ")
print("="*60)
print(f"  Modèle         : Régression Linéaire")
print(f"  Train set      : {X_train.shape[0]} maisons")
print(f"  Test set       : {X_test.shape[0]} maisons")
print(f"  R² Score       : {r2:.4f} ({r2*100:.1f}%)")
print(f"  RMSE ($)       : ${rmse_dollars:,.0f}")
print()
print("  Fichiers créés :")
print("    → resultats_lineaire.csv             (métriques pour Étape 6)")
print("    → etape4_regression_lineaire.png")