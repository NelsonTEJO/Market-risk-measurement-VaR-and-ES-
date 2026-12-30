"""VaR et Expected Shortfall d'un portefeuille, horizon 1 jour.

Installation : pip install numpy pandas scipy matplotlib yfinance
Données Yahoo :  python var_es_portefeuille.py
Données à soi :  python var_es_portefeuille.py prix.csv   (colonne Date + une colonne de prix par actif)
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

# %% Paramètres
POIDS = {"AAPL": 0.20, "MSFT": 0.20, "JPM": 0.20, "TLT": 0.25, "GLD": 0.15}
DEBUT, FIN = "2015-01-01", None
VALEUR = 1_000_000          # valeur du portefeuille en USD
NIVEAUX = [0.95, 0.975, 0.99]
FENETRE = 250               # jours utilisés pour le backtest
N_SIM = 200_000
rng = np.random.default_rng(42)


# %% Données
def charger_prix():
    if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
        prix = pd.read_csv(sys.argv[1], index_col="Date", parse_dates=True)
    else:
        import yfinance as yf
        prix = yf.download(list(POIDS), start=DEBUT, end=FIN, auto_adjust=True)["Close"]
    prix = prix[list(POIDS)].sort_index().dropna()
    if len(prix) <= FENETRE + 1:
        raise SystemExit("Pas assez de données (téléchargement échoué ?)")
    return prix


prix = charger_prix()
rend = prix.pct_change().dropna()
w = np.array(list(POIDS.values()))
assert np.isclose(w.sum(), 1), "Les poids doivent sommer à 1"
ptf = rend @ w              # poids constants (rééquilibrage quotidien)


# %% Méthodes : chacune renvoie (VaR, ES) en pertes positives
def empirique(r, c):
    q = np.quantile(r, 1 - c)
    return -q, -r[r <= q].mean()


def historique(c):
    return empirique(ptf.values, c)


def parametrique_normale(c):
    mu, sigma = ptf.mean(), ptf.std()
    z = stats.norm.ppf(1 - c)
    return -(mu + sigma * z), -mu + sigma * stats.norm.pdf(z) / (1 - c)


NU, LOC, ECH = stats.t.fit(ptf)
NU = max(NU, 2.5)           # garantit une variance finie


def parametrique_student(c):
    q = stats.t.ppf(1 - c, NU)
    es = -LOC + ECH * stats.t.pdf(q, NU) / (1 - c) * (NU + q**2) / (NU - 1)
    return -(LOC + ECH * q), es


# Monte Carlo multivarié (corrélations conservées)
mu, cov = rend.mean().values, rend.cov().values
sim_n = rng.multivariate_normal(mu, cov, N_SIM) @ w
chocs = rng.multivariate_normal(np.zeros(len(w)), cov * (NU - 2) / NU, N_SIM)
sim_t = (mu + chocs / np.sqrt(rng.chisquare(NU, N_SIM) / NU)[:, None]) @ w


def mc_normale(c):
    return empirique(sim_n, c)


def mc_student(c):
    return empirique(sim_t, c)


# %% Résultats
methodes = {
    "Historique": historique,
    "Paramétrique normale": parametrique_normale,
    "Paramétrique Student": parametrique_student,
    "Monte Carlo normale": mc_normale,
    "Monte Carlo Student": mc_student,
}
lignes = []
for nom, f in methodes.items():
    for c in NIVEAUX:
        var, es = f(c)
        lignes.append((nom, c, var * VALEUR, es * VALEUR))
resultats = pd.DataFrame(lignes, columns=["Méthode", "Niveau", "VaR", "ES"])
print(f"\nDonnées : {prix.index[0].date()} à {prix.index[-1].date()} | nu Student = {NU:.1f}\n")
print(resultats.to_string(index=False, float_format=lambda x: f"{x:,.3f}" if x < 1 else f"{x:,.0f}"))
resultats.to_csv("resultats_var_es.csv", index=False)


# %% Backtest glissant à 99 % (chaque jour n'utilise que le passé)
def kupiec(n_exc, n, p):
    """p-value du test de couverture inconditionnelle."""
    f = n_exc / n
    lr = -2 * (xlogy(n - n_exc, 1 - p) + xlogy(n_exc, p)
               - xlogy(n - n_exc, 1 - f) - xlogy(n_exc, f))
    return stats.chi2.sf(lr, 1)


c = 0.99
roul = ptf.rolling(FENETRE)
sigma_ewma = np.sqrt((ptf**2).ewm(alpha=0.06, adjust=False).mean())   # RiskMetrics
previsions = pd.DataFrame({
    "Historique": -roul.quantile(1 - c),
    "Normale": -(roul.mean() + roul.std() * stats.norm.ppf(1 - c)),
    "EWMA": -sigma_ewma * stats.norm.ppf(1 - c),
}).shift(1).iloc[FENETRE:]
reel = ptf.iloc[FENETRE:]

print(f"\nBacktest VaR {c:.0%} sur {len(reel)} jours (attendu : {(1 - c) * len(reel):.0f} dépassements)")
for nom in previsions:
    exc = reel < -previsions[nom]
    ratio = (-reel[exc] / previsions[nom][exc]).mean()
    print(f"{nom:12s} dépassements={exc.sum():4d}  p Kupiec={kupiec(exc.sum(), len(reel), 1 - c):.3f}"
          f"  perte moyenne / VaR={ratio:.2f}")

# %% Graphique
plt.figure(figsize=(11, 5))
plt.plot(reel.index, -reel, lw=0.6, color="grey", label="Perte réalisée")
for nom in previsions:
    plt.plot(previsions.index, previsions[nom], lw=1, label=f"VaR {nom}")
plt.ylabel("Perte journalière")
plt.legend()
plt.tight_layout()
plt.savefig("backtest_var.png", dpi=150)
if "agg" not in plt.get_backend().lower():
    plt.show()
