"""
Análisis adicionales para el capítulo de Resultados:
 (a) comportamiento mensual del dataset, (b) recomendación media por mes,
 (c) tiempo de cómputo por inferencia, (d) casos de prueba en el plano
 humedad-temperatura, (e) estabilidad ante perturbaciones de las entradas,
 (f) activación de reglas para un caso ejemplo.
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fuzzy_riego import (calcular_tiempo_riego, categorizar, sistema_ctrl,
                         humedad_suelo, temperatura, tiempo_riego)
from evaluacion import criterio_referencia  # noqa  (re-ejecuta evaluacion.py)

MESES = ["Enero","Febrero","Marzo","Abril","Mayo","Junio","Julio","Agosto",
         "Septiembre","Octubre","Noviembre","Diciembre"]
ABR = [m[:3] for m in MESES]

df = pd.read_csv("datos/dataset_trujillo_riego_resultados.csv")
g = df.groupby("mes").mean(numeric_only=True).reindex(MESES)

# (a) Dataset por mes -------------------------------------------------------
fig, (ax1, axt) = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True,
                               gridspec_kw={"height_ratios": [1.5, 1]})
ax1.bar(ABR, g["precipitacion_mes_mm"], color="#9ecae1", label="Precipitación (mm)")
ax1.set_ylabel("Precipitación (mm)")
ax2 = ax1.twinx()
ax2.plot(ABR, g["humedad_suelo_pct"], color="#08519c", marker="o", label="Índice de humedad de suelo (%)")
ax2.set_ylabel("Humedad de suelo (%)")
ax2.set_ylim(0, 100)
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
ax1.set_title("(a) Precipitación e índice de humedad de suelo", fontsize=9)
ax1.grid(alpha=0.3)
axt.plot(ABR, g["temperatura_C"], color="#d94801", marker="s")
axt.set_ylabel("Temperatura (°C)")
axt.set_title("(b) Temperatura media", fontsize=9)
axt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figuras/dataset_mensual.png", dpi=200); plt.close()

# (b) Recomendación media por mes -----------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 2.8))
ax.bar(ABR, g["tiempo_riego_min"], color="#41ab5d")
ax.set_ylabel("Tiempo de riego medio (min)")
ax.axhline(20, color="gray", linestyle=":", linewidth=1)
ax.text(11.4, 20.6, "límite corto/moderado", fontsize=7, ha="right", color="gray")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.savefig("figuras/riego_mensual.png", dpi=200); plt.close()
print("Riego medio por mes (min):")
print(g["tiempo_riego_min"].round(1).to_string())

# (c) Tiempo de cómputo ----------------------------------------------------
rng = np.random.default_rng(1)
Hs = rng.uniform(0, 100, 300); Ts = rng.uniform(10, 35, 300)
t0 = time.perf_counter()
for h, t in zip(Hs, Ts):
    calcular_tiempo_riego(h, t)
dt = (time.perf_counter() - t0) / len(Hs) * 1000
print(f"\nTiempo medio por inferencia: {dt:.2f} ms (n={len(Hs)})")

# (d) Casos de prueba en el plano -------------------------------------------
ev = pd.read_csv("datos/evaluacion_casos_prueba.csv")
Hg = np.linspace(0, 100, 101); Tg = np.linspace(10, 35, 51)
cat_idx = {"corto": 0, "moderado": 1, "prolongado": 2}
Z = np.array([[cat_idx[categorizar(calcular_tiempo_riego(h, t))] for h in Hg] for t in Tg])
fig, ax = plt.subplots(figsize=(5.2, 3.8))
from matplotlib.colors import ListedColormap
ax.contourf(Hg, Tg, Z, levels=[-0.5, 0.5, 1.5, 2.5],
            colors=["#c7e9c0", "#fff3b0", "#fdc9a8"], alpha=0.9)
ok = ev["categoria_sistema"] == ev["categoria_referencia"]
ax.scatter(ev.loc[ok, "humedad_suelo_pct"], ev.loc[ok, "temperatura_C"],
           c="#238b45", s=36, edgecolor="k", label="Coincide (16)")
ax.scatter(ev.loc[~ok, "humedad_suelo_pct"], ev.loc[~ok, "temperatura_C"],
           c="#cb181d", marker="X", s=80, edgecolor="k", label="Discrepa (2)")
ax.set_xlabel("Humedad del suelo (%)"); ax.set_ylabel("Temperatura (°C)")
ax.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig("figuras/casos_plano.png", dpi=200); plt.close()
print("\nCasos que discrepan:")
print(ev.loc[~ok, ["humedad_suelo_pct","temperatura_C","tiempo_riego_min","categoria_sistema","categoria_referencia"]].to_string(index=False))

# (e) Estabilidad ante perturbaciones ----------------------------------------
rng = np.random.default_rng(2024)
N = 50
est_f, est_r = [], []
for _, r in ev.iterrows():
    base_f = categorizar(calcular_tiempo_riego(r.humedad_suelo_pct, r.temperatura_C))
    base_r = criterio_referencia(r.humedad_suelo_pct, r.temperatura_C)
    same_f = same_r = 0
    for _ in range(N):
        h = float(np.clip(r.humedad_suelo_pct + rng.uniform(-3, 3), 0, 100))
        t = float(np.clip(r.temperatura_C + rng.uniform(-1.5, 1.5), 10, 35))
        same_f += categorizar(calcular_tiempo_riego(h, t)) == base_f
        same_r += criterio_referencia(h, t) == base_r
    est_f.append(same_f / N); est_r.append(same_r / N)
print(f"\nEstabilidad de la categoría ante perturbación (±3 % humedad, ±1.5 °C), 50 réplicas por caso:")
print(f"  Sistema difuso : {np.mean(est_f)*100:.1f} %")
print(f"  Criterio umbral: {np.mean(est_r)*100:.1f} %")
# variación media de minutos del sistema difuso
dif = []
for _, r in ev.iterrows():
    b = calcular_tiempo_riego(r.humedad_suelo_pct, r.temperatura_C)
    for _ in range(N):
        h = float(np.clip(r.humedad_suelo_pct + rng.uniform(-3, 3), 0, 100))
        t = float(np.clip(r.temperatura_C + rng.uniform(-1.5, 1.5), 10, 35))
        dif.append(abs(calcular_tiempo_riego(h, t) - b))
print(f"  Variación absoluta media del tiempo de riego: {np.mean(dif):.2f} min (máx {np.max(dif):.2f})")

# (f) Activación de reglas para el ejemplo (40 %, 28 °C) ---------------------
from skfuzzy import control as ctrl
h0, t0_ = 40.0, 28.0
mu_h = {e: float(np.interp(h0, humedad_suelo.universe, humedad_suelo[e].mf)) for e in humedad_suelo.terms}
mu_t = {e: float(np.interp(t0_, temperatura.universe, temperatura[e].mf)) for e in temperatura.terms}
reglas = [("seco","baja","moderado"),("seco","media","prolongado"),("seco","alta","prolongado"),
          ("humedo","baja","corto"),("humedo","media","moderado"),("humedo","alta","moderado"),
          ("saturado","baja","corto"),("saturado","media","corto"),("saturado","alta","corto")]
print("\nActivación de reglas (40 %, 28 °C):")
for i, (a, b, c) in enumerate(reglas, 1):
    w = min(mu_h[a], mu_t[b])
    if w > 0:
        print(f"  R{i}: {a}/{b} -> {c}: min({mu_h[a]:.2f},{mu_t[b]:.2f}) = {w:.2f}")
print("Salida:", round(calcular_tiempo_riego(h0, t0_), 1), "min")
