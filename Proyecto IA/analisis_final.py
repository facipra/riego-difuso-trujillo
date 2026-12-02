"""
Análisis complementarios para el capítulo de Resultados:
 (a) simulación diaria de un año (coincide con el balance hídrico del dataset),
 (b) figura del proceso de inferencia para el caso 40 % / 28 °C,
 (c) rendimiento (tiempos de inferencia),
 (d) evaluación ampliada con 1000 casos aleatorios.
"""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
from fuzzy_riego import (calcular_tiempo_riego, categorizar, tiempo_riego,
                         humedad_suelo, temperatura)
from evaluacion import criterio_referencia  # noqa

# (a) Simulación diaria de un año ------------------------------------------------
rng = np.random.default_rng(7)
DIAS = [31,28,31,30,31,30,31,31,30,31,30,31]
T_N = [21.9,22.7,22.7,20.8,19.7,19.0,18.2,17.8,17.7,17.9,18.9,20.2]
P_N = [0.9,3.8,6.4,2.0,0.2,0.1,0.3,0.0,0.6,0.1,0.6,1.7]
theta, T, TH, MIN, EVT = 70.0, [], [], [], []
dia = 0
for m in range(12):
    for d in range(DIAS[m]):
        t = float(np.clip(T_N[m] + rng.normal(0, 1.2), 14, 30))
        theta += 4.0 * P_N[m] / DIAS[m]
        theta -= 9.0 * (1 + 0.08 * (t - 20))
        riego = theta <= 30
        if riego: theta = 85.0
        theta = float(np.clip(theta, 5, 100))
        T.append(t); TH.append(theta); MIN.append(calcular_tiempo_riego(theta, t)); EVT.append(riego)
        dia += 1
T, TH, MIN, EVT = map(np.array, (T, TH, MIN, EVT))
r = np.corrcoef(TH, MIN)[0, 1]
print(f"(a) días={len(T)}  eventos de riego (balance)={EVT.sum()}  r(humedad, min)={r:.3f}")
cats = pd.Series([categorizar(m) for m in MIN]).value_counts()
print(cats.to_dict(), " min medio:", MIN.mean().round(1))
x = np.arange(len(T))
fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.8), sharex=True)
axs[0].plot(x, T, color="#d94801", linewidth=0.8); axs[0].set_ylabel("Temp. (°C)")
axs[1].plot(x, TH, color="#08519c", linewidth=0.8); axs[1].set_ylabel("Humedad (%)")
axs[1].scatter(x[EVT], TH[EVT], s=10, color="k", zorder=3, label="riego simulado")
axs[1].legend(fontsize=7, loc="upper right")
axs[2].plot(x, MIN, color="#238b45", linewidth=0.8); axs[2].set_ylabel("Riego rec. (min)")
axs[2].set_xlabel("Día del año")
for a in axs: a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("figuras/simulacion_anual.png", dpi=200); plt.close()

# (b) Proceso de inferencia (40 %, 28 °C) -------------------------------------------
h0, t0 = 40.0, 28.0
mu_h = {e: float(np.interp(h0, humedad_suelo.universe, humedad_suelo[e].mf)) for e in humedad_suelo.terms}
mu_t = {e: float(np.interp(t0, temperatura.universe, temperatura[e].mf)) for e in temperatura.terms}
reglas = [("seco","baja","moderado"),("seco","media","prolongado"),("seco","alta","prolongado"),
          ("humedo","baja","corto"),("humedo","media","moderado"),("humedo","alta","moderado"),
          ("saturado","baja","corto"),("saturado","media","corto"),("saturado","alta","corto")]
y = tiempo_riego.universe
agg = np.zeros_like(y)
fig, ax = plt.subplots(figsize=(3.6, 2.6))
col = {"corto": "#41ab5d", "moderado": "#f0a500", "prolongado": "#cb181d"}
for a, b, c in reglas:
    w = min(mu_h[a], mu_t[b])
    if w > 0:
        clip = np.minimum(w, tiempo_riego[c].mf)
        agg = np.maximum(agg, clip)
        ax.plot(y, clip, linestyle="--", color=col[c], linewidth=1)
ax.fill_between(y, agg, color="#6baed6", alpha=0.45, label="Salida agregada")
cen = float(calcular_tiempo_riego(h0, t0))
ax.axvline(cen, color="k", linewidth=1.4, label=f"Centroide = {cen:.1f} min")
ax.set_xlabel("Tiempo de riego (min)"); ax.set_ylabel("Pertenencia")
ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=0.3); ax.set_ylim(0, 1.05)
plt.tight_layout(); plt.savefig("figuras/inferencia_ejemplo.png", dpi=200); plt.close()
print(f"(b) centroide {cen:.2f}")

# (c) Rendimiento ----------------------------------------------------------------
rg = np.random.default_rng(3)
Hs, Ts = rg.uniform(0, 100, 300), rg.uniform(10, 35, 300)
tt = []
for h, t_ in zip(Hs, Ts):
    t1 = time.perf_counter(); calcular_tiempo_riego(h, t_); tt.append((time.perf_counter() - t1) * 1000)
tt = np.array(tt)
print(f"(c) media={tt.mean():.2f} mediana={np.median(tt):.2f} p95={np.percentile(tt,95):.2f} max={tt.max():.2f} ms")
t1 = time.perf_counter()
for h, t_ in zip(Hs[:60], Ts[:60]): calcular_tiempo_riego(h, t_)
print(f"    lote de 60 registros: {(time.perf_counter()-t1)*1000:.0f} ms")

# (d) Evaluación ampliada -------------------------------------------------------
rg = np.random.default_rng(99)
N = 1000
Hr, Tr = rg.uniform(0, 100, N), rg.uniform(10, 35, N)
pred = [categorizar(calcular_tiempo_riego(h, t_)) for h, t_ in zip(Hr, Tr)]
ref = [criterio_referencia(h, t_) for h, t_ in zip(Hr, Tr)]
labs = ["corto", "moderado", "prolongado"]
cm = confusion_matrix(ref, pred, labels=labs)
print(f"(d) N={N} exactitud={accuracy_score(ref, pred):.3f}")
print(pd.DataFrame(cm, index=labs, columns=labs))
for i, l in enumerate(labs):
    p = cm[i, i] / max(cm[:, i].sum(), 1); rc = cm[i, i] / max(cm[i, :].sum(), 1)
    print(f"    {l}: precisión={p:.2f} exhaustividad={rc:.2f}")
