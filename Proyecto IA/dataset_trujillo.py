"""
Construcción del dataset (objetivo específico 1).

Fuente de clima: normales climatológicas mensuales de la estación TRUJILLO
(OMM 84501; 8.08 S, 79.10 O; 26 m s.n.m.) publicadas por el Tokyo Climate Center
(JMA): temperatura media (°C) y precipitación (mm) por mes.

La humedad del suelo NO se mide (no hay red pública de sensores para Trujillo):
se estima con un balance hídrico diario simplificado de un suelo bajo riego:
  - agotamiento diario  d(T) = 9 * (1 + 0.08 * (T - 20))  [% de capacidad / día]
  - la lluvia (muy escasa) repone  4 % por mm
  - se riega cuando el nivel baja a <= 30 %, llevándolo a 85 %
Los parámetros son supuestos de simulación sin calibración de campo.
Cada registro es el estado (temperatura del día, humedad de suelo) en un día
elegido al azar de cada mes, en 5 años simulados (12 x 5 = 60 registros).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

MESES = ["Enero","Febrero","Marzo","Abril","Mayo","Junio",
         "Julio","Agosto","Septiembre","Octubre","Noviembre","Diciembre"]
DIAS = [31,28,31,30,31,30,31,31,30,31,30,31]
T_NORMAL = [21.9,22.7,22.7,20.8,19.7,19.0,18.2,17.8,17.7,17.9,18.9,20.2]
P_NORMAL = [0.9,3.8,6.4,2.0,0.2,0.1,0.3,0.0,0.6,0.1,0.6,1.7]

N_ANIOS = 5
registros = []
for anio in range(1, N_ANIOS + 1):
    theta = 70.0                              # humedad de suelo inicial (%)
    for m, mes in enumerate(MESES):
        # lluvia mensual del año simulado (variación interanual +/-40 %)
        p_mes = max(0.0, P_NORMAL[m] * (1 + rng.uniform(-0.4, 0.4)))
        dia_muestra = int(rng.integers(0, DIAS[m]))
        for d in range(DIAS[m]):
            t = float(np.clip(T_NORMAL[m] + rng.normal(0, 1.2), 14, 30))
            lluvia_dia = p_mes / DIAS[m]
            theta += 4.0 * lluvia_dia
            theta -= 9.0 * (1 + 0.08 * (t - 20))
            if theta <= 30:
                theta = 85.0                  # evento de riego
            theta = float(np.clip(theta, 5, 100))
            if d == dia_muestra:
                registros.append({
                    "anio_sim": anio, "mes": mes, "dia": d + 1,
                    "temperatura_C": round(t, 1),
                    "precipitacion_mes_mm": round(p_mes, 1),
                    "humedad_suelo_pct": round(theta, 1),
                })

df = pd.DataFrame(registros)
df.to_csv("datos/dataset_trujillo_riego.csv", index=False)
print(df.head(12).to_string(index=False))
print("\nTotal de registros:", len(df))
print(df[["temperatura_C","precipitacion_mes_mm","humedad_suelo_pct"]].describe().round(1))
