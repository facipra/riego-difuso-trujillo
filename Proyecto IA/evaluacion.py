"""
Evaluación del sistema difuso (objetivo específico 4): se contrasta la
recomendación del sistema frente a un criterio de referencia (no difuso) basado en
umbrales agronómicos clásicos reportados en la literatura (p. ej. Singh et al.,
2022; Bin et al., 2023): humedad < 30% = suelo seco (riego largo si además hace
calor), 30-70% = nivel adecuado (riego corto/moderado), > 70% = suelo saturado
(riego corto), modulado por la temperatura como proxy de evapotranspiración.
Se construye un conjunto de 18 casos de prueba que cubren sistemáticamente el
espacio de entrada (3 niveles de humedad x 3 de temperatura x 2 repeticiones),
se obtiene la categoría del sistema difuso y se compara contra la etiqueta de
referencia mediante una matriz de confusión y métricas estándar.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from fuzzy_riego import calcular_tiempo_riego, categorizar

def criterio_referencia(humedad, temp):
    """Umbral clásico (no difuso) usado como referencia de validación."""
    if humedad < 30:
        return "prolongado" if temp >= 24 else "moderado"
    elif humedad < 70:
        if temp >= 28:
            return "moderado"
        elif temp < 16:
            return "corto"
        else:
            return "moderado"
    else:
        return "corto"

np.random.seed(7)
niveles_h = {"seco": (10, 25), "humedo": (45, 60), "saturado": (80, 95)}
niveles_t = {"baja": (12, 16), "media": (20, 26), "alta": (29, 34)}

casos = []
for h_lbl, h_rng in niveles_h.items():
    for t_lbl, t_rng in niveles_t.items():
        for rep in range(2):
            h = np.random.uniform(*h_rng)
            t = np.random.uniform(*t_rng)
            casos.append({"humedad_suelo_pct": round(h,1), "temperatura_C": round(t,1),
                          "nivel_h": h_lbl, "nivel_t": t_lbl})

df = pd.DataFrame(casos)
df["tiempo_riego_min"] = df.apply(lambda r: round(calcular_tiempo_riego(r.humedad_suelo_pct, r.temperatura_C),1), axis=1)
df["categoria_sistema"] = df["tiempo_riego_min"].apply(categorizar)
df["categoria_referencia"] = df.apply(lambda r: criterio_referencia(r.humedad_suelo_pct, r.temperatura_C), axis=1)

df.to_csv("datos/evaluacion_casos_prueba.csv", index=False)
print(df.to_string(index=False))

etiquetas = ["corto", "moderado", "prolongado"]
y_true = df["categoria_referencia"]
y_pred = df["categoria_sistema"]

acc = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred, labels=etiquetas)

print(f"\nExactitud (accuracy): {acc:.3f}")
print("\nMatriz de confusión (filas=criterio de referencia, columnas=sistema difuso):")
print(pd.DataFrame(cm, index=etiquetas, columns=etiquetas))
print("\nReporte de clasificación:")
print(classification_report(y_true, y_pred, labels=etiquetas, zero_division=0))

# Figura: matriz de confusión
fig, ax = plt.subplots(figsize=(4.5,4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(etiquetas))); ax.set_xticklabels(etiquetas, rotation=20)
ax.set_yticks(range(len(etiquetas))); ax.set_yticklabels(etiquetas)
ax.set_xlabel("Predicción del sistema difuso")
ax.set_ylabel("Criterio de referencia (umbrales)")
for i in range(len(etiquetas)):
    for j in range(len(etiquetas)):
        ax.text(j, i, cm[i,j], ha="center", va="center",
                 color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=12)
ax.set_title(f"Matriz de confusión (exactitud = {acc:.2f})", fontsize=10)
plt.tight_layout()
plt.savefig("figuras/matriz_confusion.png", dpi=200)
print("\nFigura de matriz de confusión guardada.")
