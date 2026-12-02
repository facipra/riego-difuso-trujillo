import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fuzzy_riego import humedad_suelo, temperatura, tiempo_riego

fig, axs = plt.subplots(3, 1, figsize=(7, 8.5))
for ax, var, titulo in zip(
    axs,
    [humedad_suelo, temperatura, tiempo_riego],
    ["Humedad del suelo (%)", "Temperatura ambiental (°C)", "Tiempo de riego (min)"]
):
    for etiqueta in var.terms:
        ax.plot(var.universe, var[etiqueta].mf, linewidth=2, label=etiqueta)
    ax.set_title(titulo, fontsize=11)
    ax.set_ylabel("Grado de pertenencia")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figuras/funciones_pertenencia.png", dpi=200)
print("Figura de funciones de pertenencia guardada.")
