import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from fuzzy_riego import calcular_tiempo_riego

H = np.linspace(0, 100, 25)
T = np.linspace(10, 35, 25)
Hg, Tg = np.meshgrid(H, T)
Z = np.zeros_like(Hg)
for i in range(Hg.shape[0]):
    for j in range(Hg.shape[1]):
        Z[i, j] = calcular_tiempo_riego(Hg[i, j], Tg[i, j])

fig = plt.figure(figsize=(6.5, 5.2))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(Hg, Tg, Z, cmap="viridis", edgecolor="none")
ax.set_xlabel("Humedad de suelo (%)")
ax.set_ylabel("Temperatura (°C)")
ax.set_zlabel("Tiempo de riego (min)")
ax.set_title("Superficie de control del sistema difuso", fontsize=10)
fig.colorbar(surf, shrink=0.6, label="min")
plt.tight_layout()
plt.savefig("figuras/superficie_control.png", dpi=200)
print("Figura de superficie de control guardada.")
