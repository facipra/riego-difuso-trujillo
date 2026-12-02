"""
Aplicación web (Streamlit) del sistema de inferencia difusa para la
recomendación del tiempo de riego agrícola en Trujillo.
Ejecución local:  streamlit run app.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from fuzzy_riego import (humedad_suelo, temperatura, tiempo_riego,
                         calcular_tiempo_riego, categorizar)

st.set_page_config(page_title="Riego difuso - Trujillo", page_icon="💧", layout="centered")

st.title("💧 Recomendación de riego con lógica difusa")
st.caption("Sistema de inferencia difusa tipo Mamdani · Costa de Trujillo, La Libertad · 2026")

st.markdown(
    "Ingrese la **humedad del suelo** y la **temperatura ambiental**. "
    "El sistema aplica 9 reglas difusas y recomienda el **tiempo de riego** en minutos."
)

col1, col2 = st.columns(2)
with col1:
    h = st.slider("Humedad del suelo (%)", 0.0, 100.0, 40.0, 0.5)
with col2:
    t = st.slider("Temperatura ambiental (°C)", 10.0, 35.0, 28.0, 0.1)

minutos = calcular_tiempo_riego(h, t)
categoria = categorizar(minutos)

c1, c2 = st.columns(2)
c1.metric("Tiempo de riego recomendado", f"{minutos:.1f} min")
c2.metric("Categoría", categoria.capitalize())

if categoria == "corto":
    st.success("Riego corto: el suelo tiene agua suficiente para las condiciones actuales.")
elif categoria == "moderado":
    st.info("Riego moderado: humedad intermedia o poca demanda por temperatura.")
else:
    st.warning("Riego prolongado: suelo seco y/o alta demanda por temperatura.")

# ---- Grados de pertenencia de las entradas (explicabilidad) ----
st.subheader("¿Cómo razonó el sistema?")
grados_h = {e: float(np.interp(h, humedad_suelo.universe, humedad_suelo[e].mf))
            for e in humedad_suelo.terms}
grados_t = {e: float(np.interp(t, temperatura.universe, temperatura[e].mf))
            for e in temperatura.terms}

g1, g2 = st.columns(2)
with g1:
    st.markdown("**Humedad del suelo**")
    for e, g in grados_h.items():
        st.progress(min(max(g, 0.0), 1.0), text=f"{e}: {g:.2f}")
with g2:
    st.markdown("**Temperatura**")
    for e, g in grados_t.items():
        st.progress(min(max(g, 0.0), 1.0), text=f"{e}: {g:.2f}")

# ---- Gráfico de las funciones de pertenencia con la entrada marcada ----
fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
for ax, var, valor, titulo in [(axs[0], humedad_suelo, h, "Humedad (%)"),
                               (axs[1], temperatura, t, "Temperatura (°C)")]:
    for e in var.terms:
        ax.plot(var.universe, var[e].mf, label=e, linewidth=1.8)
    ax.axvline(valor, color="k", linestyle="--", linewidth=1)
    ax.set_title(titulo, fontsize=10)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
plt.tight_layout()
st.pyplot(fig)

with st.expander("Base de reglas del sistema"):
    st.table({
        "Humedad": ["seco", "seco", "seco", "húmedo", "húmedo", "húmedo",
                    "saturado", "saturado", "saturado"],
        "Temperatura": ["baja", "media", "alta"] * 3,
        "Tiempo de riego": ["moderado", "prolongado", "prolongado",
                            "corto", "moderado", "moderado",
                            "corto", "corto", "corto"],
    })

st.caption("Prototipo académico. UNT · Escuela de Ingeniería Informática · Inteligencia Artificial.")
