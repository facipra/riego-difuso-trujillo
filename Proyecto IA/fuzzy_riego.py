"""
Sistema de inferencia difusa (Mamdani) para la recomendación del tiempo de riego
agrícola a partir de la humedad del suelo y la temperatura ambiental.
Implementado con scikit-fuzzy (scikit-fuzzy==0.5.0, numpy, matplotlib).
"""
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ---------------------------------------------------------------------------
# 1. Universos de discurso
# ---------------------------------------------------------------------------
humedad_suelo = ctrl.Antecedent(np.arange(0, 100.01, 0.5), 'humedad_suelo')   # %
temperatura   = ctrl.Antecedent(np.arange(10, 35.01, 0.1), 'temperatura')     # °C
tiempo_riego  = ctrl.Consequent(np.arange(0, 60.01, 0.5), 'tiempo_riego')     # min

# ---------------------------------------------------------------------------
# 2. Funciones de pertenencia (trapezoidales)
# ---------------------------------------------------------------------------
humedad_suelo['seco']     = fuzz.trapmf(humedad_suelo.universe, [0, 0, 30, 50])
humedad_suelo['humedo']   = fuzz.trapmf(humedad_suelo.universe, [30, 50, 70, 90])
humedad_suelo['saturado'] = fuzz.trapmf(humedad_suelo.universe, [70, 90, 100, 100])

temperatura['baja']  = fuzz.trapmf(temperatura.universe, [10, 10, 15, 20])
temperatura['media'] = fuzz.trapmf(temperatura.universe, [15, 20, 25, 30])
temperatura['alta']  = fuzz.trapmf(temperatura.universe, [25, 30, 35, 35])

tiempo_riego['corto']      = fuzz.trapmf(tiempo_riego.universe, [0, 0, 10, 20])
tiempo_riego['moderado']   = fuzz.trapmf(tiempo_riego.universe, [15, 25, 35, 45])
tiempo_riego['prolongado'] = fuzz.trapmf(tiempo_riego.universe, [35, 45, 60, 60])

# ---------------------------------------------------------------------------
# 3. Base de reglas (9 reglas, cobertura completa 3x3)
# ---------------------------------------------------------------------------
reglas = [
    ctrl.Rule(humedad_suelo['seco']     & temperatura['baja'],  tiempo_riego['moderado']),
    ctrl.Rule(humedad_suelo['seco']     & temperatura['media'], tiempo_riego['prolongado']),
    ctrl.Rule(humedad_suelo['seco']     & temperatura['alta'],  tiempo_riego['prolongado']),
    ctrl.Rule(humedad_suelo['humedo']   & temperatura['baja'],  tiempo_riego['corto']),
    ctrl.Rule(humedad_suelo['humedo']   & temperatura['media'], tiempo_riego['moderado']),
    ctrl.Rule(humedad_suelo['humedo']   & temperatura['alta'],  tiempo_riego['moderado']),
    ctrl.Rule(humedad_suelo['saturado'] & temperatura['baja'],  tiempo_riego['corto']),
    ctrl.Rule(humedad_suelo['saturado'] & temperatura['media'], tiempo_riego['corto']),
    ctrl.Rule(humedad_suelo['saturado'] & temperatura['alta'],  tiempo_riego['corto']),
]

sistema_ctrl = ctrl.ControlSystem(reglas)

def calcular_tiempo_riego(humedad_pct: float, temp_c: float) -> float:
    """Devuelve el tiempo de riego recomendado (minutos) por defuzzificación
    (método del centroide) para una humedad de suelo (%) y temperatura (°C) dadas."""
    sim = ctrl.ControlSystemSimulation(sistema_ctrl)
    sim.input['humedad_suelo'] = float(np.clip(humedad_pct, 0, 100))
    sim.input['temperatura']   = float(np.clip(temp_c, 10, 35))
    sim.compute()
    return float(sim.output['tiempo_riego'])

def categorizar(minutos: float) -> str:
    """Discretiza la salida numérica en una categoría lingüística, usada en la
    evaluación (comparación con el criterio de referencia / matriz de confusión)."""
    if minutos < 20:
        return "corto"
    elif minutos < 35:
        return "moderado"
    else:
        return "prolongado"

if __name__ == "__main__":
    casos = [(20, 30), (50, 20), (85, 17), (40, 28), (10, 33), (90, 22)]
    for h, t in casos:
        m = calcular_tiempo_riego(h, t)
        print(f"humedad={h:>5}%  temperatura={t:>5}C  ->  tiempo_riego={m:6.2f} min  ({categorizar(m)})")
