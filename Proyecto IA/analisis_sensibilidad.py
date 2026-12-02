"""
Sensibilidad del sistema (objetivo específico 4):
 (a) exactitud según el método de defuzzificación;
 (b) exactitud al desplazar los límites de las funciones de pertenencia.
La referencia y los 18 casos de prueba son los mismos de evaluacion.py.
"""
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from fuzzy_riego import categorizar

ev = pd.read_csv("datos/evaluacion_casos_prueba.csv")

def construir(dh=0.0, dt=0.0, metodo="centroid"):
    h = ctrl.Antecedent(np.arange(0, 100.01, 0.5), "h")
    t = ctrl.Antecedent(np.arange(10, 35.01, 0.1), "t")
    r = ctrl.Consequent(np.arange(0, 60.01, 0.5), "r", defuzzify_method=metodo)
    h["seco"] = fuzz.trapmf(h.universe, [0, 0, 30 + dh, 50 + dh])
    h["humedo"] = fuzz.trapmf(h.universe, [30 + dh, 50 + dh, 70 + dh, 90 + dh])
    h["saturado"] = fuzz.trapmf(h.universe, [70 + dh, 90 + dh, 100, 100])
    t["baja"] = fuzz.trapmf(t.universe, [10, 10, 15 + dt, 20 + dt])
    t["media"] = fuzz.trapmf(t.universe, [15 + dt, 20 + dt, 25 + dt, 30 + dt])
    t["alta"] = fuzz.trapmf(t.universe, [25 + dt, 30 + dt, 35, 35])
    r["corto"] = fuzz.trapmf(r.universe, [0, 0, 10, 20])
    r["moderado"] = fuzz.trapmf(r.universe, [15, 25, 35, 45])
    r["prolongado"] = fuzz.trapmf(r.universe, [35, 45, 60, 60])
    R = ctrl.Rule
    reglas = [R(h["seco"] & t["baja"], r["moderado"]), R(h["seco"] & t["media"], r["prolongado"]),
              R(h["seco"] & t["alta"], r["prolongado"]), R(h["humedo"] & t["baja"], r["corto"]),
              R(h["humedo"] & t["media"], r["moderado"]), R(h["humedo"] & t["alta"], r["moderado"]),
              R(h["saturado"] & t["baja"], r["corto"]), R(h["saturado"] & t["media"], r["corto"]),
              R(h["saturado"] & t["alta"], r["corto"])]
    cs = ctrl.ControlSystem(reglas)
    def f(hv, tv):
        s = ctrl.ControlSystemSimulation(cs)
        s.input["h"] = float(np.clip(hv, 0, 100)); s.input["t"] = float(np.clip(tv, 10, 35))
        s.compute()
        return float(s.output["r"])
    return f

def evaluar(f):
    mins = [f(a, b) for a, b in zip(ev.humedad_suelo_pct, ev.temperatura_C)]
    pred = [categorizar(m) for m in mins]
    acc = np.mean([p == q for p, q in zip(pred, ev.categoria_referencia)])
    return acc, np.array(mins)

print("(a) Método de defuzzificación")
base_acc, base_min = evaluar(construir())
for m in ["centroid", "bisector", "mom", "som", "lom"]:
    acc, mins = evaluar(construir(metodo=m))
    print(f"  {m:9s} exactitud={acc*100:5.1f} %  diferencia media vs centroide={np.mean(np.abs(mins-base_min)):5.2f} min")

print("(b) Desplazamiento de límites")
for dh in [-5, 0, 5]:
    for dt in [-2, 0, 2]:
        acc, _ = evaluar(construir(dh=dh, dt=dt))
        print(f"  dh={dh:+d} dt={dt:+d}: exactitud={acc*100:5.1f} %")
