import pandas as pd
from fuzzy_riego import calcular_tiempo_riego, categorizar

df = pd.read_csv("datos/dataset_trujillo_riego.csv")
df["tiempo_riego_min"] = df.apply(
    lambda r: round(calcular_tiempo_riego(r["humedad_suelo_pct"], r["temperatura_C"]), 1), axis=1)
df["categoria_riego"] = df["tiempo_riego_min"].apply(categorizar)
df.to_csv("datos/dataset_trujillo_riego_resultados.csv", index=False)
print(df.head(12).to_string(index=False))
print("\nDistribución de categorías de riego recomendadas:")
print(df["categoria_riego"].value_counts())
