# Sistema de inferencia difusa para el riego agrícola en Trujillo

Proyecto del curso de Inteligencia Artificial (UNT). Recomienda el tiempo de riego (min)
a partir de la humedad del suelo (%) y la temperatura (°C) con un sistema Mamdani.

## Contenido
- `app.py` – aplicación web (Streamlit)
- `fuzzy_riego.py` – sistema difuso (scikit-fuzzy)
- `dataset_trujillo.py`, `aplicar_sistema.py`, `evaluacion.py`,
  `analisis_adicional.py`, `analisis_sensibilidad.py`, `analisis_final.py`,
  `graficar_pertenencia.py`, `superficie.py` – generación de datos, evaluación y figuras
- `datos/` – datasets y casos de prueba (CSV)
- `figuras/` – imágenes usadas en el informe
- `informe_riego_difuso.tex` + `IEEEtran.cls` – informe en LaTeX (formato IEEE)
- `requirements.txt` – dependencias de la app; `requirements-analisis.txt` – para los análisis

## Ejecutar la app en local
    pip install -r requirements.txt
    streamlit run app.py

## Reproducir los resultados del informe
    pip install -r requirements.txt -r requirements-analisis.txt
    python dataset_trujillo.py
    python aplicar_sistema.py
    python evaluacion.py            # exactitud 0.889 (18 casos)
    python analisis_adicional.py
    python analisis_sensibilidad.py
    python analisis_final.py        # evaluación ampliada: exactitud 0.687 (1000 casos)

## Desplegar en la nube (Streamlit Community Cloud)
1. Crear un repositorio en GitHub (p. ej. `riego-difuso-trujillo`) y subir esta carpeta
   (`app.py`, `fuzzy_riego.py` y `requirements.txt` deben estar en la raíz).
2. Entrar a https://share.streamlit.io con la cuenta de GitHub → **Create app**.
3. Elegir el repositorio, la rama (`main`) y el archivo principal `app.py` → **Deploy**.
4. Copiar la URL pública (termina en `.streamlit.app`) y abrirla para verificar que funciona.

## Actualizar el informe con los enlaces reales
En el preámbulo de `informe_riego_difuso.tex` hay tres macros en rojo:
`\urlrepo`, `\urldatos` y `\urlapp`. Reemplazar las direcciones de ejemplo por las reales y
quitar `\textcolor{red}{...}`. Opcional: reemplazar `figuras/app_interfaz.png` por una captura
de la app ya desplegada.

## Compilar el informe
    pdflatex informe_riego_difuso.tex   (dos veces)
