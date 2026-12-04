# MicroScan AI — v0.1

Prototipo local educativo de análisis de imágenes microscópicas. La primera versión implementa una **línea base clásica de visión por computadora**, no un modelo de IA entrenado. No se requiere un microscopio físico. Los datos sintéticos están etiquetados como tales.

## Windows / Visual Studio Code

1. Instala Python 3.11 o 3.12 (https://www.python.org/downloads/) si no lo tienes. Marca la opción Add Python to PATH.
2. Extrae el ZIP y abre la carpeta `MicroScan-AI` en Visual Studio Code (Archivo > Abrir carpeta).
3. En Terminal > Nueva terminal, ejecuta uno por uno:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe backend/server.py
```

Si `py` no existe, usa `python` en el primer comando. No hace falta activar el entorno virtual ni cambiar la política de PowerShell. La instalación requiere internet; después el servidor trabaja localmente.

4. Abre http://127.0.0.1:8000 en el navegador. Para detener el servidor, pulsa Ctrl+C.
5. Pulsa **Usar ejemplo sintético**, luego **Ejecutar análisis**. El ejemplo tiene 35 discos separados. El resultado esperado con los valores predeterminados es 35 regiones. Exporta las mediciones como CSV.

## Estructura

- `backend/analysis.py`: filtrado gaussiano, umbral Otsu/manual, componentes conectados, mediciones, contornos.
- `backend/server.py`: servidor HTTP local y API JSON.
- `frontend/`: HTML, CSS y JavaScript sin dependencias externas.
- `tests/test_analysis.py`: pruebas automatizadas de la línea base.

## Ejecutar pruebas

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Alcance y límites

- Se admiten PNG, JPG y TIFF que OpenCV pueda decodificar; TIFF multipágina no soportado (solo primera imagen). Se procesa en 8 bits, por lo que se pierde precisión en imágenes de mayor profundidad. Máximo 12 MB y 16 MP.
- El número de regiones conectadas no equivale siempre al número de partículas: los objetos en contacto pueden fusionarse. Se señalan regiones que tocan el borde.
- El diámetro equivalente corresponde al diámetro de un círculo de igual área, no a una medida directa del diámetro máximo. Para unidades físicas se debe introducir la calibración real en nm/píxel; de lo contrario solo se reportan píxeles. Recortar anotaciones/barras de escala antes de analizar.
- Sin almacenamiento permanente, entrenamiento de IA, cuentas, simulador ni asistente generativo. No se envían datos a servicios externos. El servidor solo escucha en localhost y no está diseñado para despliegue público.
- Las imágenes sintéticas no validan desempeño científico sobre imágenes reales. Próximo paso: seleccionar datos públicos con máscaras anotadas, revisar licencia y separar entrenamiento/validación/prueba por imagen de origen. Comparar IoU, Dice y error de conteo contra esta línea base.
- Antes de reutilizar código en una hackathon, comprobar las reglas sobre trabajo previo, licencias y fechas. Este prototipo es de preparación.

## V0.2 — Validación científica

Descarga `stage1_train.zip` desde https://bbbc.broadinstitute.org/BBBC038 y extrae el ZIP en `datasets/stage1_train`. Desde la carpeta del proyecto:

```powershell
.\.venv\Scripts\python.exe scripts/import_bbbc.py datasets/stage1_train --limit 20
.\.venv\Scripts\python.exe backend/server.py
```

Abre http://127.0.0.1:8000. Elige `datasets/bbbc038/<id>/image.png`, después `mask.png` como referencia. El conteo anotado se encuentra en `manifest.csv`. Ejecuta el análisis. IoU, Dice, precisión y sensibilidad son métricas de píxeles; no prueban detección individual de partículas. El error de conteo compara regiones conectadas con el conteo de anotaciones, que pueden representar objetos en contacto. No ajustes parámetros usando un conjunto reservado para prueba final.

Datos: BBBC038v1, Broad Bioimage Benchmark Collection, Caicedo et al., Nature Methods (2019), https://doi.org/10.1038/s41592-019-0612-7, CC0. El ZIP del proyecto no contiene imágenes reales; el importador requiere la descarga por el usuario. Para partículas de micro/nanoplásticos, explorar MiNa, https://doi.org/10.5281/zenodo.23627019 (CC BY 4.0); la conversión COCO/YOLO todavía no está implementada. El dataset TiO2 de Zenodo 4563942 tiene licencia CC BY-NC-ND 4.0, por lo que deben revisarse permisos antes de compartir derivados.

Pruebas: `python -m unittest discover -s tests`. Prototipo de preparación; confirmar reglas de trabajo previo de la hackathon. Sin modelo neuronal entrenado.

## v0.3 — Entrenamiento U-Net (experimental)
Instala `requirements-ai.txt` en el entorno virtual. Importa BBBC038 con `scripts/import_bbbc.py datasets/stage1_train --limit 100`. El importador genera manifest.csv; el entrenamiento usa exclusivamente ese manifiesto. Ejecuta `python scripts/train_unet.py --epochs 10 --batch 4`. En Windows usa `.\.venv\Scripts\python.exe` en lugar de python si es necesario.

Se separan imágenes por identificador en entrenamiento (aprox. 70%), validación (15%) y prueba (15%). Los pesos se eligen por menor pérdida en validación. Se calcula IoU y Dice promedio por imagen en la prueba reservada, comparando con Otsu de objetos claros, con área mínima de 25 px² en ambos métodos. La comparación es preliminar: un Otsu optimizado por polaridad o un método de instancias puede dar resultados distintos. Para evaluación científica final se necesitan particiones por muestra/experimento si hay imágenes relacionadas, más datos y una prueba independiente.

El modelo utiliza imágenes en grises redimensionadas a 128×128 (puede deformar objetos y perder estructuras pequeñas), máscara semántica binaria y umbral de probabilidad 0.5. No distingue instancias en contacto, no estima incertidumbre calibrada y no está validado para nanoplásticos ni diagnóstico. Los píxeles de la máscara se restauran al tamaño original antes de medir. No hay pesos incluidos. Tras el entrenamiento, selecciona U-Net en la interfaz; si no hay pesos, se muestra un error claro. `models/unet.metrics.json` registra particiones, pérdidas y métricas de prueba.

Para conservar una prueba independiente, no ajustes parámetros usando las imágenes de prueba. Si importas más datos y repites el entrenamiento, conserva una prueba externa no utilizada. Solo usa pesos que hayas generado o verificado. El proyecto sigue siendo un prototipo de preparación para la hackathon; confirma sus reglas de trabajo previo.

## v0.4 — MicroScan Research Agent
Asistente local de reglas transparentes: interpreta mediciones, señala límites, lee métricas del informe real y exporta notas bilingües. No usa un LLM, API externa ni estima incertidumbre calibrada. Conserva el modelo y los datos existentes al actualizar. Detén el servidor y copia los archivos del parche a la raíz del proyecto, aceptando reemplazar los archivos de código; no incluye datasets, models ni .venv. Reinicia con `python backend/server.py`. Ejecuta `python -m unittest discover -s tests` para las pruebas. No ajustes hiperparámetros mirando el conjunto de prueba: utiliza validación y reserva otro conjunto final independiente.

## v0.5 — Microscopio virtual

Abre `/virtual` desde el menú principal. El catálogo usa `datasets/bbbc038/manifest.csv` y etiqueta los grupos según `models/unet.metrics.json`, si existe. También ofrece una muestra sintética. Selecciona una muestra de validación, un método y una estrategia; pulsa Iniciar. El mapa de 4 × 4 usa una vista previa de hasta 64 píxeles por lado largo y ordena regiones por desviación estándar de intensidad. Escanea manualmente o con Siguiente; exporta CSV. La estrategia secuencial permite comparar con prioridad visual. Los ajustes se aplican al reiniciar el experimento. El historial se mantiene en memoria del navegador. La segmentación local U-Net usa el modelo existente, pero su rendimiento sobre recortes no está validado. El conteo de regiones conectadas por recorte no equivale al conteo global. El sistema simula exploración de archivos existentes: no controla microscopios, no simula física instrumental ni demuestra ahorro de adquisiciones reales. No ajustar estrategias usando el conjunto de prueba. Para comprobar beneficios, definir métricas y comparar estrategias con un presupuesto idéntico de regiones en datos de validación antes de una evaluación independiente.

## V0.6 — IA avanzada
Conserva `models/unet.pth` y `models/unet.metrics.json`. Importa hasta 300 pares con `python scripts/import_bbbc.py datasets/stage1_train --limit 300`. Después ejecuta `python scripts/train_advanced.py --epochs 30 --batch 4`. El nuevo entrenamiento usa la misma arquitectura compacta a 256 px, aumento de datos y AdamW; reserva imágenes nuevas para prueba y excluye el antiguo test. No modifica el modelo anterior. No ajustes parámetros usando las métricas de prueba. Los splits son por imagen, no por experimento de origen. Abre `/advanced` para comparar los tres métodos y visualizar la entropía predictiva. La entropía no es una estimación calibrada del error. El sistema solo está destinado a investigación experimental de núcleos BBBC038, no a uso clínico.

## V0.7 — Autonomous Microscopy
Instala la actualización en la raíz existente; no incluye datos ni pesos. Requiere completar el entrenamiento avanzado v0.6. Abre `/autonomous` y selecciona una muestra de validación y un presupuesto de 1–16 regiones. Las cuatro estrategias se fijan antes de consultar la máscara de referencia: secuencial, aleatoria con semilla 42, desviación de intensidad y entropía media de U-Net sobre la vista previa de hasta 64 px. La imagen original solo se usa para representar los recortes adquiridos; las máscaras solo puntúan la fracción de píxeles anotados capturados. No se evalúa segmentación de recortes ni control físico, ni se garantiza que la entropía sea superior. El mismo número de regiones tiene área ligeramente diferente por redondeo de límites; se informa el área exacta. Las muestras vacías tienen captura no aplicable. Para evaluación exploratoria por lote: `python scripts/evaluate_autonomous.py --budget 8 --limit 20`. Exporta JSON y CSV bajo reports/. El conjunto de validación se utiliza para explorar y definir una estrategia; reservar una prueba independiente para afirmaciones finales. No se controla DTMicroscope ni hardware real.

## v0.8 — Scientific Research

Desde la raíz y con el entorno virtual activo, ejecuta `python scripts/sync_research.py` y luego `python backend/server.py`. Abre `/research`. SQLite crea `research_data/experiments.sqlite3` al registrar o consultar datos. No requiere dependencias nuevas. Importa informes `models/*.metrics.json` y `reports/*.json` de formato compatible; repetir la sincronización no duplica informes iguales. El escaneo autónomo individual se registra automáticamente (sin imágenes). Los entrenamientos y evaluaciones por lote se importan con el botón de sincronización o el script. Exporta CSV o el JSON de cada registro. La fecha es de registro, no de ejecución. SHA-256 corresponde al JSON canónico, no certifica pesos ni procedencia experimental. Los resultados de diferentes particiones no deben compararse directamente. Los informes anteriores no acreditan el hash de los pesos utilizados. Conserva los archivos y las particiones originales; no reentrenes sobre el conjunto de prueba. No se incluyen datos, pesos ni resultados ficticios en este parche.

## v0.9 — Scientific Validation

Freeze the original and advanced models and all training reports before running the final evaluation. Import the full BBBC038 archive into a separate directory, leaving the training manifest unchanged:

```powershell
python scripts/import_bbbc.py datasets/stage1_train --limit 670 --output datasets/bbbc038_final
python scripts/validate_final.py
```

The final script selects exactly 60 IDs absent from every recorded training, validation and test split in `models/*.metrics.json`, using seed 2026. It evaluates the two frozen networks and bright-object Otsu on identical full-resolution images and binary union masks, with a 25-pixel minimum component area. It also compares four simulated acquisition orders with eight of sixteen regions and a low-resolution preview. CPU timing includes inference/thresholding and common postprocessing. Paired 95% percentile bootstrap intervals are exploratory (2,000 resamples, no multiple-comparison correction, image-level independence assumption). Image-level splits do not guarantee independence across biological experiments; prior unrecorded experiments or overwritten reports cannot be excluded. Do not use this final holdout to tune models. No physical acquisition performance is measured. The report hashes current weights and prior reports, not historical training provenance.

Open `reports/final_validation/report.html` in your browser. JSON includes individual segmentation results, configuration and hashes; CSV includes per-image segmentation and all acquisition steps. The output folder is protected from accidental overwrite. It is a standalone report, not yet imported by the SQLite registry. No final scientific results are included in the code patch.

### Repository preparation

The `.gitignore` excludes datasets, models, local databases, environment files and generated reports by default. Review `git status --short` and `git diff --cached --stat` before committing. If any large or private files were already tracked, ignoring them is not sufficient to remove them. Decide licensing with your team before publishing source code; verify dataset terms and hackathon rules concerning pre-event work. Publish only reviewed, shareable research artifacts separately with clear provenance and limitations. Server remains localhost-only; do not expose it directly to the internet.

## v1.0 — Local release candidate

Run `python -m unittest discover -s tests`, then `python backend/server.py`. Open `http://127.0.0.1:8000/project`. The project center checks local file presence, reads compatible final evaluation summaries and links the English report when available. File presence and schema checks do not certify validity, provenance or training success. The ES/EN switch translates shared navigation and project center only; existing analysis tools retain Spanish labels. The agent is rule-based and acquisition is archived-image replay. The server is bound to localhost; it is not a hardened public service. A hosted multi-user version requires authentication, upload/resource limits, access isolation, HTTPS and deployment review.

### Publish a reviewed repository

Preserve your current datasets, reports, models and SQLite database locally. The cumulative patch contains source code only. Check and merge `.gitignore` if customized. Run the tests and `python -m pip freeze > requirements-lock-local.txt` if you need to record your exact local environment (review before publishing). A GitHub Actions workflow runs tests on Linux with CPU PyTorch; it has not run on GitHub yet. Before publishing, obtain team approval for licensing and confirm hackathon pre-event rules. Create an empty repository without an initial README, then in PowerShell:

```powershell
git init
git branch -M main
git add .
git diff --cached --stat
git status --short
git commit -m "Prepare MicroScan AI v1.0 research prototype"
# Replace USER with your GitHub account; only add origin if none exists.
git remote add origin https://github.com/USER/MicroScan-AI.git
git push -u origin main
```

If a repository already exists, inspect `git remote -v` and keep its correct remote. Do not force push. If previously tracked private files or weights are present, stop and review the history before publishing. The code patch does not create a remote repository or deploy a website.

## v1.1 — Private cloud demo
See [deployment guide / guía de despliegue](deploy/README.md) for local Docker Desktop testing and private HTTPS deployment on a VPS. Models, datasets and reports are mounted separately; no secrets or scientific files are baked into the container. Do not expose the Python server directly to the Internet.
