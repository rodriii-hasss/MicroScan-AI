# MicroScan AI — v3.0

**Plataforma experimental de análisis de imágenes microscópicas y adquisición simulada.**

Proyecto académico de visión por computadora e inteligencia artificial. Integra segmentación de núcleos, clasificación de recortes de eritrocitos, detección por recuadros y registro de experimentos. No controla un microscopio físico ni diagnostica pacientes.

Repositorio: https://github.com/rodriii-hasss/MicroScan-AI

## Inicio rápido (Windows + Docker Desktop)

1. Instalar Git y Docker Desktop con contenedores Linux.
2. Clonar el repositorio:

```powershell
git clone https://github.com/rodriii-hasss/MicroScan-AI.git
cd MicroScan-AI
```

3. Para habilitar los modelos entrenados y los experimentos con imágenes reales, obtener el paquete de recursos autorizado del responsable del proyecto. **No está incluido en GitHub.** Consultar el [manual de instalación](docs/INSTALACION.md) para extraerlo y verificarlo. Sin recursos, algunas funciones no estarán disponibles; la línea base sintética se puede explorar.
4. Iniciar Docker Desktop y ejecutar:

```powershell
New-Item -ItemType Directory -Force -Path models,datasets,reports | Out-Null
docker compose -f compose.yaml -f compose.local.yaml up --build -d
```

Abrir http://127.0.0.1:8000/ en el navegador. No es una URL pública. El primer build requiere Internet. Consultar [instalación y diagnóstico](docs/INSTALACION.md).

## Módulos

| Módulo | Ruta | Función |
|---|---|---|
| Laboratorio | `/` | Otsu/manual, regiones conectadas, mediciones y U-Net |
| Microscopio virtual | `/virtual` | Exploración simulada de imágenes por regiones 4 × 4 |
| IA avanzada | `/advanced` | Comparación de segmentación y entropía predictiva |
| Escaneo autónomo | `/autonomous` | Comparación de cuatro estrategias de adquisición simulada |
| Registro científico | `/research` | Registro SQLite, sincronización y exportación |
| Análisis biomédico | `/biomedical` | MalariaCNN y visualización Grad-CAM por célula |
| Campo experimental | `/biomedical-field` | Propuestas de eritrocitos OpenCV BBBC041 v2 y recortes manuales |
| Centro del proyecto | `/project` | Estado de recursos e informe final de validación |

Interfaz HTML/CSS/JavaScript con fondo animado v3. Backend Python, PyTorch, OpenCV, NumPy, Pillow y SQLite. El agente de interpretación es de reglas, no un LLM.

## Resultados experimentales

Resultados de las evaluaciones realizadas durante el desarrollo, no garantías de rendimiento en datos nuevos. Cada tarea tiene un conjunto y una métrica distintos.

| Experimento | Resultado | Evaluación |
|---|---|---|
| U-Net original | IoU 53.08%; Dice 66.92% | 60 imágenes BBBC038 reservadas |
| Otsu | IoU 65.45%; Dice 72.43% | Mismas 60 imágenes |
| U-Net avanzado | IoU 76.19%; Dice 85.01% | Mismas 60 imágenes |
| Escaneo simulado por entropía | Captura de primer plano anotado 78.66% | 8 de 16 regiones; área cercana al 50% |
| MalariaCNN | Exactitud 94.79%; F1 94.49% | 3,934 recortes; partición por grupos de pacientes |
| Detector original | F1 73.12% | 120 imágenes BBBC041, IoU de coincidencia ≥ 0.5 |
| Detector optimizado v2 | Precisión 81.31%; sensibilidad 78.69%; F1 79.98% | Mismas 120 imágenes, parámetros fijados antes de evaluar |

MalariaCNN: 27,558 imágenes únicas, 19,225 entrenamiento, 4,399 validación y 3,934 prueba; matriz de confusión (orden no parasitado, parasitado): [[1973,96],[109,1756]]. La prueba funcional de 18 imágenes produjo 17 aciertos y 18 mapas Grad-CAM; no constituye una validación externa independiente.

BBBC041: 4,656 aciertos, 1,070 falsos positivos y 1,261 falsos negativos; cero hashes exactos compartidos entre entrenamiento y prueba. La separación por paciente o portaobjetos no se verificó. La mejora de F1 frente al detector original fue de 6.86 puntos porcentuales. El resultado de evaluación se obtuvo con OpenCV 5.1.0; el contenedor previamente reportó OpenCV 4.14.0. Falta verificar equivalencia cuantitativa entre entornos.

## Pruebas

```powershell
docker compose -f compose.yaml -f compose.local.yaml exec app python -m unittest discover -s tests -v
```

Última ejecución reportada en la rama main: **60 pruebas aprobadas** (commit de código `d3a58df`). Las pruebas no sustituyen evaluación clínica ni auditoría completa de seguridad.

## Reproducibilidad y documentación

- [Manual de instalación](docs/INSTALACION.md)
- [Metodología y reproducción](docs/REPRODUCIBILIDAD.md)
- [Hashes SHA-256 de los seis recursos](docs/modelos.sha256)
- [Historial v0.1–v1.1](docs/HISTORIAL-v0.1-v1.1.md) (documento histórico, no instrucciones vigentes)
- [Guía de despliegue privado opcional](deploy/README.md) (no requerida para la demostración local).

## Uso responsable y distribución

Solo investigación y enseñanza. No usar para decisiones clínicas ni subir imágenes personales, clínicas o confidenciales. MalariaCNN clasifica recortes compatibles con NIH/NLM, no especies, etapas del parásito ni pacientes; Grad-CAM no confirma presencia de parásitos. Las puntuaciones no están calibradas. El detector BBBC041 propone recuadros y requiere revisión humana; no se ha validado la clasificación de P. vivax mediante este flujo. Los modelos U-Net segmentan núcleos, no eritrocitos ni nanoplásticos. No se garantiza independencia por experimento de origen en BBBC038. No hay mediciones de adquisición física.

Datos de origen: [BBBC038](https://bbbc.broadinstitute.org/BBBC038), [BBBC041](https://bbbc.broadinstitute.org/BBBC041), [NIH/NLM Malaria](https://data.lhncbc.nlm.nih.gov/public/Malaria/). Revisar términos de cada conjunto y permisos de redistribución de pesos, informes e imágenes antes de compartir recursos. El historial documenta CC0 para BBBC038; no presume que los demás recursos compartan esa licencia. No publicar secretos, registros privados ni datasets completos sin autorización. No se declara una licencia del código sin aprobación del equipo.
