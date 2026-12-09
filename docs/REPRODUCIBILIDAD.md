# Metodología y reproducibilidad — v3.0

Conservar modelos, manifiestos, métricas y resultados originales. No reajustar con los conjuntos de prueba. Las instrucciones siguientes son para reproducir el procedimiento, no para reemplazar la evidencia ni obtener necesariamente valores idénticos. Usar un clon o carpeta separada y un entorno Python con PyTorch y dependencias instaladas.

## BBBC038 — segmentación de núcleos

Fuente: https://bbbc.broadinstitute.org/BBBC038. Caicedo et al. (2019), Nature Methods, https://doi.org/10.1038/s41592-019-0612-7. Verificar términos de origen; el historial del proyecto registra CC0.

El importador construye `manifest.csv` y pares imagen/máscara desde `stage1_train` extraído. Los comandos históricos de importación, entrenamiento y validación se preservan en [HISTORIAL-v0.1-v1.1.md](HISTORIAL-v0.1-v1.1.md), secciones v0.2–v0.9. Consultar los informes reales en `models/unet.metrics.json`, `models/unet_advanced.metrics.json` y `reports/final_validation/`. El informe final usa 60 imágenes excluidas de particiones previas registradas. La adquisición es una simulación con imágenes archivadas; no implica control físico ni validación de segmentación sobre recortes.

## NIH/NLM — clasificación MalariaCNN

Fuente: https://data.lhncbc.nlm.nih.gov/public/Malaria/. Rajaraman et al. (2018), PeerJ 6:e4568, https://doi.org/10.7717/peerj.4568.

Se incluye `scripts/train_malaria.py`, copia del script del kit de entrenamiento previo del proyecto, para documentar el procedimiento. No contiene imágenes ni pesos. Requiere carpeta raíz de datos que contenga `cell_images/Uninfected`, `cell_images/Parasitized` y `patientid_cellmapping_uninfected.csv`, `patientid_cellmapping_parasitized.csv`. El script exige 13,779 PNG por clase antes de deduplicar; agrupa por paciente, semilla 42, selección por exactitud balanceada en validación y salida a carpeta nueva.

```powershell
python scripts/train_malaria.py --data "RUTA_DATASET_NIH" --audit
python scripts/train_malaria.py --data "RUTA_DATASET_NIH" --output "RUTA_NUEVA_RESULTADOS" --epochs 5 --batch 64 --threads 4
```

Las opciones de lote e hilos mostradas son las predeterminadas del script; no se certifica que coincidan con todos los parámetros de la ejecución original. Comparar `metrics.json`, `history.json`, `split.csv` y hash de pesos con las evidencias originales. No copiar resultados nuevos sobre los modelos finales. El backend usa `models/malaria_cnn.pth` y `models/malaria_cnn.metrics.json`. Los identificadores del manifiesto de pacientes deben manejarse según los términos de datos y no se incluyen en este paquete documental.

## BBBC041 — detección por recuadros

Fuente: https://bbbc.broadinstitute.org/BBBC041. Conservar la partición oficial de 1,208 imágenes de entrenamiento y 120 de prueba. Ajuste de parámetros en 30 imágenes de entrenamiento, comprobación en otras 30, calibración en 24. La configuración `v2_votes20` se eligió por F1 en ajuste, antes de evaluar la prueba oficial. El evaluador final incluido en Git es `scripts/evaluate_bbbc041.py`:

```powershell
python scripts/evaluate_bbbc041.py --dataset "RUTA_BBBC041\malaria" --output "RUTA_RESULTADOS_BBBC041"
```

Requiere `training.json`, `test.json` e imágenes. Genera una subcarpeta nueva con `resumen.json`, `comparacion-final.csv`, CSV por configuración y visualizaciones. El evaluador calcula coincidencias uno a uno con IoU ≥ 0.5 e ignora determinadas predicciones sobre anotaciones difíciles según su implementación. No confundir IoU de cajas acertadas con IoU de máscaras. En prueba oficial: 5,922 anotaciones, 5,917 de categorías objetivo; cero hashes exactos cruzados. La comparación no demuestra independencia por paciente. Se usó OpenCV 5.1.0 en el host; la equivalencia cuantitativa con Docker no está verificada. No ajustar sobre esos resultados.

## Evidencias y límites

Los resultados BBBC041 se guardaron fuera del repositorio en `MicroScan-BBBC041-final-resultados`; el ZIP de recursos anterior no los incorpora automáticamente. Conservar esos informes por separado. Los recursos entrenados y datasets se mantienen fuera de Git por defecto; compartir solo si se autoriza. Los hashes del archivo `modelos.sha256` fueron tomados del paquete de recursos local reportado por PowerShell; no son hashes calculados aquí sobre los pesos. No usar imágenes de pacientes ni conclusiones diagnósticas. Confirmar reglas del evento y permisos antes de distribuir el código y recursos.
