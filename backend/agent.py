"""Local, deterministic research decision support; not an LLM or a calibrated confidence model."""
import json
from pathlib import Path

def interpret(result):
    es=[]; en=[]
    def add(a,b): es.append(a); en.append(b)
    count=result['count']; border=result['border_count']; coverage=result['coverage']
    add(f'{count} regiones conectadas; cobertura {coverage:.2f}%.',f'{count} connected regions; coverage {coverage:.2f}%.')
    add('Las regiones conectadas no equivalen necesariamente a objetos individuales.', 'Connected regions are not necessarily individual objects.')
    if result['unit']=='px': add('Sin calibración: no interpretes los tamaños como unidades físicas.', 'No calibration: do not interpret sizes as physical units.')
    if not count: add('Sin regiones: verifica contraste, umbral y área mínima.', 'No regions: inspect contrast, threshold and minimum area.')
    if border: add(f'{border} regiones tocan el borde; revisa posibles objetos truncados.',f'{border} regions touch the border; inspect possible truncated objects.')
    if coverage>90: add('Cobertura superior al 90% (regla heurística): comprueba si el fondo fue segmentado.', 'Coverage above 90% (heuristic rule): inspect whether background was segmented.')
    v=result.get('evaluation')
    if v is None: add('Sin máscara anotada no se puede estimar la calidad de segmentación. Consigue una referencia independiente.', 'Without an annotated mask, segmentation quality cannot be estimated. Obtain an independent reference.')
    else:
        for k,label in [('iou','IoU'),('dice','Dice')]:
            if v[k] is not None: add(f'{label}: {v[k]:.2%} frente a la máscara anotada.',f'{label}: {v[k]:.2%} against the annotated mask.')
        if v['fp'] or v['fn']: add(f'Revisa el mapa de errores: {v["fp"]} píxeles falsos positivos y {v["fn"]} falsos negativos.',f'Inspect the error map: {v["fp"]} false-positive and {v["fn"]} false-negative pixels.')
        if 'count_error' in v: add(f'Error absoluto de conteo: {v["count_error"]}.',f'Absolute count error: {v["count_error"]}.')
    if result.get('method')=='unet': add('U-Net usa un modelo entrenado con núcleos BBBC038; no presupongas que generaliza a nanopartículas.', 'U-Net uses a model intended for BBBC038 nuclei; do not assume generalization to nanoparticles.')
    add('Repite ambos métodos con los mismos parámetros de posprocesamiento y compara en datos independientes.', 'Run both methods with the same postprocessing settings and compare on independent data.')
    return {'es':es,'en':en,'type':'local_rule_based'}

def training_summary(path):
    path=Path(path)
    if not path.is_file(): return {'available':False}
    report=json.loads(path.read_text(encoding='utf-8'))
    metrics=report['test_macro_average']; u=metrics['unet']; o=metrics['opencv_bright_otsu']
    if u['iou'] is None or o['iou'] is None: winner=None
    else: winner='unet' if u['iou']>o['iou'] else 'opencv' if u['iou']<o['iou'] else 'tie'
    return {'available':True,'metrics':metrics,'winner_by_iou':winner,'epochs':len(report['history']), 'split_sizes':{k:len(v) for k,v in report['split'].items()}, 'es':'Selecciona mejoras usando validación; conserva un conjunto final independiente. No uses los resultados de prueba para ajustar hiperparámetros.', 'en':'Select improvements using validation; keep a final independent test set. Do not tune hyperparameters on test results.'}
