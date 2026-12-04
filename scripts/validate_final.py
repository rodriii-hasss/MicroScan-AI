"""Fixed-protocol, paired image-level holdout evaluation. Run once after freezing models."""
import argparse, csv, hashlib, html, json, platform, random, re, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import cv2
import numpy as np
import torch
from train_unet import read_pair, score
from train_advanced import mask_of
from unet import load_model, predict
from advanced import load_advanced, probability
from autonomous import experiment, METHODS

MODELS=('opencv_bright_otsu','unet_original','unet_advanced')
SEED=2026
BUDGET=8

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def select_holdout(ids, reports, limit=60, seed=SEED):
    used=set()
    for report in reports:
        split=report['split']; groups=[set(split[k]) for k in ('train','validation','test')]
        if not all(groups) or any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)):
            raise ValueError('Particiones previas inválidas.')
        used.update(set.union(*groups))
    fresh=sorted(set(ids)-used)
    if len(fresh)<limit: raise ValueError(f'Solo hay {len(fresh)} imágenes nuevas; se requieren {limit}. Importa más imágenes.')
    random.Random(seed).shuffle(fresh)
    return fresh[:limit]

def paired_ci(a,b,seed=SEED):
    pairs=np.array([x-y for x,y in zip(a,b) if x is not None and y is not None],dtype=float)
    if not len(pairs): return {'n':0,'difference':None,'ci95':None}
    rng=np.random.default_rng(seed)
    boot=rng.choice(pairs,(2000,len(pairs)),replace=True).mean(axis=1)
    return {'n':len(pairs),'difference':float(pairs.mean()),'ci95':[float(x) for x in np.quantile(boot,[.025,.975])] if len(pairs)>1 else None}

def mean(values):
    vals=[v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None

def summarize(rows):
    return {m:{k:mean([r[m][k] for r in rows]) for k in ('iou','dice','processing_ms')} for m in MODELS}

def report_html(report):
    def val(x):return 'N/A' if x is None else f'{x:.4f}'
    def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table>'
    seg=report['segmentation']; scans=report['acquisition']; diffs=report['paired_differences'];
    bars=''.join(f'<div class="line"><span>{html.escape(m)}</span><div class="track"><div style="width:{100*(v["iou"] or 0):.3f}%"></div></div><b>{val(v["iou"])}</b></div>' for m,v in seg.items())
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>MicroScan AI | Final validation</title><style>body{font:16px system-ui,sans-serif;background:#edf3f5;color:#172b39;margin:0}main{max-width:1000px;margin:auto;padding:32px}section{background:white;border:1px solid #dce5e8;border-radius:12px;padding:24px;margin:18px 0}h1,h2{color:#124d56}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;padding:9px;border-bottom:1px solid #ddd}th{background:#edf3f5}.line{display:grid;grid-template-columns: minmax(120px,220px) 1fr 70px;gap:10px;align-items:center;margin:12px 0}.track{height:12px;background:#e5e7eb;border-radius:6px}.track div{height:100%;background:#168b89;border-radius:6px}small{color:#50606b}.scroll{overflow:auto}</style><main><small>MICROSCAN AI / SCIENTIFIC VALIDATION / 0.9</small><h1>Independent image-level evaluation</h1>'''+f'<p>{len(report["image_ids"])} previously unlisted BBBC038 image IDs · fixed seed {SEED} · {BUDGET}/16 regions per strategy</p>'+ '<section><h2>Segmentation performance</h2>'+bars+'<div class="scroll">'+table(['Method','Mean IoU','Mean Dice','Mean processing (ms)'],[[m,val(v['iou']),val(v['dice']),val(v['processing_ms'])] for m,v in seg.items()])+'</div><p>Timing includes model inference or thresholding and common post-processing, excluding loading images and weights.</p></section><section><h2>Simulated acquisition</h2>'+table(['Strategy','Mean annotated foreground captured','Mean area acquired'],[[m,val(v['foreground_fraction']),val(v['area_fraction'])] for m,v in scans.items()])+'</section><section><h2>Paired differences (exploratory)</h2><div class="scroll">'+table(['Comparison (A − B)','Pairs','Mean difference','95% bootstrap interval'],[[k,v['n'],val(v['difference']), 'N/A' if v['ci95'] is None else ' to '.join(val(x) for x in v['ci95'])] for k,v in diffs.items()])+'</div><p>Intervals resample image pairs, assume independent images and are not corrected for multiple comparisons. Positive differences favor A.</p></section><section><h2>Methods and limitations</h2><p>All methods use identical images, semantic reference masks and a minimum component area of 25 pixels. Bright-object Otsu is a simple baseline, not an optimized classical method. Acquisition uses a low-resolution preview; reference masks only score coverage. This is image replay, not hardware control or evidence of physical time savings. Image IDs were excluded using the recorded training, validation and test splits; sample-level independence and historical weight provenance are not guaranteed. Results are not validated for nanoparticles, clinical use or general microscopy.</p><p>Do not tune models or strategies using this holdout. Dataset: BBBC038, Broad Bioimage Benchmark Collection. See <a href="https://bbbc.broadinstitute.org/BBBC038">dataset documentation</a>.</p><p>Full settings, per-image values and file hashes are in final_validation.json and the CSV files.</p></section></main></html>'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('datasets/bbbc038_final'));p.add_argument('--models',type=Path,default=Path('models'));p.add_argument('--output',type=Path,default=Path('reports/final_validation'));a=p.parse_args()
    if a.output.exists():p.error('La carpeta de resultados ya existe. Conserva la evaluación final; no la uses para ajustar modelos.')
    manifest=a.data/'manifest.csv';weights=[a.models/n for n in ('unet.pth','unet_advanced.pth')];reports=[w.with_suffix('.metrics.json') for w in weights]
    if not all(x.is_file() for x in [manifest,*weights,*reports]):p.error('Faltan datos finales, pesos o informes de entrenamiento. Completa v0.6 y la importación final.')
    with manifest.open(encoding='utf-8',newline='') as f: ids=[r['image_id'] for r in csv.DictReader(f)]
    if not all(re.fullmatch('[a-f0-9]{64}',i) for i in ids):p.error('IDs de imagen inválidos.')
    # Exclude all recorded training splits, including additional experiments in models/.
    prior=sorted(a.models.glob('*.metrics.json'))
    try: selected=select_holdout(ids,[json.loads(x.read_text(encoding='utf-8')) for x in prior])
    except (ValueError,KeyError,TypeError) as e:p.error(str(e))
    torch.set_num_threads(min(4,torch.get_num_threads()));cv2.setNumThreads(1)
    original=load_model(weights[0]);advanced=load_advanced(weights[1]);rows=[];scan=[]
    provenance={str(x):digest(x) for x in [manifest,*weights,*prior]}
    # Warm up every method before timing.
    warm=np.zeros((128,128,3),np.uint8);mask_of(warm);mask_of(warm,predict(warm,original));mask_of(warm,(probability(warm,advanced)>=.5).astype(np.uint8)*255)
    for j,key in enumerate(selected,1):
        img,ref=read_pair(a.data/key);row={'image_id':key}
        for method in MODELS:
            start=time.perf_counter();pred=None if method==MODELS[0] else predict(img,original) if method==MODELS[1] else (probability(img,advanced)>=.5).astype(np.uint8)*255
            mask=mask_of(img,pred);elapsed=(time.perf_counter()-start)*1000
            row[method]={**score(mask,ref),'processing_ms':elapsed}
        rows.append(row)
        run=experiment(img,ref,advanced,BUDGET,SEED+j,False)
        for method,steps in run['strategies'].items():scan.extend(dict(image_id=key,method=method,**step) for step in steps)
        print(f'{j}/{len(selected)} imágenes evaluadas',flush=True)
    final={m:[r for r in scan if r['method']==m and r['step']==BUDGET] for m in METHODS}
    acquisition={m:{k:mean([r[k] for r in rr]) for k in ('foreground_fraction','area_fraction')} for m,rr in final.items()}
    diffs={f'{MODELS[2]} - {m} / {k}':paired_ci([r[MODELS[2]][k] for r in rows],[r[m][k] for r in rows]) for m in MODELS[:2] for k in ('iou','dice')}
    diffs.update({f'entropy - {m} / foreground':paired_ci([r['foreground_fraction'] for r in final['entropy']],[r['foreground_fraction'] for r in final[m]]) for m in METHODS if m!='entropy'})
    report={'split':'fresh_image_ids','seed':SEED,'budget':BUDGET,'image_ids':selected,'segmentation':summarize(rows),'acquisition':acquisition,'paired_differences':diffs,'per_image':rows,'sha256':provenance,'environment':{'python':platform.python_version(),'platform':platform.platform(),'torch':str(torch.__version__),'opencv':cv2.__version__,'numpy':np.__version__,'device':'cpu','torch_threads':torch.get_num_threads()},'limitations':'Image-level holdout, not independent source groups; recorded splits only; uncalibrated entropy; simulated acquisition.'}
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'final_validation.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    (a.output/'report.html').write_text(report_html(report),encoding='utf-8')
    segrows=[dict(image_id=r['image_id'],method=m,**r[m]) for r in rows for m in MODELS]
    for name,items in [('segmentation.csv',segrows),('acquisition.csv',scan)]:
        with (a.output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    print(json.dumps({'segmentation':report['segmentation'],'acquisition':acquisition},indent=2));print('Informe:',a.output/'report.html')
if __name__=='__main__':main()
