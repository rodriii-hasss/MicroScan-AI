"""Reproducible exploratory evaluation on the advanced validation split only."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from autonomous import validation_catalog,run,METHODS
from advanced import load_advanced
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--budget',type=int,default=8);p.add_argument('--limit',type=int,default=20);p.add_argument('--seed',type=int,default=42);p.add_argument('--output',type=Path,default=Path('reports/autonomous_validation.json'));a=p.parse_args()
    if not 1<=a.budget<=16 or a.limit<1:p.error('Presupuesto 1–16 y límite positivo.')
    if a.output.exists() or a.output.with_suffix('.csv').exists():p.error('La salida ya existe; usa --output con otro nombre.')
    torch.set_num_threads(min(4,torch.get_num_threads()));ids=validation_catalog()[:a.limit];model=load_advanced();rows=[]
    if not ids:p.error('No hay imágenes de validación disponibles.')
    for j,key in enumerate(ids,1):
        result=run(key,a.budget,a.seed,model,False)
        for method,steps in result['strategies'].items():
            rows.extend(dict(image_id=key,method=method,**step) for step in steps)
        print(f'{j}/{len(ids)} muestras',flush=True)
    summary={}
    for method in METHODS:
        rr=[r for r in rows if r['method']==method and r['step']==a.budget];vals=[r['foreground_fraction'] for r in rr if r['foreground_fraction'] is not None]
        summary[method]={'mean_foreground_fraction':sum(vals)/len(vals) if vals else None,'mean_area_fraction':sum(r['area_fraction'] for r in rr)/len(rr),'nonempty_masks':len(vals)}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'split':'validation','budget':a.budget,'seed':a.seed,'image_ids':ids,'summary':summary,'note':'Simulated replay; foreground coverage is not segmentation accuracy or physical acquisition savings.'},indent=2),encoding='utf-8')
    with a.output.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2));print('Informe:',a.output)
if __name__=='__main__':main()
