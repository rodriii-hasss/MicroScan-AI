import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from research import sync,list_runs,DB
if __name__=='__main__':
    result=sync(); print(json.dumps(result,ensure_ascii=False,indent=2));print('Experimentos registrados:',len(list_runs()));print('Base de datos:',DB)
    if result['errors']: sys.exit(1)
