"""Local release inventory; file presence is not proof of scientific validity."""
from pathlib import Path
import json
import math
BASE=Path(__file__).resolve().parents[1]

def status(base=BASE):
    base=Path(base)
    models=base/'models'; report=base/'reports/final_validation'
    required={'dataset':'datasets/bbbc038/manifest.csv','final_dataset':'datasets/bbbc038_final/manifest.csv','original_weights':'models/unet.pth','original_metrics':'models/unet.metrics.json','advanced_weights':'models/unet_advanced.pth','advanced_metrics':'models/unet_advanced.metrics.json','registry':'research_data/experiments.sqlite3','final_json':'reports/final_validation/final_validation.json','final_html':'reports/final_validation/report.html','segmentation_csv':'reports/final_validation/segmentation.csv','acquisition_csv':'reports/final_validation/acquisition.csv'}
    files={k:(base/p).is_file() for k,p in required.items()}
    summary=None; invalid=False
    if files['final_json']:
        try:
            data=json.loads((report/'final_validation.json').read_text(encoding='utf-8'))
            if data['split']!='fresh_image_ids' or len(set(data['image_ids']))!=60: raise ValueError('Invalid holdout')
            metrics={m:{k:data['segmentation'][m][k] for k in ('iou','dice','processing_ms')} for m in ('opencv_bright_otsu','unet_original','unet_advanced')}
            for values in metrics.values():
                for k,v in values.items():
                    if type(v) not in (float,int) or not math.isfinite(v) or v<0 or (k!='processing_ms' and v>1):raise ValueError('Invalid metric')
            summary={'samples':60,'segmentation':metrics}
        except (ValueError,TypeError,KeyError,OSError): invalid=True
    return {'version':'1.1','files':files,'final_summary':summary,'invalid_report':invalid,'report_available':bool(summary and files['final_html']),'mode':'local simulation'}
