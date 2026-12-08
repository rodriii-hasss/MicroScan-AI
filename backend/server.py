import json
import os
import cloud
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from analysis import analyze, decode, sample, encode
from evaluation import evaluate
from agent import interpret, training_summary
from virtual_lab import catalog, load_image, overview, scan
import research
import release

ROOT = Path(__file__).resolve().parent.parent / 'frontend'
class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, status=200, mime='application/json; charset=utf-8'):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode('utf-8')
        self.send_response(status); self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data))); self.send_header('X-Content-Type-Options', 'nosniff')
        if cloud.CLOUD:
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Referrer-Policy','no-referrer')
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        path = urlparse(self.path).path
        if cloud.CLOUD and not cloud.allowed(self.headers,path,'GET'):
            self.send_data({'error':'Solicitud de otro origen rechazada.'},403); return
        # MICROSCAN_BIOMEDICAL_FIELD_V1
        if path in ('/biomedical-field','/biomedical-field.css','/biomedical-field.js'):
            name,mime={'/biomedical-field':('biomedical-field.html','text/html; charset=utf-8'),'/biomedical-field.css':('biomedical-field.css','text/css; charset=utf-8'),'/biomedical-field.js':('biomedical-field.js','text/javascript; charset=utf-8')}[path]
            self.send_data((ROOT/name).read_bytes(),mime=mime); return
        # MICROSCAN_BIOMEDICAL_V1
        if path == '/api/biomedical/status':
            try:
                from biomedical import status
                self.send_data(status())
            except Exception:
                self.send_data({'error':'Informe biomédico no disponible.'},500)
            return
        if path in ('/biomedical','/biomedical.css','/biomedical.js'):
            name,mime={'/biomedical':('biomedical.html','text/html; charset=utf-8'),'/biomedical.css':('biomedical.css','text/css; charset=utf-8'),'/biomedical.js':('biomedical.js','text/javascript; charset=utf-8')}[path]
            self.send_data((ROOT/name).read_bytes(),mime=mime); return
        if path == '/api/project/status':
            self.send_data(release.status()); return
        if path == '/final-report':
            report=ROOT.parent/'reports/final_validation/report.html'
            if not release.status()['report_available']:
                self.send_data({'error':'Informe final no disponible.'},404); return
            self.send_data(report.read_bytes(),mime='text/html; charset=utf-8'); return
        if path == '/favicon.ico':
            self.send_data((ROOT/'icon.svg').read_bytes(),mime='image/svg+xml'); return
        if path.startswith('/api/research/'):
            try:
                q=parse_qs(urlparse(self.path).query)
                if path=='/api/research/list': self.send_data(research.list_runs())
                elif path=='/api/research/detail': self.send_data(research.detail(int(q.get('id',['0'])[0])))
                elif path=='/api/research/export': self.send_data(research.export_csv(),mime='text/csv; charset=utf-8')
                else: self.send_data({'error':'Ruta no encontrada'},404)
            except KeyError as exc: self.send_data({'error':str(exc)},404)
            except (ValueError,TypeError) as exc: self.send_data({'error':str(exc)},400)
            except Exception: self.send_data({'error':'No se pudo leer el registro científico.'},500)
            return
        if path.startswith('/api/autonomous/'):
            try:
                from autonomous import validation_catalog, run
                q=parse_qs(urlparse(self.path).query)
                if path=='/api/autonomous/catalog': self.send_data(validation_catalog())
                elif path=='/api/autonomous/run':
                    result=run(q.get('id',[''])[0],int(q.get('budget',['8'])[0])); result['research_id']=research.record_scan(result); self.send_data(result)
                else: self.send_data({'error':'Ruta no encontrada'},404)
            except (ValueError, KeyError, TypeError, OSError) as exc: self.send_data({'error':str(exc)},400)
            except Exception: self.send_data({'error':'No se pudo completar el experimento.'},500)
            return
        if path.startswith('/api/virtual/'):
            try:
                q = parse_qs(urlparse(self.path).query)
                arg = lambda k, default: q.get(k,[default])[0]
                if path == '/api/virtual/catalog': self.send_data(catalog())
                elif path == '/api/virtual/overview': self.send_data(overview(load_image(arg('id','synthetic'))))
                elif path == '/api/virtual/scan': self.send_data(scan(load_image(arg('id','synthetic')),int(arg('index','-1')),arg('method','opencv'),arg('polarity','bright')))
                else: self.send_data({'error':'Ruta no encontrada'},404)
            except (ValueError, KeyError, TypeError, OSError) as exc: self.send_data({'error':str(exc)},400)
            except Exception: self.send_data({'error':'No se pudo completar el escaneo.'},500)
            return
        if path == '/api/sample':
            img, truth = sample(); self.send_data({'image':encode(img), 'truth':truth}); return
        if path == '/api/training-summary':
            try:
                self.send_data(training_summary(ROOT.parent/'models'/'unet.metrics.json'))
            except (ValueError, KeyError, TypeError, OSError):
                self.send_data({'error':'Informe de entrenamiento inválido.'},400)
            return
        if path == '/api/advanced-report':
            report=ROOT.parent/'models'/'unet_advanced.metrics.json'
            self.send_data(json.loads(report.read_text(encoding='utf-8')) if report.is_file() else {'available':False}); return
        if path == '/api/health':
            self.send_data({'status':'ok','unet_ready':(ROOT.parent/'models'/'unet.pth').is_file()}); return
        files = {'/project':('project.html','text/html; charset=utf-8'), '/release.js':('release.js','text/javascript; charset=utf-8'), '/project.js':('project.js','text/javascript; charset=utf-8'), '/release.css':('release.css','text/css; charset=utf-8'), '/icon.svg':('icon.svg','image/svg+xml'), '/research':('research.html','text/html; charset=utf-8'), '/research.js':('research.js','text/javascript; charset=utf-8'), '/research.css':('research.css','text/css; charset=utf-8'), '/autonomous':('autonomous.html','text/html; charset=utf-8'), '/autonomous.js':('autonomous.js','text/javascript; charset=utf-8'), '/advanced':('advanced.html','text/html; charset=utf-8'), '/advanced.js':('advanced.js','text/javascript; charset=utf-8'), '/': ('index.html','text/html; charset=utf-8'), '/style.css':('style.css','text/css; charset=utf-8'), '/app.js':('app.js','text/javascript; charset=utf-8'), '/virtual':('virtual.html','text/html; charset=utf-8'), '/virtual.js':('virtual.js','text/javascript; charset=utf-8'), '/virtual.css':('virtual.css','text/css; charset=utf-8')}
        if path not in files:
            self.send_data({'error':'Ruta no encontrada'},404); return
        name,mime=files[path]; self.send_data((ROOT/name).read_bytes(),mime=mime)
    def do_POST(self):
        if cloud.CLOUD:
            if not cloud.allowed(self.headers,urlparse(self.path).path,'POST'):
                self.send_data({'error':'Solicitud de otro origen rechazada.'},403); return
            if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length',[])) > 1:
                self.send_data({'error':'Codificación de solicitud no admitida.'},400); return
            try: size=int(self.headers.get('Content-Length','0'))
            except ValueError: size=-1
            if size < 0 or size > cloud.MAX_BODY:
                self.send_data({'error':'Tamaño de solicitud inválido.'},413); return
            if self.path in ('/api/analyze','/api/advanced') and self.headers.get_content_type() != 'application/json':
                self.send_data({'error':'Se requiere application/json.'},415); return
        # MICROSCAN_BBBC041_V2
        if self.path=='/api/biomedical-field/detect':
            if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length',[])) != 1:
                self.send_data({'error':'Codificación de solicitud inválida.'},400); return
            if self.headers.get_content_type() != 'application/json':
                self.send_data({'error':'Se requiere application/json.'},415); return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=12*1024*1024:
                    self.send_data({'error':'Solicitud demasiado grande o vacía.'},413); return
                from erythrocyte_detector import proposals
                self.send_data(proposals(json.loads(self.rfile.read(size))))
            except (ValueError,KeyError,TypeError,OverflowError):
                self.send_data({'error':'Imagen o solicitud inválida.'},400)
            except Exception:
                self.send_data({'error':'No se pudo completar la detección.'},500)
            return
        if self.path=='/api/biomedical/analyze':
            # Retain the existing origin and cloud request checks above.
            if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length',[])) != 1:
                self.send_data({'error':'Codificación de solicitud inválida.'},400); return
            if self.headers.get_content_type() != 'application/json':
                self.send_data({'error':'Se requiere application/json.'},415); return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=12*1024*1024:
                    self.send_data({'error':'Solicitud demasiado grande o vacía.'},413); return
                from biomedical import infer
                self.send_data(infer(json.loads(self.rfile.read(size))))
            except FileNotFoundError:
                self.send_data({'error':'Modelo biomédico no instalado.'},503)
            except (ValueError,KeyError,TypeError,OverflowError):
                self.send_data({'error':'Imagen o solicitud inválida. Verifica el formato y la confirmación de muestra.'},400)
            except Exception:
                self.send_data({'error':'No se pudo completar el análisis biomédico.'},500)
            return
        if self.path=='/api/research/sync':
            try: self.send_data(research.sync())
            except Exception: self.send_data({'error':'No se pudo sincronizar el registro.'},500)
            return
        if self.path not in ('/api/analyze','/api/advanced'):
            self.send_data({'error':'Ruta no encontrada'},404); return
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= 36*1024*1024:
                raise ValueError('Solicitud demasiado grande o vacía.')
            data = json.loads(self.rfile.read(length))
            img = decode(data['image'])
            if self.path == '/api/advanced':
                from advanced import advanced_analysis, load_advanced
                result=advanced_analysis(img,load_advanced(),data.get('min_area',25))
                self.send_data(result); return
            method = data.get('method','opencv')
            mask = None
            if method == 'unet':
                from unet import load_model, predict
                mask = predict(img, load_model())
            elif method != 'opencv':
                raise ValueError('Método no válido.')
            result = analyze(img, polarity=data.get('polarity','bright'), min_area=data.get('min_area',25), threshold=data.get('threshold'), scale=data.get('scale'), predicted_mask=mask)
            result['method'] = method
            if data.get("reference"):
                result["evaluation"] = evaluate(result["mask"], data["reference"], data.get("expected_count"), result["count"])
            result["agent"] = interpret(result)
            self.send_data(result)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.send_data({'error':str(exc)},400)
        except Exception:
            self.send_data({'error':'No se pudo procesar la imagen.'},500)

if __name__ == '__main__':
    host='0.0.0.0' if cloud.CLOUD else '127.0.0.1'
    port=int(os.getenv('PORT','8000')) if cloud.CLOUD else 8000
    if cloud.CLOUD:
        import cv2
        cv2.setNumThreads(1)
    server_class=cloud.BoundedServer if cloud.CLOUD else ThreadingHTTPServer
    print(f'MicroScan AI: http://{host}:{port}', flush=True)
    with server_class((host,port), Handler) as server:
        try: server.serve_forever()
        except KeyboardInterrupt: print('Servidor detenido.', flush=True)
