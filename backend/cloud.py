"""Restricted demo deployment settings; TLS and authentication live at Caddy."""
import os
import threading
from http.server import ThreadingHTTPServer
from urllib.parse import urlsplit

CLOUD = os.getenv('MICROSCAN_CLOUD','0') == '1'
if CLOUD:
    # OpenCV reads this before decoding, reducing decompression resource exposure.
    os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = '4000000'
    os.environ['OPENCV_FOR_THREADS_NUM'] = '1'
ORIGIN = os.getenv('MICROSCAN_ORIGIN','http://127.0.0.1:8000').rstrip('/')
MAX_BODY = 36*1024*1024

def allowed(headers, path, method, origin=ORIGIN):
    """Reject cross-origin API calls and require same-origin browser writes."""
    if not path.startswith('/api/'):
        return True
    if headers.get('Sec-Fetch-Site') in ('cross-site','same-site'):
        return False
    supplied = headers.get('Origin')
    if supplied is not None and supplied != origin:
        return False
    if method == 'POST' or path == '/api/autonomous/run':
        return supplied == origin or headers.get('Sec-Fetch-Site') == 'same-origin'
    return True

class BoundedServer(ThreadingHTTPServer):
    """Limit active requests; overloaded clients get a small 503 response."""
    def __init__(self, *args, **kwargs):
        self.slots = threading.BoundedSemaphore(2)
        super().__init__(*args, **kwargs)
    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(30)
        return sock, addr
    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b'HTTP/1.0 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise
    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def verify_request(self, request, client_address):
        return super().verify_request(request, client_address)
