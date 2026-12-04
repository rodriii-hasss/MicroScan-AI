"""Classical image segmentation baseline, not a trained AI model."""
import base64
import math
import cv2
import numpy as np


def encode(image):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('No se pudo codificar la imagen.')
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def sample():
    rng = np.random.default_rng(42)
    img = np.full((480, 640), 35, np.float32)
    truth = 0
    for y in range(55, 440, 85):
        for x in range(55, 610, 85):
            cx, cy = x + int(rng.integers(-9, 10)), y + int(rng.integers(-9, 10))
            r = int(rng.integers(12, 27))
            cv2.circle(img, (cx, cy), r, float(rng.integers(155, 231)), -1)
            truth += 1
    img = cv2.GaussianBlur(img, (5, 5), 0) + rng.normal(0, 7, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), truth


def decode(payload):
    if not isinstance(payload, str):
        raise ValueError('Imagen no válida.')
    raw = base64.b64decode(payload.split(',', 1)[-1], validate=True)
    if len(raw) > 12 * 1024 * 1024:
        raise ValueError('El archivo debe pesar menos de 12 MB.')
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Formato de imagen no válido. Usa PNG, JPG o TIFF.')
    if img.shape[0] * img.shape[1] > 16_000_000:
        raise ValueError('La imagen excede 16 megapíxeles.')
    return img


def analyze(img, polarity='bright', min_area=25, threshold=None, scale=None, predicted_mask=None):
    if polarity not in ('bright', 'dark'):
        raise ValueError('Polaridad no válida.')
    min_area = int(min_area)
    if not 1 <= min_area <= 1000000:
        raise ValueError('Área mínima no válida.')
    if scale is not None:
        scale = float(scale)
        if not math.isfinite(scale) or not 0 < scale <= 1e9:
            raise ValueError('La escala debe ser positiva y finita.')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    mode = cv2.THRESH_BINARY if polarity == 'bright' else cv2.THRESH_BINARY_INV
    if predicted_mask is not None:
        if predicted_mask.shape != gray.shape:
            raise ValueError('Dimensiones de máscara incompatibles.')
        used = None
        mask = (predicted_mask > 0).astype(np.uint8)*255
    elif threshold is None:
        used, mask = cv2.threshold(smooth, 0, 255, mode | cv2.THRESH_OTSU)
    else:
        used = int(threshold)
        if not 0 <= used <= 255:
            raise ValueError('Umbral fuera de rango.')
        _, mask = cv2.threshold(smooth, used, 255, mode)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 100000:
        raise ValueError('Demasiadas regiones. Ajusta el umbral o usa una imagen más pequeña.')
    valid = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area)
    valid = valid[valid != 0]
    if len(valid) > 5000:
        raise ValueError('Más de 5000 regiones. Incrementa el área mínima.')
    keep = np.zeros(n, dtype=bool); keep[valid] = True
    filtered = (keep[labels] * 255).astype(np.uint8)
    original = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    overlay = original.copy()
    overlay[filtered > 0] = (0.55 * overlay[filtered > 0] + 0.45 * np.array([180, 220, 30])).astype(np.uint8)
    contours, _ = cv2.findContours(filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (220, 255, 70), 1)
    rows = []
    h, w = gray.shape
    for idx, label in enumerate(valid, 1):
        x, y, bw, bh, area = map(int, stats[label])
        cx, cy = centroids[label]
        diameter = math.sqrt(4 * area / math.pi)
        row = dict(id=idx, area_px=area, diameter_px=round(diameter, 3), x_px=round(float(cx), 2), y_px=round(float(cy), 2), touches_border=bool(x==0 or y==0 or x+bw==w or y+bh==h))
        if scale is not None:
            row.update(area_nm2=round(area * scale**2, 6), diameter_nm=round(diameter * scale, 6))
        rows.append(row)
        if len(valid) <= 300:
            cv2.putText(overlay, str(idx), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, .35, (255,255,255), 1, cv2.LINE_AA)
    diameters = [r['diameter_px'] * (scale if scale is not None else 1) for r in rows]
    return dict(original=encode(original), overlay=encode(overlay), mask=encode(filtered), count=len(rows), coverage=round(float(np.count_nonzero(filtered) / filtered.size * 100), 2), mean_diameter=round(float(np.mean(diameters)), 3) if diameters else None, unit='nm' if scale is not None else 'px', threshold=float(used) if used is not None else None, rows=rows, width=w, height=h, border_count=sum(r['touches_border'] for r in rows), min_area=min_area, polarity=polarity, scale=scale)
