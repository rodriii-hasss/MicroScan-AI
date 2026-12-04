"""Pixel-level comparison of prediction against a binary annotation."""
import cv2
import numpy as np
from analysis import decode, encode

def evaluate(prediction, reference, expected_count=None, detected_count=None):
    p = cv2.cvtColor(decode(prediction), cv2.COLOR_BGR2GRAY) > 0
    r = cv2.cvtColor(decode(reference), cv2.COLOR_BGR2GRAY) > 0
    if p.shape != r.shape:
        raise ValueError('La máscara de referencia debe tener las dimensiones de la imagen original.')
    tp = int(np.count_nonzero(p & r)); fp = int(np.count_nonzero(p & ~r)); fn = int(np.count_nonzero(~p & r))
    ratio = lambda a,b: round(a/b, 6) if b else None
    overlay = np.zeros((*p.shape,3), np.uint8)
    overlay[p & r] = (70,200,60); overlay[p & ~r] = (50,70,240); overlay[~p & r] = (230,170,30)
    out = dict(iou=ratio(tp,tp+fp+fn), dice=ratio(2*tp,2*tp+fp+fn), precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), tp=tp,fp=fp,fn=fn,error_map=encode(overlay))
    if expected_count is not None:
        expected_count = int(expected_count)
        if expected_count < 0 or expected_count > 1000000: raise ValueError('Conteo de referencia inválido.')
        out.update(expected_count=expected_count, count_error=abs(detected_count-expected_count))
    return out
