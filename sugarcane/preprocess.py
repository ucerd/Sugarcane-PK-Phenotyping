"""Paper-inspired deterministic per-image preprocessing and optional geometry."""
import json
import cv2
import numpy as np
from PIL import Image, ImageOps

def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))

def geometry(rgb, row):
    """Optional manual quadrilateral and ROI, in EXIF-oriented pixel coordinates."""
    quad = row.get("quad", "")
    roi = row.get("roi", "")
    if quad:
        pts = np.asarray(json.loads(quad), dtype=np.float32)
        if pts.shape != (4, 2) or not np.isfinite(pts).all():
            raise ValueError("quad must be four [x,y] points TL,TR,BR,BL")
        w = int(round(max(np.linalg.norm(pts[1]-pts[0]), np.linalg.norm(pts[2]-pts[3]))))
        h = int(round(max(np.linalg.norm(pts[3]-pts[0]), np.linalg.norm(pts[2]-pts[1]))))
        if min(w,h) < 2 or max(w,h) > 20000:
            raise ValueError("Invalid rectification dimensions")
        dst = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        rgb = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(pts, dst), (w,h))
    if roi:
        x,y,w,h = map(int,json.loads(roi))
        if min(x,y)<0 or min(w,h)<2 or x+w>rgb.shape[1] or y+h>rgb.shape[0]:
            raise ValueError("ROI outside image; use post-rectification coordinates")
        rgb = rgb[y:y+h,x:x+w]
    return rgb

def preprocess(rgb, size=128):
    """Resize before Lab processing; CLAHE and Gaussian sigma are explicit defaults."""
    rgb = cv2.resize(rgb,(size,size),interpolation=cv2.INTER_AREA if max(rgb.shape[:2])>size else cv2.INTER_LINEAR)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(l)
    l = np.uint8(np.clip(255*(l.astype(np.float32)/255)**.9,0,255))
    rgb = cv2.cvtColor(cv2.merge([l,a,b]),cv2.COLOR_LAB2RGB)
    rgb = cv2.bilateralFilter(rgb,9,75,75)
    blur = cv2.GaussianBlur(rgb,(0,0),1.0)
    return cv2.addWeighted(rgb,1.5,blur,-.5,0)

def measure(reference_mm, reference_px, object_px):
    vals = np.asarray([reference_mm,reference_px,object_px],float)
    if not np.isfinite(vals).all() or min(vals)<=0:
        raise ValueError("Positive finite reference and object lengths required")
    return float(vals[0]/vals[1]), float(vals[2]*vals[0]/vals[1])
