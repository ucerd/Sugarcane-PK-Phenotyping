"""Quality flags and duplicate candidates; human review determines exclusion."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from .data import hash_file, resolve
from .preprocess import read_rgb

def phash(gray):
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    coeff=cv2.dct(small)[:8,:8].ravel()
    bits=coeff>np.median(coeff[1:])
    bits[0]=False
    return int.from_bytes(np.packbits(bits).tobytes(),"big")

def audit(root, df, out, threshold=5):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for row in df.itertuples():
        p=resolve(root,row.relative_path)
        gray=cv2.cvtColor(read_rgb(p),cv2.COLOR_RGB2GRAY)
        blur=float(cv2.Laplacian(gray,cv2.CV_64F).var())
        mean=float(gray.mean())
        rows.append(dict(relative_path=row.relative_path,variety=row.variety,sha256=hash_file(p),
                         phash=f"{phash(gray):016x}",laplacian_variance=blur,mean_gray=mean,
                         blur_flag=blur<120,exposure_flag=mean<40 or mean>210))
    report=pd.DataFrame(rows)
    report["exact_duplicate"]=report.sha256.duplicated(keep=False)
    report.to_csv(out/"quality_flags.csv",index=False)
    # Vectorized blockwise Hamming distances; includes cross-label candidates.
    hashes=np.asarray([int(x,16) for x in report.phash],dtype=np.uint64)
    lut=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
    with open(out/"duplicate_candidates.csv","w",newline="") as f:
        import csv
        w=csv.writer(f); w.writerow(["path_a","path_b","variety_a","variety_b","hamming","exact"])
        for i in range(len(hashes)):
            d=np.bitwise_xor(hashes[i],hashes[i+1:])
            counts=lut[d.view(np.uint8).reshape(-1,8)].sum(axis=1)
            exact=(report.sha256.iloc[i+1:].to_numpy()==report.sha256.iloc[i])
            for off in np.flatnonzero((counts<=threshold)|exact):
                j=i+1+off
                w.writerow([report.relative_path[i],report.relative_path[j],report.variety[i],report.variety[j],int(counts[off]),bool(exact[off])])
    print(f"Quality report and duplicate candidates: {out}. Review manually before splitting.")
