"""Manifest validation and reproducible image-level split."""
import hashlib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["CP77-400", "CPF-237", "CPF-250", "CPF-251", "CPF-253"]
REPRESENTATIONS = ("HOG","LBP","SFTA","HOG+LBP+SFTA","ResNet-50")
PAPER_COUNTS = dict(zip(CLASSES, [1558, 1699, 1560, 1531, 1013]))
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def resolve(root, relative):
    root = Path(root).resolve()
    p = (root / str(relative)).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"Missing or unsafe image path: {relative}")
    return p

def read_manifest(root, manifest=None):
    manifest = Path(manifest) if manifest else Path(root) / "metadata/samples.csv"
    df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if not {"relative_path", "variety"} <= set(df):
        raise ValueError("Manifest needs relative_path and variety columns")
    df["relative_path"] = df.relative_path.str.replace("\\", "/", regex=False)
    df["variety"] = df.variety.str.strip()
    if set(df.variety) != set(CLASSES):
        raise ValueError(f"Expected exactly {CLASSES}; found {sorted(set(df.variety))}")
    df = df.sort_values("relative_path").reset_index(drop=True)
    paths = [resolve(root, p) for p in df.relative_path]
    if len(set(paths)) != len(paths):
        raise ValueError("Repeated image paths in manifest")
    if any(p.suffix.lower() not in IMAGE_SUFFIXES for p in paths):
        raise ValueError("Manifest includes unsupported file types")
    return df

def hash_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()

def prepare(root, manifest, out, seed=42, test_size=.30, strict=False, new_split=False):
    df = read_manifest(root, manifest)
    # Recompute actual hashes, not just metadata claims.
    df["sha256"] = [hash_file(resolve(root, p)) for p in df.relative_path]
    duplicate = df[df.sha256.duplicated(keep=False)]
    if len(duplicate):
        raise ValueError(f"{len(duplicate)} rows share exact image content. Review and curate before splitting (run audit).")
    counts = df.variety.value_counts().to_dict()
    if counts != PAPER_COUNTS:
        message = f"Corpus differs from paper counts: {counts}; expected {PAPER_COUNTS}"
        if strict:
            raise ValueError(message)
        print("WARNING:", message)
    if "split" in df and not new_split:
        df["split"] = df.split.str.strip().str.lower().replace({"train":"development", "dev":"development", "val":"development", "validation":"development"})
        if set(df.split) != {"development", "test"}:
            raise ValueError("Existing split must contain development/train and test; use --new-split only intentionally.")
    else:
        dev, test = train_test_split(df.index, test_size=test_size, stratify=df.variety, random_state=seed)
        df["split"] = "development"
        df.loc[test, "split"] = "test"
    for s in ["development", "test"]:
        if set(df.loc[df.split == s,"variety"]) != set(CLASSES):
            raise ValueError(f"Missing classes in {s}")
    if strict:
        if abs((df.split == "test").mean() - test_size) > 1/len(df):
            raise ValueError("Strict paper mode expects 30% test data")
        for label, group in df.groupby("variety"):
            if abs((group.split == "test").sum() - test_size * len(group)) > 1:
                raise ValueError(f"Non-stratified split for {label}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(pd.crosstab(df.variety, df.split).to_string())
    return df
