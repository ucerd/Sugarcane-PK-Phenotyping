"""Command-line entry points for the complete benchmark."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import numpy as np
import pandas as pd
from .data import read_manifest, hash_file, resolve, CLASSES

def paths(args):
    root=Path(args.data_root).resolve()
    return root, Path(args.out_dir).resolve()

def prepare_cmd(args):
    root,out=paths(args)
    out.mkdir(parents=True,exist_ok=True)
    target=out/"split_manifest.csv"
    if target.exists() and not args.overwrite:
        raise ValueError(f"{target} exists. Use another output directory or --overwrite intentionally.")
    from .paper import prepare_paper
    prepare_paper(root,args.manifest,out,args.protocol,args.seed,args.strict_paper)

def load_split(out):
    p=out/"split_manifest.csv"
    if not p.is_file():
        raise ValueError("Run prepare first")
    return pd.read_csv(p,dtype=str,keep_default_na=False)

def extract_cmd(args):
    from .features import extract
    root,out=paths(args)
    df=load_split(out)
    for row in df.itertuples():
        if hash_file(resolve(root,row.relative_path))!=row.sha256:
            raise ValueError(f"Source image changed after prepare: {row.relative_path}")
    target=out/"features.npz"
    if target.exists() and not args.overwrite:
        raise ValueError("Feature cache already exists; use --overwrite to regenerate")
    f=extract(root,df,size=args.size,lbp_grid=args.lbp_grid,deep=not args.handcrafted_only,
              batch_size=args.batch_size,device=args.device,raw=args.raw)
    np.savez(target,**f,paths=df.relative_path.to_numpy(dtype=str))
    info=dict(protocol=df.protocol.iloc[0],profile="dimension_matched_reconstruction",manifest_sha256=hash_file(out/"split_manifest.csv"),features_sha256=hash_file(target),
              handcrafted_size=args.size,lbp_grid=args.lbp_grid,raw=args.raw,deep=not args.handcrafted_only,
              resnet_weights="IMAGENET1K_V1" if not args.handcrafted_only else None,
              n_images=len(df),dimensions={k:v.shape[1] for k,v in f.items()})
    (out/"features_metadata.json").write_text(json.dumps(info,indent=2)+"\n")

def benchmark_cmd(args):
    from .paper import run_holdout
    _,out=paths(args)
    df=load_split(out)
    meta=json.loads((out/"features_metadata.json").read_text())
    if meta["manifest_sha256"]!=hash_file(out/"split_manifest.csv") or meta["features_sha256"]!=hash_file(out/"features.npz"):
        raise ValueError("Feature cache is not consistent with split manifest and metadata; re-extract.")
    with np.load(out/"features.npz",allow_pickle=False) as cache:
        if not np.array_equal(cache["paths"],df.relative_path.to_numpy()):
            raise ValueError("Cached features are not aligned to the manifest")
        features={k:cache[k] for k in cache.files if k!="paths"}
    results_dir=out/"results"
    if results_dir.exists():
        if not args.overwrite: raise ValueError("Results directory exists. Use a fresh output path.")
        import shutil
        shutil.rmtree(results_dir)
    results_dir.mkdir(exist_ok=True)
    versions={}
    for name in ("numpy","scipy","pandas","scikit-learn","scikit-image","opencv-python-headless","torch","torchvision","matplotlib"):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    (results_dir/"run_metadata.json").write_text(json.dumps(dict(features=meta,seed=args.seed,protocol=df.protocol.iloc[0],folds=0,bootstrap_repetitions=args.bootstrap,
        individual_pca_variance=args.variance,python=platform.python_version(),versions=versions,classes=CLASSES),indent=2)+"\n")
    result=run_holdout(df,features,results_dir,args.seed,args.variance,args.bootstrap)
    print(result[["representation","classifier","accuracy_percent","macro_f1"]].to_string(index=False))

def audit_cmd(args):
    from .audit import audit
    root,out=paths(args)
    audit(root,read_manifest(root,args.manifest),out/"audit",args.hamming)

def all_cmd(args):
    prepare_cmd(args)
    extract_cmd(args)
    benchmark_cmd(args)

def measure_cmd(args):
    from .preprocess import measure
    scale,length=measure(args.reference_mm,args.reference_px,args.object_px)
    print(json.dumps({"mm_per_pixel":scale,"object_mm":length},indent=2))

def visualize_cmd(args):
    from .visualize import visualize
    _,out=paths(args)
    df=load_split(out)
    meta=json.loads((out/"features_metadata.json").read_text())
    if meta["manifest_sha256"]!=hash_file(out/"split_manifest.csv") or meta["features_sha256"]!=hash_file(out/"features.npz"):
        raise ValueError("Feature cache does not match the manifest")
    with np.load(out/"features.npz",allow_pickle=False) as cache:
        from .paper import split_col
        df["split"]=df[split_col(args.representation)]
        visualize(df,cache[args.representation],out/"visualizations",args.seed,args.umap,args.representation)

def descriptor_cmd(args):
    from .visualize import descriptor_figure
    descriptor_figure(args.image,args.output,args.size)

def compare_cmd(args):
    measured=pd.read_csv(args.results)
    reference=pd.read_csv(args.reference)
    keys=["representation","classifier"]
    fields=["accuracy_percent","macro_precision","macro_recall","macro_f1"]
    joined=reference[keys+fields].merge(measured[keys+fields],on=keys,how="left",
                                      suffixes=("_paper","_run"),validate="one_to_one")
    for field in fields:
        joined[field+"_delta"]=joined[field+"_run"]-joined[field+"_paper"]
    dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    joined.to_csv(dest,index=False)
    print(joined[keys+["accuracy_percent_paper","accuracy_percent_run","accuracy_percent_delta"]].to_string(index=False))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    def common(s):
        s.add_argument("--data-root",default=os.getenv("SUGARCANE_PK_ROOT"))
        s.add_argument("--out-dir",default="outputs")
    def prep(s):
        s.add_argument("--manifest",help="Defaults to DATA_ROOT/metadata/samples.csv")
        s.add_argument("--strict-paper",action="store_true",help="Enforce original raw archive class counts before curation")
        s.add_argument("--protocol",choices=["historical","validation"],default="validation",help="Historical unfiltered reconstruction or exact-hash-controlled common holdout")
        s.add_argument("--new-split",action="store_true",help=argparse.SUPPRESS)
    def extraction(s):
        s.add_argument("--size",type=int,default=64,choices=[64])
        s.add_argument("--lbp-grid",type=int,default=1,choices=[1])
        s.add_argument("--batch-size",type=int,default=32)
        s.add_argument("--device",default="auto")
        s.add_argument("--handcrafted-only",action="store_true")
        s.add_argument("--raw",action="store_true",help="Optional no-enhancement ablation")
    def benchmark(s):
        s.add_argument("--bootstrap",type=int,default=10000)
        s.add_argument("--folds",type=int,default=0,help=argparse.SUPPRESS)
        s.add_argument("--variance",type=float,default=.95)
        
    def seed(s): s.add_argument("--seed",type=int,default=42)
    def overwrite(s): s.add_argument("--overwrite",action="store_true")
    s=sub.add_parser("audit",help="Flag blur, exposure and duplicates");common(s);s.add_argument("--manifest");s.add_argument("--hamming",type=int,default=5);s.set_defaults(func=audit_cmd)
    s=sub.add_parser("prepare",help="Create and persist the locked split");common(s);prep(s);seed(s);overwrite(s);s.set_defaults(func=prepare_cmd)
    s=sub.add_parser("extract",help="Compute and cache feature vectors");common(s);extraction(s);overwrite(s);s.set_defaults(func=extract_cmd)
    s=sub.add_parser("benchmark",help="Single 70:30 hold-out evaluation");common(s);benchmark(s);seed(s);overwrite(s);s.set_defaults(func=benchmark_cmd)
    s=sub.add_parser("run",help="Prepare, extract, benchmark");common(s);prep(s);extraction(s);benchmark(s);seed(s);overwrite(s);s.set_defaults(func=all_cmd)
    s=sub.add_parser("visualize",help="Development-fit PCA and optional UMAP");common(s);seed(s);s.add_argument("--representation",default="ResNet-50");s.add_argument("--umap",action="store_true");s.set_defaults(func=visualize_cmd)
    s=sub.add_parser("measure",help="Scale-normalized measurement for coplanar, rectified reference");s.add_argument("--reference-mm",type=float,required=True);s.add_argument("--reference-px",type=float,required=True);s.add_argument("--object-px",type=float,required=True);s.set_defaults(func=measure_cmd)
    s=sub.add_parser("descriptor-figure",help="Original image and HOG/LBP/SFTA-style visualizations");s.add_argument("--image",required=True);s.add_argument("--output",required=True);s.add_argument("--size",type=int,default=64);s.set_defaults(func=descriptor_cmd)
    s=sub.add_parser("compare",help="Compare actual metrics against reference table");s.add_argument("--results",required=True);s.add_argument("--reference",default="reference/paper_table5.csv");s.add_argument("--output",required=True);s.set_defaults(func=compare_cmd)
    a=p.parse_args(argv)
    if a.command in ("audit","prepare","extract","run") and not a.data_root: p.error("--data-root or SUGARCANE_PK_ROOT is required")
    if a.command in ("benchmark","visualize") and not a.data_root: a.data_root="."
    if hasattr(a,"variance") and not 0<a.variance<1: p.error("--variance must be between 0 and 1")
    if hasattr(a,"folds") and a.folds!=0: p.error("The original paper uses no CV; omit --folds")
    if hasattr(a,"bootstrap") and a.bootstrap<0:p.error("--bootstrap cannot be negative")
    if hasattr(a,"batch_size") and a.batch_size<1: p.error("--batch-size must be positive")
    a.func(a)

if __name__=="__main__": main()
