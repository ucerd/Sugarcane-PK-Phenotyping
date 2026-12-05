"""Paper-aligned holdout reconstructions and separate exact-hash-controlled validation."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix
from .data import CLASSES, PAPER_COUNTS, read_manifest, hash_file, resolve
from .data import REPRESENTATIONS
from .benchmark import pipeline, evaluate, safe_name, plot_confusion, scores, plot_roc

def split_col(rep):
    return "split_"+rep.replace("+","_").replace("-","")

def assign(df,seed,test_fraction=.30):
    # Historical 7,361 -> 2,208, not ceil(0.30*7361)=2,209.
    n=int(np.floor(test_fraction*len(df)))
    train,test=train_test_split(np.arange(len(df)),test_size=n,stratify=df.variety,random_state=seed)
    a=np.full(len(df),"development",dtype=object); a[test]="test"
    return a

def prepare_paper(root,manifest,out,protocol="validation",seed=42,strict=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df=read_manifest(root,manifest)
    if strict and df.variety.value_counts().to_dict()!=PAPER_COUNTS:
        raise ValueError("Raw archive counts differ from 7,361-image V1 manifest")
    df["sha256"]=[hash_file(resolve(root,p)) for p in df.relative_path]
    if "hash_sha256" in df:
        known=df.hash_sha256.str.strip().str.lower().ne("")
        if (df.loc[known,"hash_sha256"].str.strip().str.lower()!=df.loc[known,"sha256"]).any():
            raise ValueError("Recorded SHA-256 mismatch: verify source files before evaluation")
    if "split" in df:df=df.rename(columns={"split":"deposited_split"})
    conflicting=df.groupby("sha256").variety.transform("nunique")>1
    repeat=df.sha256.duplicated(keep=False)
    first=~df.sha256.duplicated(keep="first")
    df["curation_decision"]=np.where(conflicting,"exclude_conflicting_label_hash",np.where(first,"retain","exclude_same_label_repeated_hash"))
    if protocol=="historical":
        df["curation_decision"]="retain_historical_unfiltered"
    df["duplicate_hash_group"]=repeat
    df["conflicting_label_hash"]=conflicting
    df.to_csv(out/"curation_log.csv",index=False)
    if protocol=="validation":
        df=df.loc[df.curation_decision=="retain"].copy().reset_index(drop=True)
    if set(df.variety)!=set(CLASSES):raise ValueError("Curation removed a class")
    df["protocol"]=protocol
    if protocol=="validation":
        df["split"]=assign(df,seed)
        for rep in REPRESENTATIONS:df[split_col(rep)]=df.split
    elif protocol=="historical":
        for i,rep in enumerate(REPRESENTATIONS):df[split_col(rep)]=assign(df,seed+i)
        df["split"]=df[split_col("HOG+LBP+SFTA")] # default for plotting only
    else:raise ValueError("Unknown protocol")
    df.to_csv(out/"split_manifest.csv",index=False)
    records=[]
    for rep in REPRESENTATIONS:
        col=split_col(rep); tr=df[col]=="development";te=df[col]=="test"
        overlap=set(df.loc[tr,"sha256"])&set(df.loc[te,"sha256"])
        if protocol=="validation" and overlap:raise AssertionError("Hash overlap")
        records.append(dict(representation=rep,n_train=int(tr.sum()),n_test=int(te.sum()),cross_partition_hashes=len(overlap)))
    pd.DataFrame(records).to_csv(out/"split_audit.csv",index=False)
    (out/"partition_metadata.json").write_text(json.dumps(dict(protocol=protocol,seed=seed,raw_count=len(conflicting),retained_count=len(df),historical_exact_reproduction=False,group_disjoint=False),indent=2)+"\n")
    return df

def build_transform(rep,X,individual_pca=.95):
    target=32 if rep in ("HOG+LBP+SFTA","ResNet-50") else individual_pca
    if isinstance(target,int):target=min(target,X.shape[0]-1,X.shape[1])
    return Pipeline([("scale",StandardScaler()),("pca",PCA(n_components=target,svd_solver="full"))])

def bootstrap(c,seed=42,n=10000):
    if n<=0:return [np.nan]*4
    a=np.random.default_rng(seed).multinomial(int(c.sum()),c.ravel()/c.sum(),size=n).reshape(n,*c.shape)
    tp=np.diagonal(a,axis1=1,axis2=2)
    den=a.sum(axis=1)+a.sum(axis=2)
    f=np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den!=0).mean(axis=1)
    acc=tp.sum(axis=1)/c.sum()*100
    return [*np.quantile(acc,[.025,.975]),*np.quantile(f,[.025,.975])]

def run_holdout(df,features,out,seed=42,individual_pca=.95,boot=10000):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    y=df.variety.map(CLASSES.index).to_numpy()
    results=[]; views=[]
    protocol=df.protocol.iloc[0]
    if protocol not in ("validation","historical") or not df.protocol.eq(protocol).all():raise ValueError("Invalid protocol")
    if df.relative_path.duplicated().any():raise ValueError("Repeated manifest paths")
    if protocol=="validation" and df.sha256.duplicated().any():raise ValueError("Validation manifest must contain one row per exact hash")
    for rep,X in features.items():
        if rep not in REPRESENTATIONS or X.ndim!=2 or len(X)!=len(df) or not np.isfinite(X).all():raise ValueError(f"Invalid matrix {rep}")
        col=split_col(rep);tr=df[col].eq("development").to_numpy();te=df[col].eq("test").to_numpy()
        if set(y[tr])!=set(range(5)) or set(y[te])!=set(range(5)):raise ValueError("Missing class")
        if protocol=="validation" and (not np.array_equal(df[col],df.split) or bool(set(df.loc[tr,"sha256"])&set(df.loc[te,"sha256"]))):raise ValueError("Invalid common partition")
        if tr.sum()<5:raise ValueError("KNN requires at least five training rows")
        transform=build_transform(rep,X[tr],individual_pca)
        z=transform.fit_transform(X[tr]);pca=transform["pca"]
        for clf in ("SVM","KNN","LDA"):
            est=pipeline(clf,seed=seed)[-1];est.fit(z,y[tr])
            model=Pipeline(transform.steps+[("classifier",est)])
            pred=model.predict(X[te]);score=scores(model,X[te])
            m,per=evaluate(y[te],pred);c=confusion_matrix(y[te],pred,labels=range(5))
            ci=bootstrap(c,seed,boot)
            dest=out/safe_name(rep,clf);dest.mkdir(exist_ok=True)
            results.append(dict(protocol=protocol,representation=rep,classifier=clf,**m,n_train=int(tr.sum()),n_test=int(te.sum()),raw_dimensions=X.shape[1],pca_components=pca.n_components_,pca_variance_retained=float(pca.explained_variance_ratio_.sum()),accuracy_ci_low=ci[0],accuracy_ci_high=ci[1],macro_f1_ci_low=ci[2],macro_f1_ci_high=ci[3]))
            pd.DataFrame(c,index=CLASSES,columns=CLASSES).to_csv(dest/"confusion_counts.csv",index_label="actual")
            pd.DataFrame(c/c.sum(1,keepdims=True)*100,index=CLASSES,columns=CLASSES).to_csv(dest/"confusion_normalized_percent.csv",index_label="actual")
            plot_confusion(c,dest/"confusion.png");per.to_csv(dest/"class_metrics.csv",index=False)
            plot_roc([(f"{rep}-{clf}",score)],y[te],dest)
            p=df.loc[te,[k for k in ("sample_id","relative_path","variety","feature_type","sha256") if k in df]].copy()
            p["prediction"]=np.asarray(CLASSES)[pred]
            for i,label in enumerate(CLASSES):p["score_"+label]=score[:,i]
            p.to_csv(dest/"predictions.csv",index=False)
            joblib.dump(model,dest/"pipeline.joblib")
            if "feature_type" in p:
                for view,q in p.groupby("feature_type"):
                    a=q.variety.to_numpy();b=q.prediction.to_numpy()
                    views.append(dict(representation=rep,classifier=clf,feature_type=view,n=len(q),n_true_classes=len(set(a)),accuracy_percent=100*np.mean(a==b)))
    result=pd.DataFrame(results)
    result.to_csv(out/"table5_all_results.csv",index=False)
    result.sort_values(["accuracy_percent","macro_f1"],ascending=False).drop_duplicates("representation").to_csv(out/"table4_descriptive_test_best.csv",index=False)
    if views:pd.DataFrame(views).to_csv(out/"view_metrics.csv",index=False)
    return result
