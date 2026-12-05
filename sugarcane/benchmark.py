"""Classifier and evaluation helpers for the single-holdout benchmark."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from .data import CLASSES

def pipeline(name, variance=.95, seed=42):
    classifiers={
        "SVM":LinearSVC(C=1.,dual="auto",max_iter=20000,random_state=seed),
        "KNN":KNeighborsClassifier(n_neighbors=5,metric="cosine",algorithm="brute"),
        "LDA":LinearDiscriminantAnalysis(solver="svd")}
    return Pipeline([("scale",StandardScaler()),("pca",PCA(n_components=variance,svd_solver="full")),
                     ("classifier",classifiers[name])])

def safe_name(rep, clf):
    return rep.lower().replace("+","_").replace("-","") + "_" + clf.lower()

def scores(model,X):
    clf=model[-1]
    z=model[:-1].transform(X)
    raw=clf.predict_proba(z) if hasattr(clf,"predict_proba") else clf.decision_function(z)
    return np.asarray(raw)[:,[list(clf.classes_).index(c) for c in range(len(CLASSES))]]

def evaluate(y,pred):
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=range(len(CLASSES)),zero_division=0)
    return {"accuracy_percent":100*accuracy_score(y,pred),"macro_precision":p.mean(),"macro_recall":r.mean(),
            "macro_f1":f.mean()},pd.DataFrame({"class":CLASSES,"precision":p,"recall":r,"f1":f,"support":s})

def plot_confusion(c,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm=np.divide(c,c.sum(axis=1,keepdims=True),out=np.zeros_like(c,dtype=float),where=c.sum(axis=1,keepdims=True)>0)*100
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for values,ax,title,fmt in [(c,axes[0],"Counts","d"),(norm,axes[1],"Row-normalized (%)",".1f")]:
        im=ax.imshow(values,cmap="Blues")
        for i,j in np.ndindex(c.shape):
            ax.text(j,i,format(values[i,j],fmt),ha="center",va="center",color="white" if values[i,j]>values.max()/2 else "black",fontsize=9)
        ax.set(xticks=range(len(CLASSES)),yticks=range(len(CLASSES)),xticklabels=CLASSES,yticklabels=CLASSES,xlabel="Predicted",ylabel="Actual",title=title)
        ax.tick_params(axis="x",rotation=45); fig.colorbar(im,ax=ax,shrink=.7)
    fig.savefig(out,dpi=200); plt.close(fig)

def plot_roc(records,y,out):
    import matplotlib.pyplot as plt
    grid=np.linspace(0,1,1001)
    fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
    auc_rows=[]
    for name,score in records:
        curves=[]; areas=[]
        for c,label in enumerate(CLASSES):
            fpr,tpr,_=roc_curve(y==c,score[:,c])
            t=np.interp(grid,fpr,tpr); t[0]=0.; t[-1]=1.
            curves.append(t); areas.append(auc(fpr,tpr))
            auc_rows.append({"configuration":name,"class":label,"auc":areas[-1]})
        mean=float(np.mean(areas))
        auc_rows.append({"configuration":name,"class":"macro","auc":mean})
        ax.plot(grid,np.mean(curves,axis=0),label=f"{name} ({mean:.3f})")
    ax.plot([0,1],[0,1],"k--",alpha=.5)
    ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Macro-average one-vs-rest ROC")
    ax.legend(fontsize=8); fig.savefig(out/"roc_comparison.png",dpi=200);plt.close(fig)
    pd.DataFrame(auc_rows).to_csv(out/"roc_auc.csv",index=False)
