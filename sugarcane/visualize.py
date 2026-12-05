"""Generate a Fig. 22-style visualization; no fitting to held-out test data."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from .data import CLASSES

def visualize(df,X,out,seed=42,with_umap=False,representation="ResNet-50"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    dev=df.split.to_numpy()=="development"
    X=StandardScaler().fit_transform(X[dev])
    y=df.variety.to_numpy()[dev]
    pca=PCA(n_components=min(30,min(X.shape)),svd_solver="full").fit(X)
    Z=pca.transform(X)
    fig,axes=plt.subplots(1,3 if with_umap else 2,figsize=(15 if with_umap else 10,4.5),layout="constrained")
    axes[0].bar(np.arange(1,len(pca.explained_variance_ratio_)+1),100*pca.explained_variance_ratio_)
    axes[0].set(title="PCA scree (development)",xlabel="Component",ylabel="Explained variance (%)")
    def scatter(ax,z,title):
        for c in CLASSES:
            m=y==c;ax.scatter(z[m,0],z[m,1],s=8,alpha=.65,label=c)
        ax.set(title=title);ax.legend(fontsize=7)
    scatter(axes[1],Z,"PCA projection")
    if with_umap:
        from umap import UMAP
        U=UMAP(n_components=2,random_state=seed).fit_transform(Z)
        scatter(axes[2],U,"UMAP embedding")
    fig.suptitle(representation);fig.savefig(out/"feature_space.png",dpi=200);plt.close(fig)

def descriptor_figure(image, output, size=64):
    """Fig. 14–21-style illustration; threshold masks are visualization only."""
    from skimage.feature import hog
    from skimage.exposure import rescale_intensity
    from .preprocess import read_rgb, preprocess
    from .features import sfta_masks, lbp_codes
    import cv2
    if size<16 or size%8:
        raise ValueError("size must be a multiple of 8 >=16")
    original=read_rgb(image)
    rgb=preprocess(original,size)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    _,hog_image=hog(gray,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),
                    block_norm="L2-Hys",visualize=True)
    lbp=lbp_codes(gray)
    bands=np.stack(sfta_masks(gray)).sum(axis=0)
    fig,axes=plt.subplots(1,4,figsize=(12,3.5),layout="constrained")
    for ax,array,title,cmap in zip(axes,[original,rescale_intensity(hog_image),lbp,bands],
                                  ["Original","HOG","Uniform LBP","SFTA threshold masks"],[None,"gray","viridis","magma"]):
        ax.imshow(array,cmap=cmap);ax.set_title(title);ax.axis("off")
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=200);plt.close(fig)
