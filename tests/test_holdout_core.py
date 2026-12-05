"""Core tests that do not require GPU or image processing toolboxes."""
import tempfile,unittest,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sugarcane.data import CLASSES,REPRESENTATIONS
from sugarcane.paper import prepare_paper,run_holdout,split_col,bootstrap,build_transform
class HoldoutCore(unittest.TestCase):
    def test_full_matrix_both_protocols(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); rng=np.random.default_rng(4);rows=[]
            for i,label in enumerate(CLASSES):
                for j in range(16):
                    name=f"{i}_{j:02}.png"
                    Image.fromarray(rng.integers(0,256,(12,12,3),dtype=np.uint8)).save(root/name)
                    rows.append(dict(relative_path=name,variety=label,feature_type="bud"))
            shutil.copyfile(root/"0_00.png",root/"same.png");rows.append(dict(relative_path="same.png",variety=CLASSES[0],feature_type="bud"))
            shutil.copyfile(root/"1_00.png",root/"conflict.png");rows.append(dict(relative_path="conflict.png",variety=CLASSES[2],feature_type="bud"))
            m=root/"m.csv";pd.DataFrame(rows).to_csv(m,index=False)
            for protocol,N in [("historical",82),("validation",79)]:
                out=root/protocol; d=prepare_paper(root,m,out,protocol)
                self.assertEqual(len(d),N)
                if protocol=="validation":
                    self.assertFalse(d.sha256.duplicated().any())
                    self.assertTrue((d.split_HOG==d.split_ResNet50).all())
                else:self.assertFalse((d.split_HOG==d.split_ResNet50).all())
                dims=[1764,59,24,1847,2048]
                f={k:rng.normal(size=(N,j)).astype("float32") for k,j in zip(REPRESENTATIONS,dims)}
                f["HOG+LBP+SFTA"]=np.concatenate([f["HOG"],f["LBP"],f["SFTA"]],axis=1)
                res=run_holdout(d,f,out/"results",boot=30)
                self.assertEqual(len(res),15)
                self.assertEqual(set(res.n_test),{int(.3*N)})
                self.assertEqual(set(res.loc[res.representation.isin(["HOG+LBP+SFTA","ResNet-50"]),"pca_components"]),{32})
                pred=pd.read_csv(out/"results/resnet50_lda/predictions.csv")
                self.assertEqual(len(pred),int(.3*N))
                self.assertEqual(set(pred.relative_path),set(d.loc[d[split_col("ResNet-50")]=="test","relative_path"]))
                self.assertTrue((out/"results/view_metrics.csv").is_file())
    def test_bootstrap_and_training_only(self):
        c=np.eye(5,dtype=int)*10
        np.testing.assert_allclose(bootstrap(c,42,50),[100,100,1,1])
        x=np.random.default_rng(1).normal(size=(50,40))
        t=build_transform("ResNet-50",x);t.fit(x)
        self.assertEqual(t["pca"].n_components_,32)
        np.testing.assert_allclose(t["scale"].mean_,x.mean(0))
if __name__=="__main__":unittest.main()
