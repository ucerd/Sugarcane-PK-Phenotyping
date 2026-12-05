import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sugarcane.data import CLASSES, prepare
from sugarcane.preprocess import measure, preprocess, geometry
from sugarcane.features import handcrafted, sfta
from sugarcane.audit import phash
from sugarcane.cli import main
from sugarcane.benchmark import evaluate

class Tests(unittest.TestCase):
    def test_metrics(self):
        m,c=evaluate([0,0,1,2,3,4],[0,1,1,2,3,4])
        self.assertAlmostEqual(m["accuracy_percent"],100*5/6)
        self.assertAlmostEqual(c.loc[0,"precision"],1)
        self.assertAlmostEqual(c.loc[0,"recall"],.5)
    def test_features(self):
        rng=np.random.default_rng(1)
        a=rng.integers(0,256,(64,64,3),dtype=np.uint8)
        p=preprocess(a,32)
        h,l,s=handcrafted(p)
        self.assertEqual((len(h),len(l),len(s)),(324,59,24))
        self.assertAlmostEqual(float(l.sum()),1.,places=5)
        self.assertTrue(np.isfinite(sfta(np.zeros((32,32),np.uint8))).all())
        self.assertEqual(phash(a[:,:,0]),phash(a[:,:,0]))
        self.assertEqual(geometry(a,{"roi":"[1,1,10,12]"}).shape,(12,10,3))
        self.assertEqual(measure(20,100,30),(.2,6.))
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"dataset"; (root/"metadata").mkdir(parents=True)
            rows=[]; rng=np.random.default_rng(42)
            for i,label in enumerate(CLASSES):
                for j in range(10):
                    a=rng.integers(0,100,(40,40,3),dtype=np.uint8)
                    a[:,:,i%3]=np.clip(a[:,:,i%3].astype(int)+i*25,0,255)
                    a[(i+1)*4:(i+1)*4+4,:,0]=200
                    name=f"{i}_{j}.png";Image.fromarray(a).save(root/name)
                    rows.append({"relative_path":name,"variety":label})
            pd.DataFrame(rows).to_csv(root/"metadata/samples.csv",index=False)
            out=Path(td)/"out"
            main(["run","--data-root",str(root),"--out-dir",str(out),"--handcrafted-only","--bootstrap","50"])
            df=pd.read_csv(out/"results/table5_all_results.csv")
            self.assertEqual(len(df),12)
            self.assertTrue((df.n_test==15).all())
            self.assertEqual(set(df.protocol),{"validation"})
            self.assertEqual(df[df.representation=="HOG"].raw_dimensions.unique().tolist(),[1764])
            self.assertEqual(df[df.representation=="HOG+LBP+SFTA"].pca_components.unique().tolist(),[32])
            self.assertTrue((out/"results/lbp_knn/confusion.png").is_file())
            main(["visualize","--out-dir",str(out),"--representation","LBP"])
            main(["audit","--data-root",str(root),"--out-dir",str(out)])
            self.assertTrue((out/"audit/duplicate_candidates.csv").is_file())
            main(["descriptor-figure","--image",str(root/"0_0.png"),"--output",str(out/"descriptors.png"),"--size","32"])
            self.assertTrue((out/"descriptors.png").is_file())
            reference=Path(__file__).resolve().parents[1]/"reference/paper_table5.csv"
            main(["compare","--results",str(out/"results/table5_all_results.csv"),"--reference",str(reference),"--output",str(out/"compare.csv")])
            c=pd.read_csv(out/"compare.csv")
            self.assertEqual(len(c),15)
            self.assertEqual(c.accuracy_percent_run.isna().sum(),3)
    def test_paper_protocols(self):
        from sugarcane.paper import prepare_paper,split_col
        import shutil
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rows=[];rng=np.random.default_rng(91)
            for i,c in enumerate(CLASSES):
                for j in range(12):
                    name=f"{i}_{j:02}.png"
                    Image.fromarray(rng.integers(0,256,(16,16,3),dtype=np.uint8)).save(root/name)
                    rows.append({"relative_path":name,"variety":c})
            shutil.copyfile(root/"0_00.png",root/"repeat.png")
            rows.append({"relative_path":"repeat.png","variety":CLASSES[0]})
            shutil.copyfile(root/"1_00.png",root/"conflict.png")
            rows.append({"relative_path":"conflict.png","variety":CLASSES[2]})
            m=root/"m.csv";pd.DataFrame(rows).to_csv(m,index=False)
            v=prepare_paper(root,m,root/"v","validation")
            self.assertEqual(len(v),59)
            self.assertFalse(v.sha256.duplicated().any())
            for rep in ("HOG","LBP","SFTA","HOG+LBP+SFTA","ResNet-50"):
                self.assertTrue((v[split_col(rep)]==v.split).all())
            h=prepare_paper(root,m,root/"h","historical")
            self.assertEqual(len(h),62)
            self.assertEqual((h.split=="test").sum(),18)
            self.assertFalse((h.split_HOG==h.split_LBP).all())
            self.assertTrue(h.sha256.duplicated().any())
    def test_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rows=[]
            for i,c in enumerate(CLASSES):
                name=f"{i}.png";Image.new("RGB",(16,16)).save(root/name)
                rows.append({"relative_path":name,"variety":c})
            m=root/"m.csv";pd.DataFrame(rows).to_csv(m,index=False)
            with self.assertRaisesRegex(ValueError,"exact image content"):
                prepare(root,m,root/"split.csv")

if __name__=="__main__": unittest.main()
