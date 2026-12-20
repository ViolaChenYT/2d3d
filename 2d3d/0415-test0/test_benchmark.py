"""Geometry sanity checks and regression checks against the saved benchmark."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import map_coordinates
from eval_coords import (BASE,DATA,ROOT,REAL,SIM,OFFSET,PITCH,METHODS,ep,geometry,
                         interpolate,inputs,tre)
from run_sitk import sitk,dense

class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.q=ep.plane_coords((8,10),[3.5,4.5,4],np.eye(3))

    def test_plane(self):
        got=geometry(self.q,self.q)
        for k in ['angle_deg','offset_vox','mean','median','p95','maximum','fold_pct','bend']:
            self.assertAlmostEqual(got[k],0.)
        self.assertAlmostEqual(geometry(self.q+[0,0,2],self.q)['offset_vox'],2.)
        q=self.q.copy()
        q[3:5]=q[3:5][::-1]
        self.assertAlmostEqual(geometry(q)['fold_pct'],100/7)

    def test_subpixel(self):
        rc=np.array([[1.25,4.5],[-.1,2]])
        got=interpolate(self.q,rc)
        np.testing.assert_allclose(got[0],[1.25,4.5,4])
        self.assertTrue(np.isnan(got[1]).all())
        with tempfile.TemporaryDirectory() as tmp:
            t=pd.DataFrame([[1.25,4.5,1.25,154.5,405]],columns=['h','w','row','col','depth'])
            self.assertAlmostEqual(tre(self.q,t,Path(tmp)/'test')['tre_mean_um'],PITCH)

    def test_itk(self):
        tx=sitk.Euler3DTransform()
        tx.SetTranslation([3.5,4.5,4.])
        np.testing.assert_allclose(dense(tx,self.q.shape[:2]),self.q)

    def test_stalign(self):
        import STalign as st
        # Check backward mapping in physical (depth, row, col) coordinates.
        _,v,p,_=inputs(REAL)
        order=[2,0,1]
        B=np.eye(4)
        center=(np.array(v.shape)-1)/2
        B[:3,:3]=p.rotation.as_matrix()[order][:,order]
        B[:3,3]=((p.center-center)*PITCH)[order]
        pts=np.array([[0,-449.5,-299.5],[0,449.5,299.5]])*PITCH
        z=st.build_transform3D(None,None,np.linalg.inv(B),direction='b',XJ=pts)
        q=z.numpy()[:,[1,2,0]]/PITCH+center
        expected=ep.plane_coords((900,600),p.center,p.rotation.as_matrix())
        np.testing.assert_allclose(q,expected[[0,-1],[0,-1]],atol=1e-4)

class TestData(unittest.TestCase):
    def test_truth(self):
        for i in (0,1):
            gt=np.load(DATA/f'sample_nll_{i}_gt_coords.npy')
            img=map_coordinates(np.load(BASE/'cropped_img.npy',mmap_mode='r'),gt.transpose(2,0,1),
                                order=1,mode='nearest',output=np.float32)
            np.testing.assert_array_equal(img,np.load(DATA/f'sample_nll_{i}.npy'))

    def test_mjb(self):
        saved=np.load(DATA/'fft4_7030_fields.npz')
        np.testing.assert_allclose(np.load(ROOT/REAL/'ours_coords.npy'),saved['MJB']+saved['ct_offset'],atol=1e-4)
        rec=pd.read_csv(ROOT/'core.csv')
        row=rec[(rec.case==REAL)&(rec.method=='ours')].iloc[0]
        np.testing.assert_allclose([row.point_med,row.curve_med],[26.9831425,26.5722848],atol=.0001)

    def test_complete(self):
        for suite,cases,methods in [('core',4,METHODS),('screen',30,['fft4','z100','start']),
                                    ('screen200',30,['fft4','z100','start'])]:
            result=pd.read_csv(ROOT/f'{suite}.csv')
            self.assertEqual(len(result),cases*len(methods))
            self.assertEqual(result.case.nunique(),cases)
            self.assertFalse(result.duplicated(['case','method']).any())
            self.assertEqual(set(result.method),set(methods))
            self.assertTrue(np.isfinite(result[['fold_pct','bend','coverage','nmi','edge_f1']]).all().all())
        for case in [REAL]+SIM:
            folder=ROOT/case
            pose=inputs(case)[2]
            n=pose.rotation.as_matrix()[:,2]
            diff=np.load(folder/'planar_coords.npy')-pose.center
            self.assertLess(np.max(np.abs(diff@n)),.001)
            for mode in ['native','fft4']:
                meta=json.loads((folder/f'stalign_{mode}.json').read_text())
                self.assertEqual(meta['iterations'],5000)
                self.assertEqual(meta['prefit'],mode=='native')

if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
