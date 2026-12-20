"""Regression checks for the saved post-FFT experiment."""
import unittest
import pandas as pd
import numpy as np
from fft4_loss_ablation import OUT, REAL, CASES, LABEL, DELETIONS, DATA
from analyze_fft4_ablation import SEED, WEIGHTS, POINTS, CURVES, TERMS

class LossStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=pd.read_csv(OUT/'scores.csv')
        cls.effects=pd.read_csv(OUT/'effects.csv')
        cls.rank=pd.read_csv(OUT/'ranking.csv').set_index('component')

    def test_design(self):
        self.assertEqual(len(self.df),58)
        for (seed,case),part in self.df.groupby(['seed','case']):
            arms=part.set_index('method')
            self.assertSetEqual(set(arms.index),set(LABEL if seed==SEED else ['full']+DELETIONS))
            for arm,i in [('no_edge',0),('no_mse',1),('no_jac',2),('no_bend',3)]:
                expected=np.array([.70,.30,2.5,1.])
                expected[i]=0.
                np.testing.assert_allclose(arms.loc[arm,WEIGHTS].astype(float),expected)

    def test_original(self):
        with np.load(DATA/'fft4_7030_fields.npz') as z:
            for arm,name in [('full','MJB'),('no_jac','MB'),('no_bend','MJ'),('neither','M0')]:
                np.testing.assert_allclose(np.load(OUT/REAL/f'{arm}_coords.npy'),z[name]+z['ct_offset'],atol=1e-4)

    def test_rank_from_marks(self):
        real=self.df[self.df.case.eq(REAL)]
        byseed=real.groupby('seed')
        for arm,name in TERMS.items():
            gains=[]
            for seed,d in byseed:
                d=d.set_index('method')[POINTS+CURVES]
                gains.append((d.loc[arm]-d.loc['full']).mean())
            self.assertEqual(len(gains),3)
            self.assertAlmostEqual(self.rank.loc[name,'balanced_gain'],np.mean(gains))
            self.assertEqual(self.rank.loc[name,'positive'],sum(g>0 for g in gains))

    def test_stage_accounting(self):
        for case in CASES:
            d=self.df[(self.df.case==case)&(self.df.seed==SEED)].set_index('method')
            e=self.effects[(self.effects.case==case)&(self.effects.seed==SEED)].set_index('component')
            key='balanced_px' if case==REAL else 'mean'
            self.assertAlmostEqual(d.loc['flat',key]-d.loc['full',key],
                                   e.loc['FFT before refinement',key]+e.loc['Refinement after FFT',key])

if __name__=='__main__':
    unittest.main()
