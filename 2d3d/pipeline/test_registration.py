"""Exercise pose search, deformation and scoring without the study data. by genAI"""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from estimate_initial_pose import FFTConfig, Pose, initial_pose_candidates
from eval_coords import geometry
from run_benchmark import BEND, EDGE, JAC, LR, SEED, STRIDE, fit


class RegistrationTest(unittest.TestCase):
    def test_registration(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(2)
        rng = np.random.default_rng(123)
        volume = rng.uniform(100, 250, (96, 96, 17)).astype('f')
        r, c = np.indices(volume.shape[:2])
        mask = (r - 48)**2 + (c - 48)**2 < 41**2
        volume[~mask] = 0
        ref = volume[:, :, 8].copy()
        hits = initial_pose_candidates(
            volume, ref, reference_mask=mask, spacing=1, tilts=(0.,),
            fft=FFTConfig(wide=True, levels=1, dice_weight=0.))
        pose = Pose.from_6dof(hits[0]['pose6d'])
        args = SimpleNamespace(steps=2, lr=LR, edge=EDGE, stride=STRIDE,
                               seed=SEED, bend=BEND, jac=JAC)
        def run(method):
            return fit(ref, volume, pose, np.array(volume.shape), method, args, False)
        rigid = run('rigid')
        np.testing.assert_allclose(rigid[..., 2], 8, atol=1e-4)
        field = run('ours')
        self.assertEqual(field.shape, (96, 96, 3))
        self.assertTrue(np.isfinite(field).all())
        metrics = geometry(field, rigid)
        self.assertGreater(metrics['mean'], 0)
        self.assertEqual(metrics['fold_pct'], 0)
