"""MAP geometry, Jacobian and shared-error saturation checks."""
from dataclasses import replace
import unittest
import numpy as np

from prior_solver import Config,solve,residual_jacobian,corrected_transform,left_delta,rotation


class PriorTests(unittest.TestCase):
    def test_jacobian_matches_central_differences_including_shared_bias(self):
        rng=np.random.default_rng(1);p=rng.normal(size=(8,2));target=rng.normal(size=(8,2))
        for dim in (3,5):
            z=np.arange(dim,dtype=float)*.01;r,j=residual_jacobian(z,p,target)
            for k in range(dim):
                e=np.zeros(dim);e[k]=1e-6
                numerical=(residual_jacobian(z+e,p,target)[0]-residual_jacobian(z-e,p,target)[0])/2e-6
                np.testing.assert_allclose(j[:,k],numerical,atol=1e-9)

    def test_source_origin_prior_is_not_left_delta_translation_prior(self):
        initial=np.eye(4);initial[:2,3]=[100.,30.]
        u=np.array([.1,-.2,.01]);desired=corrected_transform(initial,u);delta=left_delta(initial,u)
        d=np.eye(4);d[:2,:2]=rotation(delta[2]);d[:2,3]=delta[:2]
        np.testing.assert_allclose(d@initial,desired,atol=1e-12)
        np.testing.assert_allclose(desired[:2,3],initial[:2,3]+u[:2])
        self.assertGreater(np.linalg.norm(delta[:2]-u[:2]),1.)

    def test_translation_MAP_matches_independent_and_shared_closed_form(self):
        source=np.zeros((20,2));target=np.tile([.4,0.],(20,1));initial=np.eye(4)
        for cfg in (Config(shared_bias_std_m=0.),Config(shared_bias_std_m=.4)):
            result=solve(source,target,initial,cfg);variance,_=cfg.variances()
            expected=.4*cfg.position_std_m**2/(cfg.position_std_m**2+cfg.shared_bias_std_m**2+variance/len(source))
            self.assertAlmostEqual(result['origin_update'][0],expected,places=10)
            self.assertAlmostEqual(result['origin_update'][1],0,places=10)
            self.assertTrue(all(a>=b-1e-12 for a,b in zip(result['objective_history'],result['objective_history'][1:])))

    def test_repeating_correlated_anchors_does_not_remove_shared_uncertainty_floor(self):
        cfg=Config();r=solve(np.zeros((500,2)),np.tile([.4,0.],(500,1)),np.eye(4),cfg)
        independent=solve(np.zeros((500,2)),np.tile([.4,0.],(500,1)),np.eye(4),replace(cfg,shared_bias_std_m=0.))
        floor=np.sqrt(cfg.position_std_m**2*cfg.shared_bias_std_m**2/(cfg.position_std_m**2+cfg.shared_bias_std_m**2))
        self.assertGreaterEqual(r['conditional_hessian_std'][0],floor-1e-12)
        self.assertLess(independent['conditional_hessian_std'][0],.02)
        self.assertLess(r['origin_update'][0],independent['origin_update'][0])

    def test_weak_prior_recovers_known_rigid_motion_without_input_mutation(self):
        rng=np.random.default_rng(2);source=rng.uniform(-10,10,(50,2));initial=np.eye(4);initial[:2,3]=[40,5]
        u=np.array([.3,-.2,.01]);truth=corrected_transform(initial,u);target=source@truth[:2,:2].T+truth[:2,3]
        old=(source.copy(),target.copy(),initial.copy())
        result=solve(source,target,initial,Config(position_std_m=1e5,yaw_std_deg=1e5,shared_bias_std_m=0.))
        np.testing.assert_allclose(result['origin_update'],u,atol=1e-7)
        for a,b in zip((source,target,initial),old):np.testing.assert_array_equal(a,b)

    def test_identity_observations_remain_identity_and_invalid_priors_reject(self):
        source=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],dtype=float)
        result=solve(source,source,np.eye(4))
        np.testing.assert_array_equal(result['origin_update'],[0,0,0])
        with self.assertRaises(ValueError):solve(source,source,np.eye(4),Config(yaw_std_deg=0.))
        with self.assertRaises(ValueError):solve(source,source,np.eye(4),Config(shared_bias_std_m=-1.))
        with self.assertRaises(ValueError):solve(np.empty((0,2)),np.empty((0,2)),np.eye(4))


if __name__=='__main__':unittest.main(verbosity=2)
