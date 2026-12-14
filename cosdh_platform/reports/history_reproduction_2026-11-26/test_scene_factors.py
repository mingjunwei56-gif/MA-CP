import unittest
import numpy as np
from analyze_scene_factors import point_counts,read_ascii_pcd,AnnotationLoader
import yaml


class SceneFactorTests(unittest.TestCase):
    def test_oriented_box_support(self):
        b=np.array([[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,-1],[1,-1,1],[1,1,1],[-1,1,1],[-1,-1,1]],dtype=float)
        p=np.array([[0,0,0],[.9,.9,.9],[2,0,0],[0,0,2]])
        angle=.71;r=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
        self.assertEqual(point_counts(p@r.T+5,np.array([b@r.T+5])).tolist(),[2])

    def test_ascii_pcd_count_validation(self):
        data=b'FIELDS x y z rgb\nPOINTS 2\nDATA ascii\n1 2 3 0\n4 5 6 0\n'
        np.testing.assert_array_equal(read_ascii_pcd(data),[[1,2,3],[4,5,6]])
        with self.assertRaises(AssertionError):read_ascii_pcd(data.replace(b'POINTS 2',b'POINTS 3'))

    def test_arbitrary_yaml_python_objects_rejected(self):
        with self.assertRaises(yaml.constructor.ConstructorError):
            yaml.load('!!python/object/apply:os.system [echo forbidden]',Loader=AnnotationLoader)

if __name__=='__main__':unittest.main(verbosity=2)
