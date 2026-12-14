from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_STORED
import numpy as np

from shape_match import descriptors, encode_aux, decode_aux, matches, register_fixed, registration
from run_shape_analysis import analyze, sha, array_digest, pose_error, outcome, encode_summary, decode_summary, encode_correction, decode_correction, matrix
from geometry_patches import make_patches


def save(p, v): p.write_text(json.dumps(v, indent=2)+'\n', encoding='utf-8')
def member(z, name, **arrays):
    data = BytesIO(); np.savez_compressed(data, **arrays); z.writestr(name, data.getvalue())


def patch_fixture():
    x, y = np.meshgrid(np.arange(4)*2.-3., np.arange(4)*2.-3.); xy = np.stack([x.ravel(),y.ravel()],axis=1)
    points = np.concatenate([np.column_stack([a[0]+.12*np.cos(np.arange(20)),a[1]+.12*np.sin(np.arange(20)), np.linspace(-.6,.6,20)]) for a in xy])
    return make_patches(points, np.arange(len(points)), np.zeros(len(points),dtype=int), xy, np.arange(len(xy)), np.eye(16))


def capture_fixture(root):
    ref = root/'reproduced_pilot'; ref.mkdir(); observations=[]; labels=[]; planned=[]; index=[]; classes=Counter(); geometry={}
    scene_roles={r:[r+'_scene'] for r in ('fit','calibration','module_holdout')}; patch=patch_fixture()
    with ZipFile(root/'geometry_patches.zip','w',compression=ZIP_STORED) as geo, ZipFile(ref/'observations.zip','w') as obs, ZipFile(ref/'evaluation_only.zip','w') as ev:
        for i,role in enumerate(scene_roles):
            source='validate' if role=='calibration' else 'train'; scene=scene_roles[role][0]
            item=dict(role=role,official_source=source,scene_id=scene,dataset_index=i,timestamp_key='000005')
            planned.append(item)
            for agent in ('A','B'):
                rid=role+agent; member(geo,rid+'.npz',**patch)
                index.append(dict(record_id=rid,metadata=dict(item,agent_id=agent,is_ego=agent=='A'),arrays_sha256=array_digest(patch),base_anchors=len(patch['anchor_xy']),
                    supported_anchors=16,empty_patches=0,stored_unique_points=len(patch['xyz'])))
            for condition in ('clean','pose_mixture'):
                sample_id=role+condition; meta=dict(item,sender_id='B',receiver_id='A',group_id=role)
                initial=np.eye(4) if condition=='clean' else matrix([.2,.1,.002]); truth=np.eye(4)
                sx,sd=patch['anchor_xy'],patch['semantic_descriptors']; summary=encode_summary(sx,sd,receiver_id='A',frame=i,time_ms=i*100.,feature_id='fixture')
                _,tx,td=decode_summary(summary,receiver_id='A',frame=i,feature_id='fixture')
                audit,pairs=register_fixed(sx,sd,tx,td,initial,None,None,None,None,'original',303+i)
                correction=encode_correction(audit['delta'],summary,sender_id='B',receiver_id='A',frame=i)
                applied=matrix(decode_correction(correction,summary,sender_id='B',receiver_id='A',frame=i))@initial
                candidate_packet=encode_correction(audit['proposed_delta'],summary,sender_id='B',receiver_id='A',frame=i)
                candidate=matrix(decode_correction(candidate_packet,summary,sender_id='B',receiver_id='A',frame=i))@initial
                before=pose_error(initial,truth); error=pose_error(applied,truth); candidate_error=pose_error(candidate,truth)
                target=dict(before=before,original_applied_error=error,original_applied_outcome=outcome(before,error),candidate_error=candidate_error,candidate_outcome=outcome(before,candidate_error))
                classes[role+'/'+condition+'/'+target['candidate_outcome']['dominance']]+=1
                observations.append(dict(sample_id=sample_id,metadata=meta,features=dict(candidate_eligible=1,original_gate_accepted=int(audit['accepted'])),
                    communication=dict(summary_bytes=len(summary),original_applied_correction_bytes=len(correction))))
                labels.append(dict(sample_id=sample_id,condition=condition,labels=target))
                member(obs,sample_id+'.npz',source_xy=sx,source_desc=sd,receiver_xy=tx,receiver_desc=td,initial=initial,matches=pairs)
                obs.writestr(sample_id+'_summary.bin',summary); obs.writestr(sample_id+'_applied.bin',correction)
                member(ev,sample_id+'.npz',clean_transform=truth,injected_xy_std=np.array(0.),injected_yaw_std=np.array(0.))
    for name,rows in (('observables.jsonl',observations),('labels.jsonl',labels)):
        (ref/name).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    (root/'geometry_index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index),encoding='utf-8')
    save(ref/'plan.json',dict(selected_scenes=scene_roles,samples=planned,official_test_sampled=False))
    save(ref/'provenance.json',dict(training=False,AP_evaluated=False))
    save(ref/'feature_schema.json',dict(allowed_feature_names=['candidate_eligible','original_gate_accepted']))
    names=('observables.jsonl','labels.jsonl','observations.zip','evaluation_only.zip','feature_schema.json','plan.json','provenance.json')
    save(ref/'result.json',dict(status='RELIABILITY_SCENE_DATA_PILOT_COMPLETED',sample_count=6,base_frames=3,scene_roles=scene_roles,candidate_label_counts=dict(classes),
        training=False,AP_evaluated=False,official_test_sampled=False,files_sha256={n:sha(ref/n) for n in names}))
    save(root/'result.json',dict(status='ANCHOR_LOCAL_GEOMETRY_CAPTURE_COMPLETED',clean_noisy_geometry_bitwise=True,original_observables_labels_packets_bitwise=True,
        training=False,AP_evaluated=False,new_summary_transmitted=False,unique_local_agent_frames=6,reproduced_remote_samples=6,base_frames=3,total_patches=96,empty_patches=0,
        files_sha256={n:sha(root/n) for n in ('geometry_patches.zip','geometry_index.jsonl')}))


class ShapeTests(unittest.TestCase):
    def test_descriptor_translation_yaw_and_point_order_invariance(self):
        patch=patch_fixture(); a,valid=descriptors(patch)
        moved={k:v.copy() for k,v in patch.items()}; angle=.37; r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        moved['xyz'][:,:2]=patch['xyz'][:,:2]@r.T+[10.,-7.]; moved['anchor_xy']=patch['anchor_xy']@r.T+[10.,-7.]; moved['xyz'][:,2]+=5.
        for i in range(len(moved['anchor_xy'])):
            a0,b0=moved['patch_indptr'][i:i+2]; moved['patch_indices'][a0:b0]=moved['patch_indices'][a0:b0][::-1]
        b,other=descriptors(moved); np.testing.assert_array_equal(valid,other); np.testing.assert_allclose(a,b,atol=1e-14)

    def test_aux_codec_quantization_dependency_and_crc(self):
        p=np.zeros((2,16)); p[0,:]=1/16; valid=np.array([True,False]); blob=encode_aux(b'original',p,valid,'shape')
        q,v=decode_aux(blob,b'original','shape',2); np.testing.assert_array_equal(v,valid); np.testing.assert_allclose(q,p)
        with self.assertRaises(ValueError): decode_aux(blob,b'other','shape',2)
        bad=bytearray(blob); bad[-1]^=1
        with self.assertRaises(ValueError): decode_aux(bytes(bad),b'original','shape',2)
        support=encode_aux(b'original',p,valid,'support'); self.assertGreater(len(blob),len(support))
        self.assertIsNone(decode_aux(support,b'original','support',2)[0])

    def test_sparse_patch_stays_unavailable(self):
        patch=patch_fixture(); patch['patch_indices']=np.array([],dtype=int); patch['patch_indptr']=np.zeros(17,dtype=int)
        p,valid=descriptors(patch); self.assertFalse(valid.any()); self.assertFalse(p.any())

    def test_shape_breaks_semantic_tie_without_moving_coordinates(self):
        xy=np.array([[0.,0.],[1.,0.]]); sd=np.ones((2,16))/4; p=np.zeros((2,16)); p[0,0]=1;p[1,1]=1; v=np.ones(2,dtype=bool); before=xy.copy()
        self.assertEqual(len(matches(xy,sd,xy,sd,np.eye(4),p,p,v,v,'support')),0)
        np.testing.assert_array_equal(matches(xy,sd,xy,sd,np.eye(4),p,p,v,v,'shape'),[[0,0],[1,1]])
        np.testing.assert_array_equal(xy,before)

    def test_support_control_removes_same_anchors(self):
        xy=np.array([[0.,0.],[1.,0.]]); sd=np.eye(16)[:2]; p=np.eye(16)[:2]; valid=np.array([True,False])
        for mode in ('support','shape'):
            np.testing.assert_array_equal(matches(xy,sd,xy,sd,np.eye(4),p,p,valid,valid,mode),[[0,0]])

    def test_original_register_globals_unchanged(self):
        patch=patch_fixture(); xy=patch['anchor_xy']; sd=patch['semantic_descriptors']; p,v=descriptors(patch); old=registration.mutual_matches
        original,_=register_fixed(xy,sd,xy,sd,matrix([.2,0,0]),p,p,v,v,'original',303)
        support,_=register_fixed(xy,sd,xy,sd,matrix([.2,0,0]),p,p,v,v,'support',303)
        self.assertIs(registration.mutual_matches,old); self.assertEqual(original['delta'],support['delta'])

    def test_full_synthetic_capture_comparison_and_input_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); capture_fixture(root); before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
            result,rows=analyze(root)
            self.assertEqual(result['samples'],6); self.assertEqual(result['original_bitwise_verified_samples'],6)
            self.assertFalse(result['training']); self.assertFalse(result['AP_evaluated']); self.assertEqual(len(rows),6)
            self.assertEqual(before,{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()})
            group=result['groups']['module_holdout/pose_mixture']
            self.assertGreater(group['shape']['mean_application_bytes'],group['support']['mean_application_bytes'])
            self.assertGreater(group['support']['mean_application_bytes'],group['original']['mean_application_bytes'])

    def test_capture_corruption_stops_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);capture_fixture(root);(root/'geometry_patches.zip').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):analyze(root)


if __name__=='__main__':unittest.main(verbosity=2)
