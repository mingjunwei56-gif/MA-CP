"""Synthetic-evidence integrity/diagnosis tests; not real-data conclusions."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import analyze_existing as mod
from anchors import encode_summary,encode_correction,decode_correction


def save(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def fixture(source):
    source.mkdir()
    feature='cosdh26:'+mod.WEIGHT_SHA+':scale0:group16-pool3-centroid-v1'
    provenance=dict(release_sha256=mod.read(mod.PILOT/'manifest.json'),registration=mod.SETTINGS,
        seed=303,frames_each=10,conditions=[['clean_age0',0,0.,0.],['noisy_age0',0,.2,.5],['noisy_age1',1,.2,.5]],
        proposal=dict(max_anchors=128,descriptor_dim=16,separation_m=2,coordinate_step_m=.01),training=False,AP_evaluated=False,
        baseline={'/remote/config.yaml':mod.CONFIG_SHA,'/remote/net_epoch26.pth':mod.WEIGHT_SHA},feature_id=feature)
    save(source/'provenance.json',provenance)
    rows=[]
    for condition in mod.CONDITIONS:
        for i in range(10):
            frame=i+5
            blob=encode_summary(np.arange(24,dtype=float).reshape(12,2),np.eye(16)[:12],receiver_id='B',frame=frame,time_ms=frame*100.,feature_id=feature)
            (source/f'{condition}_frame{frame}_summary.bin').write_bytes(blob)
            accepted=i<(7 if condition=='clean_age0' else 9)
            delta=[.2,0,.001] if accepted else [0.,0.,0.]
            audit=dict(accepted=accepted,reason='accepted' if accepted else 'correction_limit',matches=10,inliers=8,
                delta=delta,proposed_delta=delta if accepted else [1.5,0,0],rmse_before_m=.9,rmse_after_m=.5,spread_eigenvalue_m2=4.)
            clean=condition=='clean_age0'
            before=dict(xy_m=0. if clean else .3,yaw_deg=0. if clean else .5)
            after=(dict(xy_m=.2,yaw_deg=.1) if clean else dict(xy_m=.2 if i<5 else .4,yaw_deg=.2)) if accepted else dict(before)
            response=encode_correction(delta,blob,sender_id='A',receiver_id='B',frame=frame)
            decoded=decode_correction(response,blob,sender_id='A',receiver_id='B',frame=frame)
            rows.append(dict(condition=condition,age=1 if condition=='noisy_age1' else 0,frame=frame,sender_id='A',receiver_id='B',
                summary_age_at_encode_ms=0,remote_observation_age_ms=100 if condition=='noisy_age1' else 0,
                receiver_anchor_count=12,sender_anchor_count=12,summary_application_bytes=len(blob),correction_application_bytes=len(response),
                decoded_delta=decoded.tolist(),registration=audit,metric_before=before,metric_after=after))
    (source/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    save(source/'result.json',dict(status='ANCHOR_GEOMETRY_SMOKE_COMPLETED',results={c:mod.summarize([r for r in rows if r['condition']==c]) for c in mod.CONDITIONS}))


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.source=Path(self.tmp.name)/'pilot'
        fixture(self.source)
    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_evidence_diagnosis_is_readonly_and_catches_quality_overlap(self):
        hashes={p.name:mod.sha(p) for p in self.source.iterdir()}
        report,flat,paired=mod.analyze(self.source)
        self.assertEqual(report['common_paired_agent_frames'],10)
        self.assertEqual(report['clean_noisy_age0_equal_summary_pairs'],10)
        self.assertEqual(report['results']['clean_age0']['translation_worsened'],7)
        self.assertEqual(report['results']['noisy_age0']['translation_improved'],5)
        self.assertEqual(report['results']['noisy_age0']['translation_worsened'],4)
        self.assertTrue(report['descriptive_range_overlap']['matches']['marginal_ranges_overlap'])
        self.assertFalse(report['candidate_decision_rule_fitted'])
        self.assertEqual(hashes,{p.name:mod.sha(p) for p in self.source.iterdir()})
        out=Path(self.tmp.name)/'diagnosis'
        mod.write_outputs(out,report,flat,paired)
        self.assertTrue((out/'per_agent_frame.csv').read_bytes().startswith(b'\xef\xbb\xbf'))
        with self.assertRaises(FileExistsError):mod.write_outputs(out,report,flat,paired)

    def test_tampered_summary_is_rejected(self):
        path=next(self.source.glob('*.bin'))
        blob=bytearray(path.read_bytes());blob[-8]^=1;path.write_bytes(blob)
        with self.assertRaisesRegex(ValueError,'CRC mismatch'):mod.analyze(self.source)

    def test_aggregate_mismatch_is_rejected(self):
        path=self.source/'result.json';r=mod.read(path);r['results']['clean_age0']['accepted']=8;save(path,r)
        with self.assertRaisesRegex(ValueError,'Summary mismatch'):mod.analyze(self.source)

    def test_wrong_release_provenance_is_rejected(self):
        path=self.source/'provenance.json';r=mod.read(path);r['release_sha256']['anchors.py']='bad';save(path,r)
        with self.assertRaisesRegex(ValueError,'Remote pilot release differs'):mod.analyze(self.source)

    def test_fallback_drift_is_rejected_even_if_summary_were_updated(self):
        path=self.source/'frames.jsonl';rows=[json.loads(x) for x in path.read_text().splitlines()]
        row=next(r for r in rows if not r['registration']['accepted'])
        row['metric_after']['xy_m']+=.1
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Fallback errors differ'):mod.analyze(self.source)

    def test_accepted_gate_violation_is_rejected(self):
        path=self.source/'frames.jsonl';rows=[json.loads(x) for x in path.read_text().splitlines()]
        rows[0]['registration']['rmse_after_m']=.89
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Accepted fit does not pass gates'):mod.analyze(self.source)


if __name__=='__main__':
    unittest.main(verbosity=2)
