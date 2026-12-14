"""Acceptance invariants, separate from AP and performance interpretation."""
import torch


def check_predictions(reference,result):
    difference=0.
    for key in ('pred_box_tensor','pred_score','gt_box_tensor'):
        a,b=reference[key],result[key]
        if (a is None)!=(b is None):raise AssertionError((key,'presence'))
        if a is None:continue
        if a.shape!=b.shape:raise AssertionError((key,'shape'))
        error=float((a-b).abs().max()) if a.numel() else 0.
        difference=max(difference,error)
        if not torch.allclose(a,b,atol=1e-5,rtol=1e-5):raise AssertionError((key,error))
    return difference


def check_recovery(network,flows,used_counts,frames,case):
    routes=[link for flow in flows.values() for link in flow.links.values()]
    if not routes:raise AssertionError('Acceptance fixture must exercise feature routes')
    if any(flow.failures or flow.session_failed for flow in flows.values()):raise AssertionError('Unexpected degraded control state')
    if any(not t['confirmed'] or t['failed'] for flow in flows.values() for t in flow.control_transfers):
        raise AssertionError('Control not fully confirmed at final cut')
    if any(link.failed is not None or link.current is not None or link.queue for link in routes):
        raise AssertionError('Feature route did not recover by final deadline')
    if any(link.summary()['confirmed_version']!=frames-1 for link in routes):
        raise AssertionError('Later frames did not progress')
    attempts=sum(link.summary()['attempts'] for link in routes)
    confirmations=sum(sum(e['kind']=='confirmed' for e in link.events) for link in routes)
    retries=attempts-confirmations
    if len(network.losses)!=int(case=='feature_loss'):raise AssertionError('Wrong erasure count')
    if case=='feature_loss' and retries<1:raise AssertionError('No actual retry')
    if case=='clean' and any(r['excluded_remote_agents'] for r in used_counts):raise AssertionError('Clean input missed deadline')
    if any(r['excluded_remote_agents'] for r in used_counts if r['frame']>=frames-2):
        raise AssertionError('Final two frames still missing feature input')
    return dict(status='PASS',case=case,feature_attempts=attempts,feature_retries=retries,
        feature_confirmations=confirmations,all_routes_recovered=True,
        all_controls_confirmed=True,final_two_frames_complete=True)
