"""Read-only OPV2V timeline inventory; uses only the Python standard library."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    root = Path(args.dataset_root).resolve()
    assert root.is_dir(), root
    out = Path(args.output_dir).resolve()
    assert not out.is_relative_to(root), 'Write outputs outside dataset'
    out.mkdir(parents=True, exist_ok=True)
    rows, scenes = [], []
    for scene in sorted(p for p in root.iterdir() if p.is_dir()):
        cavs = sorted(p for p in scene.iterdir() if p.is_dir())
        if not cavs:
            continue
        assert all(p.name.lstrip('-').isdigit() for p in cavs), scene
        if int(cavs[0].name) < 0:
            cavs = cavs[1:] + cavs[:1]
        stamps_by_cav = {}
        for cav in cavs:
            stamps_by_cav[cav.name] = sorted(p.stem for p in cav.glob('*.yaml')
                                            if 'additional' not in p.name)
        ego = cavs[0].name
        ego_stamps = stamps_by_cav[ego]
        for cav in cavs:
            stamps = stamps_by_cav[cav.name]
            for index, stamp in enumerate(stamps):
                lidar = cav / (stamp + '.pcd')
                rows.append(dict(scene_id=scene.name, agent_id=cav.name,
                                 is_reference_ego=int(cav.name == ego),
                                 timestamp_key=stamp, agent_frame_index=index,
                                 previous_timestamp_key=stamps[index-1] if index else '',
                                 yaml_path=str(cav/(stamp+'.yaml')),
                                 pcd_path=str(lidar), pcd_exists=int(lidar.is_file())))
        gaps = Counter()
        if all(s.isdigit() for s in ego_stamps):
            gaps.update(int(b)-int(a) for a,b in zip(ego_stamps,ego_stamps[1:]))
        scenes.append(dict(scene_id=scene.name, reference_ego=ego,
                           agents=len(cavs), reference_frames=len(ego_stamps),
                           first_key=ego_stamps[0] if ego_stamps else None,
                           last_key=ego_stamps[-1] if ego_stamps else None,
                           numeric_key_gaps=dict(gaps),
                           per_agent_frames={k:len(v) for k,v in stamps_by_cav.items()},
                           same_timestamp_lists=all(v==ego_stamps for v in stamps_by_cav.values())))
    assert rows, 'No YAML frame files found'
    with (out/'agent_frames.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(dataset_root=str(root), scenes=len(scenes),
                   reference_frames=sum(s['reference_frames'] for s in scenes),
                   agent_frames=len(rows), missing_pcd=sum(not r['pcd_exists'] for r in rows),
                   sampling_interval_seconds=None,
                   timestamp_note='Keys are identifiers, not seconds. Numeric gaps do not establish the physical sampling interval. No max_cav or communication-range filtering applied.',
                   scene_details=scenes)
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='scene_details'}, indent=2))
    print('MANIFEST_OK:', out)


if __name__ == '__main__':
    main()
