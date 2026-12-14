#!/usr/bin/env bash
set -euo pipefail
base=/data/weimingjun/Collab_Percep/CoSDH/cosdh_platform/reproductions/history_20261126
tag=${1:?timestamp required}
[[ "$tag" =~ ^[0-9]{8}_[0-9]{6}$ ]] || exit 2
cd "$base"
tar -xzf history_paired_reproduction_2026-11-26.tar.gz
source /data/weimingjun/miniforge3/etc/profile.d/conda.sh
conda activate cosdh
export CUDA_VISIBLE_DEVICES=GPU-aa1a2733-c141-c6c6-3d36-f7a99ee9c4a7
python run_paired.py --upstream ../../../CoSDH-main --model-dir ../../../CoSDH-main/opencood/logs/opv2v_cosdh_repro_gpu1_2026_11_16_00_54_18 --output "runs/paired_$tag"
tar -czf "evidence_$tag.tar.gz" -C runs "paired_$tag"
sha256sum "evidence_$tag.tar.gz" > "evidence_$tag.sha256"
echo "PAIRED_HISTORY_EVIDENCE_READY $tag"
