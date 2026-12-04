#!/usr/bin/env bash
# Replay the five original 500-step SarSim0 ablation jobs.
# Usage: bash scripts/run-sarsim-ablation.sh [--submit]
# Default: print commands only; --submit launches five GPU jobs via NRP.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -le 1 && ( $# -eq 0 || ${1:-} == --submit ) ]] || exit 2
stamp="$(date +%m%d-%H%M%S)"
owner="${NRP_USER:-$(id -un)}"
launch() {
  local label="$1" ref="$2" cmd="$3" original="$4" cpu="$5" mem="$6" gpu="$7" image="$8" repo="$9"
  local name="${original%-claire-1203-2314}-${owner}-${stamp}"
  cmd=${cmd/"name=$original"/"name=$name"}
  if [[ ${submit:-} == --submit ]]; then
    CPU="$cpu" MEM="$mem" GPUS="$gpu" IMAGE="$image" REPO="$repo" bash scripts/nrp-run.sh "$label" "$cmd" "$ref"
  else
    printf 'CPU=%q MEM=%q GPUS=%q IMAGE=%q REPO=%q bash scripts/nrp-run.sh %q %q %q\n' "$cpu" "$mem" "$gpu" "$image" "$repo" "$label" "$cmd" "$ref"
  fi
}
submit=${1:-}
launch sim-default f5524396cf80d9a70cf45006d4ebfa3f7ab37cce 'sfm train configs/train/chronos2-ft-5k.yaml     --set train.max_steps=500 --set train.warmup_steps=50 --set train.save_steps=500 --set data.num_workers=8 --set data.seed=42 --set wandb.enabled=true --set wandb.group=sarsim-config-ablation --set hub.enabled=false --set eval.datasets=[sim_iid,sim_ood_season,m4_quarterly]     --set name=chronos2-ft-500-default-claire-1203-2314     --set wandb.tags=[sarsim-ablation,default]
' chronos2-ft-500-default-claire-1203-2314 12 48Gi 1 ghcr.io/astral-sh/uv:python3.11-bookworm DSC-Capstone-Azimuth-AI/chronos2-sarsim0-anomaly-team
launch sim-daily f5524396cf80d9a70cf45006d4ebfa3f7ab37cce 'sfm train configs/train/chronos2-ft-5k.yaml     --set train.max_steps=500 --set train.warmup_steps=50 --set train.save_steps=500 --set data.num_workers=8 --set data.seed=42 --set wandb.enabled=true --set wandb.group=sarsim-config-ablation --set hub.enabled=false --set eval.datasets=[sim_iid,sim_ood_season,m4_quarterly]     --set name=chronos2-ft-500-daily-claire-1203-2314     --set data.sarsim.s_range=[12,48]     --set data.sarsim.seasonality_pairs=[[0,24],[12,24]]     --set wandb.tags=[sarsim-ablation,daily]
' chronos2-ft-500-daily-claire-1203-2314 12 48Gi 1 ghcr.io/astral-sh/uv:python3.11-bookworm DSC-Capstone-Azimuth-AI/chronos2-sarsim0-anomaly-team
launch sim-daily-weekly f5524396cf80d9a70cf45006d4ebfa3f7ab37cce 'sfm train configs/train/chronos2-ft-5k.yaml     --set train.max_steps=500 --set train.warmup_steps=50 --set train.save_steps=500 --set data.num_workers=8 --set data.seed=42 --set wandb.enabled=true --set wandb.group=sarsim-config-ablation --set hub.enabled=false --set eval.datasets=[sim_iid,sim_ood_season,m4_quarterly]     --set name=chronos2-ft-500-daily-weekly-claire-1203-2314     --set data.sarsim.s_range=[24,168]     --set data.sarsim.seasonality_pairs=[[0,24],[0,168],[24,168],[168,24]]     --set wandb.tags=[sarsim-ablation,daily-weekly]
' chronos2-ft-500-daily-weekly-claire-1203-2314 12 48Gi 1 ghcr.io/astral-sh/uv:python3.11-bookworm DSC-Capstone-Azimuth-AI/chronos2-sarsim0-anomaly-team
launch sim-grid f5524396cf80d9a70cf45006d4ebfa3f7ab37cce 'sfm train configs/train/chronos2-ft-5k-grid1h.yaml     --set train.max_steps=500 --set train.warmup_steps=50 --set train.save_steps=500 --set data.num_workers=8 --set data.seed=42 --set wandb.enabled=true --set wandb.group=sarsim-config-ablation --set hub.enabled=false --set eval.datasets=[sim_iid,sim_ood_season,m4_quarterly]     --set name=chronos2-ft-500-grid1h-claire-1203-2314     --set wandb.tags=[sarsim-ablation,grid-profile]
' chronos2-ft-500-grid1h-claire-1203-2314 12 48Gi 1 ghcr.io/astral-sh/uv:python3.11-bookworm DSC-Capstone-Azimuth-AI/chronos2-sarsim0-anomaly-team
launch sim-grid-smooth f5524396cf80d9a70cf45006d4ebfa3f7ab37cce 'sfm train configs/train/chronos2-ft-5k-grid1h.yaml     --set train.max_steps=500 --set train.warmup_steps=50 --set train.save_steps=500 --set data.num_workers=8 --set data.seed=42 --set wandb.enabled=true --set wandb.group=sarsim-config-ablation --set hub.enabled=false --set eval.datasets=[sim_iid,sim_ood_season,m4_quarterly]     --set name=chronos2-ft-500-grid1h-smooth-claire-1203-2314     --set data.sarsim.s_range=[12,48]     --set data.sarsim.seasonality_pairs=[[0,24],[12,24]]     --set data.sarsim.R_max=0.2     --set data.sarsim.D=0     --set data.sarsim.d_range=[0.0,0.25]     --set data.sarsim.poisson_lambda_range=[40.0,150.0]     --set data.sarsim.gamma_lambda_range=[40.0,150.0]     --set data.sarsim.gamma_kappa_range=[15.0,50.0]     --set data.sarsim.lognormal_kappa_range=[0.2,0.8]     --set wandb.tags=[sarsim-ablation,grid-profile,smooth]
' chronos2-ft-500-grid1h-smooth-claire-1203-2314 12 48Gi 1 ghcr.io/astral-sh/uv:python3.11-bookworm DSC-Capstone-Azimuth-AI/chronos2-sarsim0-anomaly-team
