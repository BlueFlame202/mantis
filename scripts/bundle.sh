#!/usr/bin/env bash
# Pack the project for another machine. Run from the project root:
#   bash scripts/bundle.sh            -> bundles/fgsd-code.tar.gz (+ stage B / stage C result bundles)
#   bash scripts/bundle.sh code       -> only the code (~1 MB)
# Unpack all tarballs in the same directory on the target machine; paths are relative.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bundles
what="${1:-all}"

code=(src experiments tests scripts pymol environment.yml environment.lock.yml environment.viz.yml pyproject.toml README.md data/README.md reports docs)
[[ -d traces ]] && code+=(traces)   # example traces, optional
stage_b=(data/stage_b_set.json data/mcsa.json data/family_scan.json data/cif_stage_b
         results/stage_b/pairs_full.json results/stage_b/matches_full.pkl results/stage_b/report_v2.json)
stage_c=(data/stage_c/reps.json data/stage_c/store/full data/mcsa.json results/stage_c/full)

pack() {  # name, files...
  local name=$1; shift
  for f in "$@"; do [[ -e $f ]] || { echo "missing: $f" >&2; exit 1; }; done
  tar --exclude='__pycache__' --exclude='*.tmp' -czf "bundles/$name.tar.gz" "$@"
  echo "bundles/$name.tar.gz  $(du -h "bundles/$name.tar.gz" | cut -f1)"
}
if [[ $what == all || $what == code ]];    then pack fgsd-code "${code[@]}"; fi
if [[ $what == all || $what == stage_b ]]; then pack fgsd-stage-b "${stage_b[@]}"; fi
if [[ $what == all || $what == stage_c ]]; then pack fgsd-stage-c "${stage_c[@]}"; fi
