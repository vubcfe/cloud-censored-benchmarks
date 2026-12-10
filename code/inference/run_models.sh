#!/bin/bash
# Usage: bash run_models.sh <track> <seed> [<seed> ...]  — four GreenEarthNet models, two at a time (one per GPU).
# Contextformer runs in env gen9 (timm 0.9), the others in gen (timm 0.6). Predictions: preds_<track>_s<seed>/<model>.
cd "${WORK:?set WORK to the folder that holds greenearthnet/, data/ and model_weights.zip}"
mkdir -p cfg logs weights
TRACK=$1; shift
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
source ~/miniconda3/etc/profile.d/conda.sh
for s in "$@"; do
  unzip -o -q model_weights.zip "model_weights/*/*/seed=$s.ckpt" -d weights
done
one() {  # model_path seed gpu
  local mp=$1 s=$2 g=$3 name=$(echo $1 | tr / _)
  local out=preds_${TRACK}_s$s/$name cfg=cfg/${name}_${TRACK}_s$s.yaml
  [ -f $out/DONE ] && { echo "skip $name s$s"; return; }
  local env=gen script=test_vi.py
  [[ $mp == contextformer* ]] && { env=gen9; script=test_vi9.py; }
  conda activate $env
  python - "$mp" "$cfg" "$TRACK" "$s" <<'PY'
import sys, yaml
src, out, track, s = sys.argv[1:5]
d = yaml.safe_load(open(f"greenearthnet/model_configs/{src}/seed={s}.yaml"))
d["Trainer"]["gpus"] = 1; d["Trainer"]["strategy"] = None
d["Data"]["num_workers"] = 8; d["Data"]["test_track"] = track
d.setdefault("Logger", {}); d["Logger"]["name"] = src.replace("/", "_"); d["Logger"]["version"] = f"seed{s}"
d["Task"]["pred_dir"] = "unused"
yaml.safe_dump(d, open(out, "w"))
PY
  echo "$(date +%T) start $name s$s gpu$g"
  CUDA_VISIBLE_DEVICES=$g python $script $cfg weights/model_weights/$mp/seed=$s.ckpt --track $TRACK \
    --pred_dir $out --data_dir data --gpus 1 > logs/test_${name}_${TRACK}_s$s.log 2>&1 \
    && touch $out/DONE && echo "$(date +%T) done $name s$s" || echo "$(date +%T) FAIL $name s$s"
  grep -a "^LOAD" logs/test_${name}_${TRACK}_s$s.log | sed 's/^/  /'
}
for s in "$@"; do
  ( one contextformer/contextformer6M $s 0; one predrnn/predrnn1M $s 0 ) &
  ( one convlstm/convlstm1M $s 1; one simvp/simvp6M $s 1 ) &
  wait
done
echo "ALLDONE $TRACK"
