"""Official GreenEarthNet scoring (greenearthnet/eval.py) of one model's predictions, without the climatology compare.

Usage: python run_eval.py <testset_dir> <pred_dir> <score_dir>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "greenearthnet"))
import eval as gev  # noqa: E402

testset, pred, score = sys.argv[1:4]
gev.score_over_dataset(testset_dir=testset, pred_dir=pred, score_dir=score, verbose=False, num_workers=8)
m = gev.summarize_scores(score, compare_dir=None, verbose=False)
Path(score, "summary.json").write_text(json.dumps({k: float(v) for k, v in m.items()}, indent=1))
print(json.dumps({k: round(float(v), 4) for k, v in m.items() if k in ("rmse", "nse", "R2", "biasabs")}))
