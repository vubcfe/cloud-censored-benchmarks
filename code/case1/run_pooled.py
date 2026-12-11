"""Secondary variant 2 of Addendum 10 (pooled slopes with latitude, longitude, elevation) on 2021 and 2022."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev2020_adjust as d  # noqa: E402
d.run(Path(sys.argv[1]), sys.argv[2], [2021, 2022], ["pooled"])
