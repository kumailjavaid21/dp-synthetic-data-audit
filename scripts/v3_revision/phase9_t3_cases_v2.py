# Compatibility path for preserved subprocess commands.
# Run: python scripts/v3_revision/phase9_t3_cases_v2.py --project-root D:\myproject --dataset acs_pums --generator mst --epsilon 1.0
from pathlib import Path as _Path
_target=_Path(__file__).resolve().parents[1] / 'phase9/phase9_t3_cases_v2.py'
__file__=str(_target)
exec(compile(_target.read_bytes(),str(_target),"exec"),globals())
