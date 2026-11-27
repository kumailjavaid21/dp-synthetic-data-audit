# Compatibility path for preserved subprocess commands.
# Run: python scripts/v3_revision/phase9_final_publication_pack.py --project-root D:\myproject
from pathlib import Path as _Path
_target=_Path(__file__).resolve().parents[1] / 'phase9/phase9_final_publication_pack.py'
__file__=str(_target)
exec(compile(_target.read_bytes(),str(_target),"exec"),globals())
