"""Path-only configuration for preserved research scripts.

--project-root keeps D:\myproject as its historical default. Use the cloned
repository (or a restored research workspace) explicitly for portable reruns.
--python-executable and repeated --path-map OLD=NEW handle other host paths.
Only these arguments are consumed; scientific arguments pass through intact.
"""
import argparse
import os
from pathlib import Path
import re
import sys

_parser=argparse.ArgumentParser(add_help=False)
_parser.add_argument('--project-root',default=os.environ.get('BDMA_PROJECT_ROOT',r'D:\myproject'))
_parser.add_argument('--python-executable',default=os.environ.get('BDMA_PYTHON_EXECUTABLE',r'D:\myproject\venv_scratch_6i1\Scripts\python.exe'))
_parser.add_argument('--path-map',action='append',default=[])
_options,_remaining=_parser.parse_known_args()
sys.argv[1:]=_remaining
os.environ['BDMA_PROJECT_ROOT']=_options.project_root
os.environ['BDMA_PYTHON_EXECUTABLE']=_options.python_executable
_mappings=[]
for pair in _options.path_map:
    if '=' not in pair: raise ValueError('--path-map requires OLD=NEW')
    _mappings.append(tuple(pair.split('=',1)))
_mappings.append((r'D:\myproject',_options.project_root))
_mappings.sort(key=lambda pair:len(pair[0]),reverse=True)
_legacy_python=r'D:\myproject\venv_scratch_6i1\Scripts\python.exe'


def path(old):
    """Map a historical absolute path without changing scientific values."""
    if old.casefold().replace('/','\\')==_legacy_python.casefold(): return _options.python_executable
    for prefix,target in _mappings:
        normalized=old.replace('/','\\'); base=prefix.replace('/','\\').rstrip('\\')
        if normalized.casefold()==base.casefold(): return str(target)
        if normalized.casefold().startswith(base.casefold()+'\\'):
            tail=normalized[len(base)+1:]
            return str(Path(target).joinpath(*re.split(r'[\\/]',tail)))
    return old


_scripts=Path(__file__).resolve().parent
for _folder in [_scripts.parent,_scripts,_scripts/'support']+[_scripts/f'phase{i}' for i in range(5,11)]:
    if str(_folder) not in sys.path: sys.path.insert(0,str(_folder))
sys.dont_write_bytecode=True
