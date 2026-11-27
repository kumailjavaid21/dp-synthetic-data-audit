from pathlib import Path
import subprocess,sys


def test_archived_module_accepts_project_root_without_running_analysis():
    root=Path(__file__).resolve().parents[1]
    code="import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]+'/scripts/phase9'); root=sys.argv[1]; sys.argv=['path-check','--project-root',root,'--seed','101']; import phase9_exact_v2,phase9_common; assert phase9_common.ROOT==Path(root); assert sys.argv[1:]==['--seed','101']"
    subprocess.run([sys.executable,'-I','-B','-c',code,str(root)],check=True,capture_output=True,text=True)
