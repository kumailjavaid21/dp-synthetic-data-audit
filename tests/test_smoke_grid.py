from pathlib import Path
import importlib.util


def test_end_to_end_grid_cell():
    path=Path(__file__).resolve().parents[1]/'scripts/smoke_grid_cell.py'
    spec=importlib.util.spec_from_file_location('smoke_grid_cell',path); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    assert module.run()['passed']
