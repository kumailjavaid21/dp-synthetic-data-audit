from pathlib import Path
import importlib.util


def test_key_numbers_and_byte_identical_results():
    path=Path(__file__).resolve().parents[1]/'scripts/verify_bdma_results.py'; spec=importlib.util.spec_from_file_location('verify_bdma_results',path); module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    assert module.verify().status.eq('MATCH').all()
