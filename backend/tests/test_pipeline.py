import json
from pathlib import Path

from ingestion.ingestion_pipeline import exclusive_run,process
import pytest


def test_failures_recorded_and_remaining_documents_attempted(settings,tmp_path):
    result=process([tmp_path/'one.pdf',tmp_path/'two.pdf'],settings,stage='extract')
    assert len(result)==2 and all(r['status']=='failed' for r in result)
    assert len(list((settings.data_dir/'manifests').glob('*.json')))==2
    assert json.loads((settings.data_dir/'ingestion_report.json').read_text())==result
    assert not (settings.data_dir/'active_documents').exists()


def test_exclusive_run_prevents_concurrent_artifact_writes(settings):
    with exclusive_run(settings.data_dir):
        with pytest.raises(RuntimeError,match='Another ingestion'):
            with exclusive_run(settings.data_dir):
                pass
    assert not (settings.data_dir/'.ingestion.lock').exists()
