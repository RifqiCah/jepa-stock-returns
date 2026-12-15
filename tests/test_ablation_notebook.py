"""Execute generated notebook orchestration with simulated external commands."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
import zipfile

import pytest

from scripts.build_ablation_kaggle_bundle import CELL1, CELL2, CELL3, notebook


class SuccessfulProcess:
    def __init__(self, *args, **kwargs):
        self.stdout = iter(["simulated environment command\n"])

    def wait(self):
        return 0


def setup(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    project = inputs / "project"
    project.mkdir(parents=True)
    f = project / "requirements.txt"
    f.write_text("# test fixture\n")
    manifest = {"files": {"project/requirements.txt": hashlib.sha256(f.read_bytes()).hexdigest()}}
    path = inputs / "package_manifest.json"
    path.write_text(json.dumps(manifest))
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    work = tmp_path / "working"
    code = CELL1.replace("__MANIFEST_SHA__", checksum)
    code = code.replace('INPUT_LOCATION = ""', f"INPUT_LOCATION = {str(inputs)!r}")
    code = code.replace('Path("/kaggle/working")', f"Path({str(work)!r})")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", SuccessfulProcess)
    ns = {}
    exec(compile(code, "cell1", "exec"), ns)
    return ns, work


def test_notebook_format_and_checksum(tmp_path):
    path=tmp_path/'notebook.ipynb'
    notebook(path,'a'*64)
    doc=json.loads(path.read_text())
    assert len(doc['cells'])==3
    assert all(c['execution_count'] is None and not c['outputs'] for c in doc['cells'])
    assert 'a'*64 in ''.join(doc['cells'][0]['source'])
    try:
        import nbformat
    except ImportError:
        return
    nbformat.validate(nbformat.read(path, as_version=4))


def test_three_cells_success_and_final_zip_verification(tmp_path,monkeypatch):
    ns,work=setup(tmp_path,monkeypatch)
    root=ns['RUN_ROOT']
    jobs=[{'run_name':'example','variant':'ticker_only'}]
    commands=[]
    def execute(command,log_path,cwd=None):
        commands.append(command)
        if '--preflight' in command:
            (root/'experiment_matrix.json').write_text(json.dumps(jobs))
        elif '--pilot' in command:
            p=root/'pilot/example';p.mkdir(parents=True)
            (p/'history.csv').write_text('epoch,epoch_seconds\n1,2.5\n')
            (p/'metadata.json').write_text(json.dumps({'ablation':{'variant':'ticker_only'}}))
            (p/'timing.json').write_text(json.dumps({'cuda_peak_reserved_bytes':1000}))
            (root/'run_manifest.json').write_text(json.dumps({'status':'PILOT_VERIFIED'}))
        elif '--run' in command:
            state={'status':'COMPLETED','jobs':jobs}
            (root/'run_manifest.json').write_text(json.dumps(state))
            with zipfile.ZipFile(root.parent/(root.name+'.zip'),'w') as z:
                for name in ('complete.json','metadata.json','best.pt','last.pt','history.csv','predictions.npz','total_metrics.csv'):
                    z.writestr(root.name+'/runs/example/'+name,'fixture')
    ns['execute']=execute
    fake=types.ModuleType('IPython.display')
    fake.FileLink=lambda path:path
    links=[]
    fake.display=links.append
    monkeypatch.setitem(sys.modules,'IPython.display',fake)
    exec(compile(CELL2,'cell2','exec'),ns)
    exec(compile(CELL3,'cell3','exec'),ns)
    assert len(commands)==3 and links
    assert ns['PILOT_OK']


def test_failed_pilot_prevents_full_run(tmp_path,monkeypatch):
    ns,work=setup(tmp_path,monkeypatch)
    commands=[]
    def fail(command,*args,**kwargs):
        commands.append(command)
        if '--pilot' in command:
            raise RuntimeError('simulated CUDA OOM')
    ns['execute']=fail
    with pytest.raises(RuntimeError,match='CUDA OOM'):
        exec(compile(CELL2,'cell2','exec'),ns)
    with pytest.raises(RuntimeError,match='cell 2'):
        exec(compile(CELL3,'cell3','exec'),ns)
    assert not any('--run' in command for command in commands)
