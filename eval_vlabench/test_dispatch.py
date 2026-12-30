"""Regression tests for VLABench worker output collection."""

import json
import runpy
import sys
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("record_retry", [True, False])
def test_retry_ignores_video_from_interrupted_merge(tmp_path, monkeypatch, record_retry):
    outcomes = iter([True, False])

    class Evaluator:
        def __init__(self, save_dir, visulization, **kwargs):
            self.output = Path(save_dir) / "select_fruit"
            self.record = visulization

        def evaluate(self, policy):
            success = next(outcomes)
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "detail_info.json").write_text(json.dumps([{"success": success}]))
            if self.record:
                videos = self.output / "videos"
                videos.mkdir(exist_ok=True)
                (videos / f"0_success_{success}_progress_{float(success):.2f}.mp4").touch()

    # Run the real worker and collector in-process without a simulator or model server.
    main = Mock()
    main._load_json.return_value = {"select_fruit": [{}]}
    monkeypatch.setitem(sys.modules, "main", main)
    monkeypatch.setitem(sys.modules, "tyro", Mock())
    monkeypatch.setitem(sys.modules, "VLABench.evaluation.evaluator", SimpleNamespace(Evaluator=Evaluator))
    monkeypatch.setattr("multiprocessing.get_context", lambda _: SimpleNamespace(Process=Thread, Queue=Queue))
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    dispatch = runpy.run_path(str(Path(__file__).with_name("dispatch.py")))
    args = dispatch["Args"](model_path="unused", eval_track="test", save_dir=str(tmp_path))

    # Fail after the worker has written its success video, before the collector moves it.
    task_dir = tmp_path / "select_fruit"
    task_dir.mkdir()
    obstruction = task_dir / "worker_logs"
    obstruction.touch()
    with pytest.raises(FileExistsError):
        dispatch["run"](args)
    obstruction.unlink()
    (previous_video,) = tmp_path.rglob("0_success_True_progress_1.00.mp4")

    args.visualization = record_retry
    dispatch["run"](args)
    manifest = json.loads((tmp_path / "dispatch_manifest.json").read_text())
    result = manifest["results"][0]
    assert result["ok"] and result["detail_records"] == 1
    assert json.loads((task_dir / "detail_info.json").read_text())[0]["success"] is False
    assert manifest["metrics"]["select_fruit"]["success_rate"] == 0.0
    assert len(result["videos"]) == int(record_retry)
    assert previous_video.is_file()
