"""Tests for modules.comfyui_api using mocked HTTP sessions."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from modules.comfyui_api import ComfyUIClient, ComfyUIError


def _mock_response(json_data: object = None, json_error: Exception | None = None) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    if json_error is not None:
        resp.json.side_effect = json_error
    else:
        resp.json.return_value = json_data
    return resp


def _make_client() -> ComfyUIClient:
    client = ComfyUIClient(server_url="http://127.0.0.1:8188/")
    client.session = MagicMock()
    return client


def test_check_connection() -> None:
    client = _make_client()
    client.session.get.return_value = _mock_response({})
    assert client.check_connection() is True

    client.session.get.side_effect = requests.ConnectionError("refused")
    assert client.check_connection() is False


def test_upload_image_success_and_errors(tmp_path: Path) -> None:
    img = tmp_path / "front.png"
    img.write_bytes(b"data")

    client = _make_client()
    client.session.post.return_value = _mock_response(
        {"name": "front.png", "subfolder": "product_references/p1"}
    )
    assert client.upload_image(img, subfolder="product_references/p1") == (
        "product_references/p1/front.png"
    )

    client.session.post.return_value = _mock_response({"name": "front.png", "subfolder": ""})
    assert client.upload_image(img, subfolder="") == "front.png"

    with pytest.raises(FileNotFoundError):
        client.upload_image(tmp_path / "missing.png")

    client.session.post.return_value = _mock_response([])
    with pytest.raises(ComfyUIError, match="non-object"):
        client.upload_image(img)

    client.session.post.return_value = _mock_response({})
    with pytest.raises(ComfyUIError, match="valid filename"):
        client.upload_image(img)

    client.session.post.return_value = _mock_response(json_error=ValueError("bad json"))
    with pytest.raises(ComfyUIError, match="invalid JSON"):
        client.upload_image(img)


def test_queue_prompt_success_and_errors() -> None:
    client = _make_client()
    with pytest.raises(ValueError):
        client.queue_prompt({})

    client.session.post.return_value = _mock_response({"prompt_id": "pid-1"})
    assert client.queue_prompt({"1": {}}) == "pid-1"
    assert "pid-1" in client.submitted_prompt_ids

    client.session.post.return_value = _mock_response(
        {"prompt_id": "pid-2", "node_errors": {"1": "bad"}}
    )
    with pytest.raises(ComfyUIError, match="node errors"):
        client.queue_prompt({"1": {}})
    assert "pid-2" not in client.submitted_prompt_ids

    client.session.post.return_value = _mock_response([])
    with pytest.raises(ComfyUIError, match="non-object"):
        client.queue_prompt({"1": {}})


def test_get_queue_and_prompt_states() -> None:
    client = _make_client()
    client.session.get.return_value = _mock_response(
        {"queue_running": [[0, "r1"]], "queue_pending": [{"prompt_id": "q1"}]}
    )
    assert client.get_prompt_state("r1") == "running"
    assert client.get_prompt_state("q1") == "queued"

    client.session.get.side_effect = [
        _mock_response({"queue_running": [], "queue_pending": []}),
        _mock_response({"c1": {"status": {"completed": True}}}),
    ]
    assert client.get_prompt_state("c1") == "completed"

    client.session.get.side_effect = [
        _mock_response({"queue_running": [], "queue_pending": []}),
        _mock_response({"e1": {"status": {"status_str": "error"}}}),
    ]
    assert client.get_prompt_state("e1") == "failed"

    client.session.get.side_effect = [
        _mock_response({"queue_running": [], "queue_pending": []}),
        _mock_response({}),
    ]
    assert client.get_prompt_state("u1") == "unknown"


def test_get_history_rejects_non_dict() -> None:
    client = _make_client()
    client.session.get.return_value = _mock_response([])
    with pytest.raises(ComfyUIError, match="non-object"):
        client.get_history("pid-1")


def test_cancel_queued_prompt_never_calls_interrupt() -> None:
    client = _make_client()

    # Running prompt: must NOT delete or interrupt
    client.session.get.return_value = _mock_response(
        {"queue_running": [[0, "run-1"]], "queue_pending": []}
    )
    res_running = client.cancel_queued_prompt("run-1")
    assert res_running["state"] == "running" and res_running["cancelled"] is False
    client.session.post.assert_not_called()

    # Pending prompt: deletes only that prompt via /queue
    client.session.get.side_effect = [
        _mock_response({"queue_running": [], "queue_pending": [[1, "pend-1"]]}),
        _mock_response({"queue_running": [], "queue_pending": []}),
    ]
    client.session.post.return_value = _mock_response({})
    res_pending = client.cancel_queued_prompt("pend-1")
    assert res_pending["cancelled"] is True
    assert res_pending["state"] == "removed"
    called_url = client.session.post.call_args.args[0]
    called_json = client.session.post.call_args.kwargs["json"]
    assert called_url.endswith("/queue")
    assert "/interrupt" not in called_url
    assert called_json == {"delete": ["pend-1"]}


def test_wait_for_completion_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("modules.comfyui_api.time.sleep", lambda _: None)
    client = _make_client()

    client.session.get.return_value = _mock_response(
        {"pid-1": {"status": {"completed": True}, "outputs": {"187": {}}}}
    )
    record = client.wait_for_completion("pid-1", poll_interval=0.01, timeout=1.0)
    assert record["outputs"] == {"187": {}}

    client.session.get.return_value = _mock_response(
        {"pid-2": {"status": {"status_str": "error", "messages": ["boom"]}}}
    )
    with pytest.raises(ComfyUIError, match="execution failed"):
        client.wait_for_completion("pid-2", poll_interval=0.01, timeout=1.0)

    client.session.get.return_value = _mock_response(
        {"pid-3": {"status": {"completed": True, "success": False}}}
    )
    with pytest.raises(ComfyUIError, match="unsuccessful"):
        client.wait_for_completion("pid-3", poll_interval=0.01, timeout=1.0)

    client.session.get.return_value = _mock_response({})
    with pytest.raises(TimeoutError):
        client.wait_for_completion("pid-4", poll_interval=0.01, timeout=0.01)
