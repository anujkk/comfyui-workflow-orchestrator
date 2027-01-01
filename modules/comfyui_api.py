"""
ComfyUI HTTP API client.

Responsibilities:
- Check whether the ComfyUI server is reachable.
- Upload local reference images.
- Submit an API-format workflow.
- Wait for a prompt to finish using the history endpoint.
- Retrieve the final execution record.

This module does not build or modify workflows. Use modules/workflow.py
for workflow loading and injection.

Dependencies:
    pip install requests
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

import requests


class ComfyUIError(RuntimeError):
    """Raised when a ComfyUI API operation fails."""


class ComfyUIClient:
    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8188",
        request_timeout: float = 30.0,
        client_id: str | None = None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.request_timeout = request_timeout
        self.client_id = client_id or str(uuid.uuid4())
        self.session = requests.Session()
        self.submitted_prompt_ids: set[str] = set()

    def check_connection(self) -> bool:
        """Return True if ComfyUI responds to GET /system_stats."""
        try:
            response = self.session.get(
                f"{self.server_url}/system_stats",
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            return True
        except requests.RequestException:
            return False

    def upload_image(
        self,
        image_path: str | Path,
        subfolder: str = "product_references",
        image_type: str = "input",
        overwrite: bool = True,
    ) -> str:
        """
        Upload one local image to ComfyUI and return its ComfyUI filename.

        The returned name is what should be injected into a LoadImage node.
        """
        path = Path(image_path)

        if not path.is_file():
            raise FileNotFoundError(f"Reference image not found: {path}")

        data = {
            "type": image_type,
            "overwrite": "true" if overwrite else "false",
            "subfolder": subfolder,
        }

        try:
            with path.open("rb") as image_file:
                response = self.session.post(
                    f"{self.server_url}/upload/image",
                    data=data,
                    files={
                        "image": (
                            path.name,
                            image_file,
                            "application/octet-stream",
                        )
                    },
                    timeout=self.request_timeout,
                )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            raise ComfyUIError(
                f"Failed to upload reference image {path.name}: {exc}"
            ) from exc
        except ValueError as exc:
            raise ComfyUIError(
                f"ComfyUI returned invalid JSON while uploading {path.name}."
            ) from exc

        if not isinstance(result, dict):
            raise ComfyUIError(
                f"ComfyUI returned a non-object upload response for {path.name}."
            )

        filename = result.get("name")
        returned_subfolder = result.get("subfolder", subfolder)

        if not isinstance(filename, str) or not filename:
            raise ComfyUIError(
                f"Upload response did not contain a valid filename: {result}"
            )

        # LoadImage expects the filename relative to ComfyUI's input directory.
        return (
            f"{returned_subfolder}/{filename}"
            if returned_subfolder
            else filename
        )

    def upload_reference_images(
        self,
        reference_images: Mapping[str, str | Path],
        subfolder: str = "product_references",
    ) -> dict[str, str]:
        """Upload all four views and return their ComfyUI filenames."""
        required_views = ("front", "back", "three_quarter", "side")
        missing = [view for view in required_views if view not in reference_images]

        if missing:
            raise ValueError(
                "Missing reference image view(s): " + ", ".join(missing)
            )

        uploaded: dict[str, str] = {}
        for view in required_views:
            uploaded[view] = self.upload_image(
                reference_images[view],
                subfolder=subfolder,
            )

        return uploaded

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        """Submit an API-format workflow and return its prompt_id."""
        if not isinstance(workflow, dict) or not workflow:
            raise ValueError("workflow must be a non-empty dictionary.")

        payload = {
            "prompt": workflow,
            "client_id": self.client_id,
        }

        try:
            response = self.session.post(
                f"{self.server_url}/prompt",
                json=payload,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            details = ""
            if exc.response is not None:
                details = f" Response: {exc.response.text[:2000]}"
            raise ComfyUIError(
                f"Failed to submit workflow to ComfyUI: {exc}.{details}"
            ) from exc
        except ValueError as exc:
            raise ComfyUIError(
                "ComfyUI returned invalid JSON when submitting the workflow."
            ) from exc

        if not isinstance(result, dict):
            raise ComfyUIError(
                "ComfyUI returned a non-object response when submitting the workflow."
            )

        prompt_id = result.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyUIError(
                f"ComfyUI did not return a prompt_id: {result}"
            )

        if result.get("node_errors"):
            raise ComfyUIError(
                f"ComfyUI reported node errors: {result['node_errors']}"
            )

        self.submitted_prompt_ids.add(prompt_id)
        return prompt_id

    def get_queue(self) -> dict[str, Any]:
        """Return ComfyUI running and pending queue snapshots."""
        try:
            response = self.session.get(
                f"{self.server_url}/queue", timeout=self.request_timeout
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as exc:
            raise ComfyUIError(f"Failed to inspect ComfyUI queue: {exc}") from exc
        except ValueError as exc:
            raise ComfyUIError("ComfyUI returned invalid queue JSON.") from exc
        if not isinstance(data, dict):
            raise ComfyUIError("ComfyUI queue response was not an object.")
        return data

    @staticmethod
    def _queue_ids(entries: Any) -> set[str]:
        """Extract prompt IDs from ComfyUI queue tuples/dictionaries."""
        ids: set[str] = set()
        if not isinstance(entries, list):
            return ids
        for entry in entries:
            prompt_id = None
            if isinstance(entry, (list, tuple)) and len(entry) > 1:
                prompt_id = entry[1]
            elif isinstance(entry, dict):
                prompt_id = entry.get("prompt_id")
            if isinstance(prompt_id, str) and prompt_id:
                ids.add(prompt_id)
        return ids

    def get_prompt_state(self, prompt_id: str) -> str:
        """Return queued, running, completed, failed, or unknown."""
        queue = self.get_queue()
        if prompt_id in self._queue_ids(queue.get("queue_running", [])):
            return "running"
        if prompt_id in self._queue_ids(queue.get("queue_pending", [])):
            return "queued"
        history = self.get_history(prompt_id)
        if history is not None:
            status = history.get("status", {})
            if isinstance(status, dict):
                if status.get("status_str") == "error" or status.get("success") is False:
                    return "failed"
                if status.get("completed"):
                    return "completed"
        return "unknown"

    def cancel_queued_prompt(self, prompt_id: str) -> dict[str, Any]:
        """Remove this prompt only if it is pending; never globally interrupt execution.

        ComfyUI's /interrupt endpoint is global and is deliberately not used.
        """
        queue = self.get_queue()
        running = self._queue_ids(queue.get("queue_running", []))
        pending = self._queue_ids(queue.get("queue_pending", []))
        if prompt_id in running:
            return {"state": "running", "cancelled": False,
                    "reason": "Prompt is executing; global interrupt was not called."}
        if prompt_id not in pending:
            state = self.get_prompt_state(prompt_id)
            return {"state": state, "cancelled": False,
                    "reason": "Prompt is not in the pending queue."}
        try:
            response = self.session.post(
                f"{self.server_url}/queue", json={"delete": [prompt_id]},
                timeout=self.request_timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise ComfyUIError(f"Failed to remove queued prompt {prompt_id}: {exc}") from exc
        verify = self.get_queue()
        still_pending = prompt_id in self._queue_ids(verify.get("queue_pending", []))
        still_running = prompt_id in self._queue_ids(verify.get("queue_running", []))
        return {
            "state": "running" if still_running else ("queued" if still_pending else "removed"),
            "cancelled": not still_pending and not still_running,
            "reason": "Pending prompt removal requested; queue state verified.",
        }

    def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        """Return this prompt's history record, or None if not available yet."""
        safe_id = quote(prompt_id, safe="")
        try:
            response = self.session.get(
                f"{self.server_url}/history/{safe_id}",
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            result = response.json()
        except requests.RequestException as exc:
            raise ComfyUIError(
                f"Failed to retrieve ComfyUI history for {prompt_id}: {exc}"
            ) from exc
        except ValueError as exc:
            raise ComfyUIError(
                f"ComfyUI returned invalid history JSON for {prompt_id}."
            ) from exc

        if not isinstance(result, dict):
            raise ComfyUIError(
                f"ComfyUI returned a non-object history response for {prompt_id}."
            )

        record = result.get(prompt_id)
        return record if isinstance(record, dict) else None

    def wait_for_completion(
        self,
        prompt_id: str,
        poll_interval: float = 1.0,
        timeout: float = 3600.0,
    ) -> dict[str, Any]:
        """
        Poll ComfyUI history until execution completes or fails.

        Returns the completed history record. Raises ComfyUIError on timeout
        or when ComfyUI reports an execution error.
        """
        if poll_interval <= 0:
            raise ValueError("poll_interval must be greater than zero.")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")

        started = time.monotonic()

        while time.monotonic() - started < timeout:
            record = self.get_history(prompt_id)

            if record is not None:
                status = record.get("status", {})
                if isinstance(status, dict):
                    completed = status.get("completed", False)
                    status_str = status.get("status_str", "")
                    messages = status.get("messages", [])

                    if status_str == "error":
                        raise ComfyUIError(
                            f"ComfyUI execution failed for {prompt_id}. "
                            f"Messages: {messages}"
                        )

                    if completed:
                        if status.get("success", True) is False:
                            raise ComfyUIError(
                                f"ComfyUI reported unsuccessful execution "
                                f"for {prompt_id}. Messages: {messages}"
                            )
                        return record

            time.sleep(poll_interval)

        raise TimeoutError(
            f"Timed out waiting {timeout:.0f}s for ComfyUI prompt {prompt_id}."
        )

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> "ComfyUIClient":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
