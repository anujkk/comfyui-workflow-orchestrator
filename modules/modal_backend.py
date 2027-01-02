"""Thin local client adapter for the deployed Modal ComfyUI worker.

`modal` is imported lazily so local-only installs and CI tests do not require it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from modules.file_utils import is_valid_png_bytes

DEFAULT_APP_NAME = "comfyui-flux2-klein-worker"
DEFAULT_CLS_NAME = "ComfyUIWorker"
REQUIRED_REFERENCE_VIEWS = ("front", "back", "three_quarter", "side")


class ModalBackendError(RuntimeError):
    """Raised when a Modal remote execution operation fails."""


def _import_modal() -> Any:
    try:
        import modal
    except ImportError as exc:
        raise ModalBackendError(
            "Modal SDK is not installed. Install optional Modal dependencies with: "
            "python -m pip install -r requirements-modal.txt"
        ) from exc
    return modal


def _is_valid_png_bytes(data: Any) -> bool:
    return is_valid_png_bytes(data)


class ModalBackend:
    """Submits, polls, reconnects to, and saves outputs from a deployed Modal worker."""

    def __init__(
        self,
        app_name: str = DEFAULT_APP_NAME,
        cls_name: str = DEFAULT_CLS_NAME,
        gpu: str | None = None,
    ) -> None:
        self.app_name = app_name
        self.cls_name = cls_name
        self.gpu = gpu.strip() if isinstance(gpu, str) and gpu.strip() else None

    def _get_worker(self) -> Any:
        modal = _import_modal()
        try:
            cls = modal.Cls.from_name(self.app_name, self.cls_name)
            if self.gpu:
                cls = cls.with_options(gpu=self.gpu)
            return cls()
        except Exception as exc:
            raise ModalBackendError(
                f"Could not connect to deployed Modal worker {self.app_name}/{self.cls_name}. "
                f"Ensure it is deployed (`python -m modal deploy modal_app/app.py`). "
                f"Details: {type(exc).__name__}: {exc}"
            ) from exc

    def spawn_prompt(
        self,
        *,
        workflow: dict[str, Any],
        reference_images: Mapping[str, str | Path],
        prompt: str,
        enabled_aspects: set[str],
        seed: int,
        product_id: str,
        prompt_id: str,
        job_id: str,
    ) -> str:
        """Spawn one prompt generation call on Modal and return its FunctionCall ID."""
        missing = [view for view in REQUIRED_REFERENCE_VIEWS if view not in reference_images]
        if missing:
            raise ValueError("Missing reference image view(s): " + ", ".join(missing))

        ref_bytes: dict[str, bytes] = {}
        for view in REQUIRED_REFERENCE_VIEWS:
            path = Path(reference_images[view])
            if not path.is_file():
                raise FileNotFoundError(f"Reference image not found: {path}")
            ref_bytes[view] = path.read_bytes()

        worker = self._get_worker()
        try:
            call = worker.generate.spawn(
                workflow=workflow,
                reference_images_bytes=ref_bytes,
                prompt=prompt,
                enabled_aspects=sorted(enabled_aspects),
                seed=seed,
                product_id=product_id,
                prompt_id=prompt_id,
                job_id=job_id,
            )
            call_id = getattr(call, "object_id", None)
            if not isinstance(call_id, str) or not call_id:
                raise ModalBackendError(f"Modal did not return a valid call ID: {call!r}")
            return call_id
        except ModalBackendError:
            raise
        except Exception as exc:
            raise ModalBackendError(
                f"Failed to submit prompt to Modal worker: {type(exc).__name__}: {exc}"
            ) from exc

    def _terminal_error_types(self, modal: Any) -> tuple[type[BaseException], ...]:
        exc_mod = getattr(modal, "exception", None)
        names = (
            "NotFoundError",
            "OutputExpiredError",
            "RemoteError",
            "ExecutionError",
            "FunctionTimeoutError",
            "FunctionCallError",
            "InputCancellation",
        )
        return tuple(
            cls for name in names if (cls := getattr(exc_mod, name, None)) is not None
        )

    def _timeout_error_types(self, modal: Any) -> tuple[type[BaseException], ...]:
        types: list[type[BaseException]] = [TimeoutError]
        modal_timeout = getattr(getattr(modal, "exception", None), "TimeoutError", None)
        if modal_timeout is not None and modal_timeout is not TimeoutError:
            types.append(modal_timeout)
        return tuple(types)

    def get_call_status(self, call_id: str) -> tuple[str, Any]:
        """Inspect a previously spawned Modal FunctionCall without blocking long.

        Returns:
            ("completed", result_dict) if the call finished successfully.
            ("running", None) if the call is still queued or executing.
            ("failed", error_message) if the call expired, failed, or was cancelled.

        Raises:
            ModalBackendError on transient/transport errors so callers do not
            submit duplicate jobs.
        """
        modal = _import_modal()
        terminal_errors = self._terminal_error_types(modal)
        timeout_errors = self._timeout_error_types(modal)
        try:
            call = modal.FunctionCall.from_id(call_id)
            result = call.get(timeout=0.05)
            if not isinstance(result, dict):
                return "failed", f"Unexpected Modal result type: {type(result).__name__}"
            return "completed", result
        except timeout_errors:
            return "running", None
        except terminal_errors as exc:
            return "failed", f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            raise ModalBackendError(
                f"Could not verify state for Modal call {call_id}; "
                f"refusing to submit a duplicate. Details: {type(exc).__name__}: {exc}"
            ) from exc

    def wait_for_call(
        self,
        call_id: str,
        poll_interval: float = 2.0,
        timeout: float = 900.0,
    ) -> dict[str, Any]:
        """Wait for a Modal FunctionCall to finish, allowing KeyboardInterrupt."""
        if poll_interval <= 0 or timeout <= 0:
            raise ValueError("poll_interval and timeout must be greater than zero.")

        modal = _import_modal()
        terminal_errors = self._terminal_error_types(modal)
        timeout_errors = self._timeout_error_types(modal)
        call = modal.FunctionCall.from_id(call_id)
        started = time.monotonic()

        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting {timeout:.0f}s for Modal call {call_id}."
                )
            try:
                result = call.get(timeout=min(poll_interval, remaining))
            except timeout_errors:
                continue
            except terminal_errors as exc:
                raise ModalBackendError(
                    f"Modal call {call_id} failed: {type(exc).__name__}: {exc}"
                ) from exc
            except Exception as exc:
                raise ModalBackendError(
                    f"Error while waiting for Modal call {call_id}: {type(exc).__name__}: {exc}"
                ) from exc

            if not isinstance(result, dict):
                raise ModalBackendError(
                    f"Modal call {call_id} returned non-object result: {type(result).__name__}"
                )
            return result

    @staticmethod
    def write_outputs_atomically(
        prompt_directory: str | Path,
        outputs: Mapping[str, Any],
    ) -> dict[str, str]:
        """Validate and atomically save returned PNG bytes into prompt_directory."""
        destination_dir = Path(prompt_directory)
        destination_dir.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}

        for aspect, item in outputs.items():
            if not isinstance(item, dict):
                raise ModalBackendError(
                    f"Invalid output entry for aspect {aspect!r}: expected object."
                )
            filename = item.get("filename")
            raw = item.get("bytes")
            if not isinstance(filename, str) or not filename or Path(filename).name != filename:
                raise ModalBackendError(
                    f"Invalid output filename for aspect {aspect!r}: {filename!r}"
                )
            if not _is_valid_png_bytes(raw):
                raise ModalBackendError(
                    f"Output PNG for aspect {aspect!r} failed signature/size validation."
                )
            target = destination_dir / filename
            temp = target.with_suffix(target.suffix + ".tmp")
            temp.write_bytes(bytes(raw))
            temp.replace(target)
            saved[aspect] = str(target.resolve())

        return saved
