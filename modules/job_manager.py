"""Job orchestration with per-aspect output validation and resume support."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable
import glob
import json
import re
import secrets
import time

from modules.comfyui_api import ComfyUIClient
from modules.file_utils import atomic_write_json, is_valid_png_file
from modules.workflow import (
    OUTPUT_NODES,
    inject_workflow_data,
    load_workflow,
    save_workflow,
)


class JobManagerError(RuntimeError):
    """Raised when a generation job cannot be prepared or executed."""


def generate_job_id() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"JOB_{timestamp}_{secrets.token_hex(4).upper()}"


def _safe_component(value: str, field_name: str) -> str:
    value = str(value).strip()
    if not value or value in {".", ".."}:
        raise ValueError(f"{field_name} must be a non-empty directory name.")
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', value):
        raise ValueError(f"{field_name} contains invalid folder characters: {value!r}")
    return value


class JobManager:
    def __init__(
        self,
        project_root: str | Path,
        products_directory: str | Path,
        workflow_path: str | Path,
        comfyui_client: ComfyUIClient | None = None,
        poll_interval: float = 2,
        timeout: float = 3600,
        backend: str = "local",
        modal_backend: Any | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.products_directory = Path(products_directory).resolve()
        self.workflow_path = Path(workflow_path).resolve()
        self.comfyui_client = comfyui_client
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.backend = backend
        self.modal_backend = modal_backend
        if backend not in {"local", "modal"}:
            raise ValueError(f"Unsupported backend: {backend!r}. Expected 'local' or 'modal'.")
        if backend == "local" and comfyui_client is None:
            raise ValueError("comfyui_client is required when backend='local'.")
        if backend == "modal" and modal_backend is None:
            raise ValueError("modal_backend is required when backend='modal'.")
        if poll_interval <= 0 or timeout <= 0:
            raise ValueError("poll_interval and timeout must be greater than zero.")
        if not self.workflow_path.is_file():
            raise FileNotFoundError(f"Workflow file not found: {self.workflow_path}")
        self.logs_directory = self.project_root / "logs" / "jobs"
        self.logs_directory.mkdir(parents=True, exist_ok=True)

    def create_job_directory(
        self, product_id: str, job_id: str | None = None, *, allow_existing: bool = False
    ) -> tuple[str, Path]:
        product_id = _safe_component(product_id, "product_id")
        job_id = _safe_component(job_id or generate_job_id(), "job_id")
        product_directory = self.products_directory / product_id
        if not product_directory.is_dir():
            raise FileNotFoundError(f"Product directory does not exist: {product_directory}")
        job_directory = product_directory / "output" / job_id
        job_directory.mkdir(parents=True, exist_ok=allow_existing)
        (self.logs_directory / job_id).mkdir(parents=True, exist_ok=True)
        return job_id, job_directory

    @staticmethod
    def _is_valid_png(path: Path) -> bool:
        """Check PNG signature, chunk structure (IHDR/IDAT/IEND), and CRCs."""
        return is_valid_png_file(path)

    def find_valid_aspect_outputs(
        self, prompt_directory: str | Path, product_id: str, prompt_id: str
    ) -> dict[str, list[str]]:
        """
        Find valid Pixaroma PNG outputs, including its collision suffix (_001).

        A matching file must have the exact aspect-specific base name, optionally
        followed by a numeric collision suffix, and a valid PNG signature.
        """
        directory = Path(prompt_directory)
        found: dict[str, list[str]] = {}
        for aspect, (_, suffix) in OUTPUT_NODES.items():
            base = f"{product_id}_{prompt_id}_{suffix}"
            candidates = sorted(
                directory.glob(f"{glob.escape(base)}*.png"),
                key=lambda p: (len(p.name), p.name.casefold()),
            )
            valid = []
            for candidate in candidates:
                tail = candidate.stem[len(base):] if candidate.stem.startswith(base) else "!"
                if tail == "" or (tail.startswith("_") and tail[1:].isascii() and tail[1:].isdigit()):
                    if self._is_valid_png(candidate):
                        valid.append(str(candidate.resolve()))
            found[aspect] = valid
        return found

    @staticmethod
    def _aspect_status(outputs: dict[str, list[str]]) -> dict[str, str]:
        return {
            aspect: ("completed" if paths else "missing")
            for aspect, paths in outputs.items()
        }

    def run_prompt(
        self,
        *,
        product_id: str,
        job_id: str,
        job_directory: str | Path,
        prompt_data: dict[str, Any],
        reference_images: dict[str, str | Path],
        uploaded_reference_images: dict[str, str],
        base_workflow: dict[str, Any],
        seed: int,
        existing_outputs: dict[str, list[str]] | None = None,
        on_prompt_submitted: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        product_id = _safe_component(product_id, "product_id")
        prompt_id = _safe_component(prompt_data.get("id", ""), "prompt id")
        prompt_text = str(prompt_data.get("prompt", "")).strip()
        if not prompt_text:
            raise JobManagerError(f"Prompt {prompt_id} has empty prompt text.")

        prompt_directory = Path(job_directory).resolve() / prompt_id
        prompt_directory.mkdir(parents=True, exist_ok=True)
        before = (
            existing_outputs
            if existing_outputs is not None
            else self.find_valid_aspect_outputs(prompt_directory, product_id, prompt_id)
        )
        enabled_aspects = {
            aspect for aspect, paths in before.items() if not paths
        }
        aspect_status = self._aspect_status(before)

        result: dict[str, Any] = {
            "product_id": product_id,
            "job_id": job_id,
            "prompt_id": prompt_id,
            "prompt_name": prompt_data.get("name", ""),
            "status": "running",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "output_directory": str(prompt_directory),
            "aspect_status": aspect_status,
            "outputs_by_aspect": before,
            "seed": seed,
            "comfyui_prompt_id": None,
            "duration_seconds": None,
            "error": None,
        }

        if not enabled_aspects:
            result["status"] = "completed"
            result["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            result["duration_seconds"] = 0
            result["reused_existing_outputs"] = True
            return result

        workflow = inject_workflow_data(
            workflow=base_workflow,
            reference_images=uploaded_reference_images,
            prompt=prompt_text,
            output_directory=prompt_directory,
            product_id=product_id,
            prompt_id=prompt_id,
            enabled_aspects=enabled_aspects,
            seed=seed,
        )
        snapshot_path = self.logs_directory / job_id / f"{prompt_id}_workflow.json"
        save_workflow(workflow, snapshot_path)
        result["workflow_snapshot"] = str(snapshot_path)
        result["enabled_aspects_this_run"] = sorted(enabled_aspects)

        started_clock = time.monotonic()
        try:
            comfyui_prompt_id = self.comfyui_client.queue_prompt(workflow)
            result["comfyui_prompt_id"] = comfyui_prompt_id
            if on_prompt_submitted is not None:
                on_prompt_submitted(comfyui_prompt_id)
            history = self.comfyui_client.wait_for_completion(
                prompt_id=comfyui_prompt_id,
                poll_interval=self.poll_interval,
                timeout=self.timeout,
            )
            result["comfyui_outputs"] = history.get("outputs", {})
            result["comfyui_status"] = history.get("status", {})
            after = self.find_valid_aspect_outputs(
                prompt_directory, product_id, prompt_id
            )
            result["outputs_by_aspect"] = after
            result["aspect_status"] = self._aspect_status(after)
            missing_after = [
                aspect for aspect, paths in after.items() if not paths
            ]
            if missing_after:
                result["status"] = "failed"
                result["error"] = (
                    "ComfyUI finished, but expected valid PNG output(s) are missing: "
                    + ", ".join(missing_after)
                )
            else:
                result["status"] = "completed"
        except Exception as exc:
            # A ComfyUI history/network error may occur after files were saved.
            # Preserve any files that did make it to disk for the next resume.
            after = self.find_valid_aspect_outputs(
                prompt_directory, product_id, prompt_id
            )
            result["outputs_by_aspect"] = after
            result["aspect_status"] = self._aspect_status(after)
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            result["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            result["duration_seconds"] = round(time.monotonic() - started_clock, 2)
        return result

    def save_job_report(self, job_id: str, report: dict[str, Any]) -> Path:
        path = self.logs_directory / job_id / "job_report.json"
        return atomic_write_json(path, report)

    def _read_job_report(self, job_id: str) -> dict[str, Any]:
        path = self.logs_directory / job_id / "job_report.json"
        if not path.is_file():
            raise JobManagerError(f"Cannot resume: job report not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise JobManagerError(f"Cannot read job report {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise JobManagerError(f"Job report {path} must be a JSON object.")
        prompts = data.get("prompts", [])
        if not isinstance(prompts, list) or any(not isinstance(item, dict) for item in prompts):
            raise JobManagerError(f"Job report {path} has an invalid 'prompts' field.")
        return data

    @staticmethod
    def _update_prompt_counts(report: dict[str, Any], selected_ids: set[str]) -> None:
        selected_entries = [
            item for item in report.get("prompts", [])
            if item.get("prompt_id") in selected_ids
        ]
        report["completed_prompts"] = sum(
            item.get("status") == "completed" for item in selected_entries
        )
        report["failed_prompts"] = sum(
            item.get("status") != "completed" for item in selected_entries
        )

    def _apply_modal_result(
        self,
        *,
        result: dict[str, Any],
        remote_result: dict[str, Any],
        job_id: str,
        prompt_id: str,
        product_id: str,
        prompt_directory: Path,
        recovered: bool = False,
    ) -> None:
        remote_outputs = remote_result.get("outputs")
        if isinstance(remote_outputs, dict) and remote_outputs:
            self.modal_backend.write_outputs_atomically(prompt_directory, remote_outputs)

        snapshot = remote_result.get("workflow_snapshot")
        if isinstance(snapshot, dict):
            snapshot_path = self.logs_directory / job_id / f"{prompt_id}_workflow.json"
            save_workflow(snapshot, snapshot_path)
            result["workflow_snapshot"] = str(snapshot_path)

        for src_key, dst_key in (
            ("comfyui_prompt_id", "comfyui_prompt_id"),
            ("comfyui_outputs", "comfyui_outputs"),
            ("comfyui_status", "comfyui_status"),
            ("timings", "remote_timings"),
            ("vram", "vram"),
            ("estimated_gpu_cost_usd", "estimated_gpu_cost_usd"),
        ):
            if src_key in remote_result:
                result[dst_key] = remote_result[src_key]

        if recovered:
            result["recovered_existing_modal_call"] = True

        after = self.find_valid_aspect_outputs(prompt_directory, product_id, prompt_id)
        result["outputs_by_aspect"] = after
        result["aspect_status"] = self._aspect_status(after)
        missing_after = [aspect for aspect, paths in after.items() if not paths]
        if missing_after:
            result["status"] = "failed"
            result["error"] = (
                "Modal finished, but expected valid PNG output(s) are missing: "
                + ", ".join(missing_after)
            )
        else:
            result["status"] = "completed"
            result["error"] = None

    def _run_prompt_modal(
        self,
        *,
        product_id: str,
        job_id: str,
        job_directory: Path,
        prompt_data: dict[str, Any],
        prompt_id: str,
        reference_images: dict[str, str | Path],
        base_workflow: dict[str, Any],
        previous: dict[str, Any] | None,
        disk_outputs: dict[str, list[str]],
        report: dict[str, Any],
        active_ref: dict[str, str | None],
    ) -> dict[str, Any]:
        prompt_directory = job_directory / prompt_id
        prompt_directory.mkdir(parents=True, exist_ok=True)
        prompt_text = str(prompt_data.get("prompt", "")).strip()
        if not prompt_text:
            raise JobManagerError(f"Prompt {prompt_id} has empty prompt text.")

        previous_call_id = previous.get("modal_call_id") if previous else None
        if isinstance(previous_call_id, str) and previous_call_id:
            status, payload = self.modal_backend.get_call_status(previous_call_id)
            if status == "completed":
                print(f"  Recovered completed Modal call: {previous_call_id}")
                recovered_result = previous.copy() if previous else {
                    "product_id": product_id,
                    "job_id": job_id,
                    "prompt_id": prompt_id,
                    "prompt_name": prompt_data.get("name", ""),
                }
                self._apply_modal_result(
                    result=recovered_result,
                    remote_result=payload,
                    job_id=job_id,
                    prompt_id=prompt_id,
                    product_id=product_id,
                    prompt_directory=prompt_directory,
                    recovered=True,
                )
                if recovered_result["status"] == "completed":
                    recovered_result["finished_at"] = datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    )
                    return recovered_result
                disk_outputs = recovered_result["outputs_by_aspect"]
            elif status == "running":
                print(
                    f"  Existing Modal call {previous_call_id} is still running; "
                    "waiting for it instead of submitting a duplicate."
                )
                active_ref["prompt_id"] = prompt_id
                active_ref["modal_call_id"] = previous_call_id
                wait_clock = time.monotonic()
                wait_result = previous.copy() if previous else {
                    "product_id": product_id,
                    "job_id": job_id,
                    "prompt_id": prompt_id,
                    "prompt_name": prompt_data.get("name", ""),
                }
                try:
                    remote_payload = self.modal_backend.wait_for_call(
                        previous_call_id,
                        poll_interval=self.poll_interval,
                        timeout=self.timeout,
                    )
                    self._apply_modal_result(
                        result=wait_result,
                        remote_result=remote_payload,
                        job_id=job_id,
                        prompt_id=prompt_id,
                        product_id=product_id,
                        prompt_directory=prompt_directory,
                        recovered=True,
                    )
                    wait_result["finished_at"] = datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    )
                    wait_result["duration_seconds"] = round(time.monotonic() - wait_clock, 2)
                    active_ref["prompt_id"] = None
                    active_ref["modal_call_id"] = None
                    if wait_result["status"] == "completed":
                        return wait_result
                    disk_outputs = wait_result["outputs_by_aspect"]
                except Exception as exc:
                    # Verify whether the call is still running before retrying.
                    recheck_status, _ = self.modal_backend.get_call_status(previous_call_id)
                    if recheck_status == "running":
                        raise JobManagerError(
                            f"Modal call {previous_call_id} is still running; "
                            f"refusing to submit a duplicate. Wait and resume again. "
                            f"Details: {exc}"
                        ) from exc
                    print(f"  Existing Modal call is no longer active: {exc}")
                    disk_outputs = self.find_valid_aspect_outputs(
                        prompt_directory, product_id, prompt_id
                    )
                    active_ref["prompt_id"] = None
                    active_ref["modal_call_id"] = None
            else:
                print(f"  Previous Modal call {previous_call_id} is no longer active ({payload}).")

        print(f"Processing prompt on Modal: {prompt_id}")
        missing = [aspect for aspect in OUTPUT_NODES if not disk_outputs.get(aspect)]
        if disk_outputs and any(disk_outputs.values()):
            print("  Existing valid outputs: " + ", ".join(
                a for a, paths in disk_outputs.items() if paths
            ))
            print("  Generating missing outputs only: " + ", ".join(missing))

        prompt_seed = (
            previous.get("seed")
            if previous and isinstance(previous.get("seed"), int)
            and not isinstance(previous.get("seed"), bool)
            else secrets.randbelow(2**64)
        )
        pending_result: dict[str, Any] = {
            "product_id": product_id,
            "job_id": job_id,
            "prompt_id": prompt_id,
            "prompt_name": prompt_data.get("name", ""),
            "status": "running",
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "output_directory": str(prompt_directory),
            "outputs_by_aspect": disk_outputs,
            "aspect_status": self._aspect_status(disk_outputs),
            "enabled_aspects_this_run": sorted(missing),
            "seed": prompt_seed,
            "modal_call_id": None,
            "comfyui_prompt_id": None,
            "duration_seconds": None,
            "error": None,
        }
        report["prompts"] = [
            item for item in report["prompts"] if item.get("prompt_id") != prompt_id
        ]
        report["prompts"].append(pending_result)
        self.save_job_report(job_id, report)

        started_clock = time.monotonic()
        try:
            call_id = self.modal_backend.spawn_prompt(
                workflow=base_workflow,
                reference_images=reference_images,
                prompt=prompt_text,
                enabled_aspects=set(missing),
                seed=prompt_seed,
                product_id=product_id,
                prompt_id=prompt_id,
                job_id=job_id,
            )
            active_ref["prompt_id"] = prompt_id
            active_ref["modal_call_id"] = call_id
            pending_result["modal_call_id"] = call_id
            pending_result["submitted_at"] = datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
            report["prompts"] = [
                item for item in report["prompts"] if item.get("prompt_id") != prompt_id
            ]
            report["prompts"].append(pending_result)
            self.save_job_report(job_id, report)

            remote_payload = self.modal_backend.wait_for_call(
                call_id,
                poll_interval=self.poll_interval,
                timeout=self.timeout,
            )
            self._apply_modal_result(
                result=pending_result,
                remote_result=remote_payload,
                job_id=job_id,
                prompt_id=prompt_id,
                product_id=product_id,
                prompt_directory=prompt_directory,
            )
            active_ref["prompt_id"] = None
            active_ref["modal_call_id"] = None
        except Exception as exc:
            after = self.find_valid_aspect_outputs(prompt_directory, product_id, prompt_id)
            pending_result["outputs_by_aspect"] = after
            pending_result["aspect_status"] = self._aspect_status(after)
            pending_result["status"] = "failed"
            pending_result["error"] = f"{type(exc).__name__}: {exc}"
            active_ref["prompt_id"] = None
            active_ref["modal_call_id"] = None

        pending_result["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        pending_result["duration_seconds"] = round(time.monotonic() - started_clock, 2)
        return pending_result

    def run_product(
        self,
        *,
        product_id: str,
        reference_images: dict[str, str | Path],
        prompts: list[dict[str, Any]],
        enabled_only: bool = True,
        resume_job_id: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        product_id = _safe_component(product_id, "product_id")
        if resume_job_id and job_id:
            raise ValueError("Specify either resume_job_id or job_id, not both.")
        selected = [p for p in prompts if not enabled_only or p.get("enabled", False)]
        if not selected:
            raise JobManagerError(f"No selected prompts found for {product_id}.")

        if resume_job_id:
            job_id = _safe_component(resume_job_id, "resume_job_id")
            report = self._read_job_report(job_id)
            if report.get("product_id") != product_id:
                raise JobManagerError(
                    f"Job {job_id} belongs to product {report.get('product_id')!r}, "
                    f"not {product_id!r}."
                )
            existing_backend = report.get("backend", "local")
            if existing_backend != self.backend:
                raise JobManagerError(
                    f"Job {job_id} uses backend {existing_backend!r}, not {self.backend!r}."
                )
            job_directory = self.products_directory / product_id / "output" / job_id
            if not job_directory.is_dir():
                raise JobManagerError(f"Job output directory not found: {job_directory}")
            existing = {
                item.get("prompt_id"): item
                for item in report.get("prompts", [])
                if item.get("prompt_id")
            }
            report["resumed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        else:
            if job_id is not None:
                job_id = _safe_component(job_id, "job_id")
            job_id, job_directory = self.create_job_directory(
                product_id, job_id=job_id, allow_existing=job_id is not None
            )
            existing = {}
            report = {
                "job_id": job_id,
                "product_id": product_id,
                "backend": self.backend,
                "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "job_directory": str(job_directory),
                "prompts": [],
            }
            if self.backend == "modal":
                report["modal_app"] = self.modal_backend.app_name
                if getattr(self.modal_backend, "gpu", None):
                    report["modal_gpu"] = self.modal_backend.gpu

        report["backend"] = self.backend
        report["status"] = "running"
        report["prompt_count"] = len(selected)
        report.setdefault("prompts", [])
        selected_ids = {_safe_component(p.get("id", ""), "prompt id") for p in selected}
        active_ref: dict[str, str | None] = {
            "prompt_id": None,
            "comfyui_prompt_id": None,
            "modal_call_id": None,
        }
        self.save_job_report(job_id, report)
        job_clock = time.monotonic()

        try:
            uploaded: dict[str, str] = {}
            if self.backend == "local":
                uploaded = self.comfyui_client.upload_reference_images(
                    reference_images=reference_images,
                    subfolder=f"product_references/{product_id}",
                )
            base_workflow = load_workflow(self.workflow_path)

            for prompt_data in selected:
                prompt_id = _safe_component(prompt_data.get("id", ""), "prompt id")
                prompt_directory = job_directory / prompt_id
                disk_outputs = self.find_valid_aspect_outputs(
                    prompt_directory, product_id, prompt_id
                )
                previous = existing.get(prompt_id)

                # Disk is authoritative. A report's "completed" flag alone is
                # never enough to skip a prompt.
                if all(disk_outputs.get(aspect) for aspect in OUTPUT_NODES):
                    print(f"Skipping prompt with all valid outputs: {prompt_id}")
                    result = previous.copy() if previous else {
                        "product_id": product_id,
                        "job_id": job_id,
                        "prompt_id": prompt_id,
                        "prompt_name": prompt_data.get("name", ""),
                    }
                    result.update({
                        "status": "completed",
                        "aspect_status": self._aspect_status(disk_outputs),
                        "outputs_by_aspect": disk_outputs,
                        "reused_existing_outputs": True,
                    })
                elif self.backend == "modal":
                    result = self._run_prompt_modal(
                        product_id=product_id,
                        job_id=job_id,
                        job_directory=job_directory,
                        prompt_data=prompt_data,
                        prompt_id=prompt_id,
                        reference_images=reference_images,
                        base_workflow=base_workflow,
                        previous=previous,
                        disk_outputs=disk_outputs,
                        report=report,
                        active_ref=active_ref,
                    )
                else:
                    # If the previous Python process stopped after ComfyUI accepted
                    # this prompt, reuse that prompt instead of submitting a duplicate.
                    previous_comfy_id = previous.get("comfyui_prompt_id") if previous else None
                    if isinstance(previous_comfy_id, str) and previous_comfy_id:
                        try:
                            state = self.comfyui_client.get_prompt_state(previous_comfy_id)
                        except Exception as state_exc:
                            raise JobManagerError(
                                f"Could not verify ComfyUI state for existing prompt {previous_comfy_id}; "
                                f"refusing to submit a duplicate. Check ComfyUI connectivity and resume again. "
                                f"Details: {state_exc}"
                            ) from state_exc
                        if state in {"queued", "running"}:
                            print(
                                f"  Existing ComfyUI prompt is {state}; "
                                "waiting for it instead of submitting a duplicate."
                            )
                            active_ref["prompt_id"] = prompt_id
                            active_ref["comfyui_prompt_id"] = previous_comfy_id
                            try:
                                history = self.comfyui_client.wait_for_completion(
                                    prompt_id=previous_comfy_id,
                                    poll_interval=self.poll_interval,
                                    timeout=self.timeout,
                                )
                                recovered = self.find_valid_aspect_outputs(
                                    prompt_directory, product_id, prompt_id
                                )
                                if all(recovered.get(a) for a in OUTPUT_NODES):
                                    result = previous.copy()
                                    result.update({
                                        "status": "completed",
                                        "outputs_by_aspect": recovered,
                                        "aspect_status": self._aspect_status(recovered),
                                        "comfyui_outputs": history.get("outputs", {}),
                                        "recovered_existing_comfyui_prompt": True,
                                    })
                                    report["prompts"] = [
                                        x for x in report["prompts"]
                                        if x.get("prompt_id") != prompt_id
                                    ]
                                    report["prompts"].append(result)
                                    self._update_prompt_counts(report, selected_ids)
                                    self.save_job_report(job_id, report)
                                    active_ref["prompt_id"] = None
                                    active_ref["comfyui_prompt_id"] = None
                                    continue
                                disk_outputs = recovered
                            except Exception as exc:
                                # Do not submit a duplicate if the old request is
                                # still present in ComfyUI or cannot be verified.
                                try:
                                    remaining_state = self.comfyui_client.get_prompt_state(
                                        previous_comfy_id
                                    )
                                except Exception as state_exc:
                                    raise JobManagerError(
                                        f"Could not confirm whether ComfyUI prompt {previous_comfy_id} is "
                                        f"still active; refusing to submit a duplicate. "
                                        f"Details: {exc} | State check: {state_exc}"
                                    ) from exc
                                if remaining_state in {"queued", "running"}:
                                    raise JobManagerError(
                                        f"ComfyUI prompt {previous_comfy_id} is still "
                                        f"{remaining_state}; refusing to submit a duplicate. "
                                        f"Wait for it to finish, then resume again. Details: {exc}"
                                    ) from exc
                                print(f"  Existing ComfyUI prompt is no longer active: {exc}")
                                disk_outputs = self.find_valid_aspect_outputs(
                                    prompt_directory, product_id, prompt_id
                                )
                            active_ref["prompt_id"] = None
                            active_ref["comfyui_prompt_id"] = None

                    print(f"Processing prompt: {prompt_id}")
                    missing = [
                        aspect for aspect in OUTPUT_NODES
                        if not disk_outputs.get(aspect)
                    ]
                    if disk_outputs and any(disk_outputs.values()):
                        print("  Existing valid outputs: " + ", ".join(
                            a for a, paths in disk_outputs.items() if paths
                        ))
                        print("  Generating missing outputs only: " + ", ".join(missing))
                    # Persist the seed and partial disk state BEFORE submitting
                    # to ComfyUI. If Python is interrupted while waiting, resume
                    # can reuse the exact seed for the missing aspect ratios.
                    prompt_seed = (
                        previous.get("seed")
                        if previous and isinstance(previous.get("seed"), int)
                        and not isinstance(previous.get("seed"), bool)
                        else secrets.randbelow(2**64)
                    )
                    pending_result = {
                        "product_id": product_id,
                        "job_id": job_id,
                        "prompt_id": prompt_id,
                        "prompt_name": prompt_data.get("name", ""),
                        "status": "running",
                        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "outputs_by_aspect": disk_outputs,
                        "aspect_status": self._aspect_status(disk_outputs),
                        "seed": prompt_seed,
                        "comfyui_prompt_id": None,
                        "duration_seconds": None,
                        "error": None,
                    }
                    report["prompts"] = [
                        item for item in report["prompts"]
                        if item.get("prompt_id") != prompt_id
                    ]
                    report["prompts"].append(pending_result)
                    self.save_job_report(job_id, report)

                    def persist_comfyui_prompt_id(comfyui_prompt_id: str) -> None:
                        active_ref["prompt_id"] = prompt_id
                        active_ref["comfyui_prompt_id"] = comfyui_prompt_id
                        pending_result["comfyui_prompt_id"] = comfyui_prompt_id
                        pending_result["status"] = "running"
                        pending_result["submitted_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                        report["prompts"] = [
                            item for item in report["prompts"]
                            if item.get("prompt_id") != prompt_id
                        ]
                        report["prompts"].append(pending_result)
                        self.save_job_report(job_id, report)

                    result = self.run_prompt(
                        product_id=product_id,
                        job_id=job_id,
                        job_directory=job_directory,
                        prompt_data=prompt_data,
                        reference_images=reference_images,
                        uploaded_reference_images=uploaded,
                        base_workflow=base_workflow,
                        seed=prompt_seed,
                        existing_outputs=disk_outputs,
                        on_prompt_submitted=persist_comfyui_prompt_id,
                    )
                    active_ref["prompt_id"] = None
                    active_ref["comfyui_prompt_id"] = None

                report["prompts"] = [
                    item for item in report["prompts"]
                    if item.get("prompt_id") != prompt_id
                ]
                report["prompts"].append(result)
                self._update_prompt_counts(report, selected_ids)
                self.save_job_report(job_id, report)

            self._update_prompt_counts(report, selected_ids)
            if report["completed_prompts"] == len(selected):
                report["status"] = "completed"
            elif report["completed_prompts"]:
                report["status"] = "completed_with_errors"
            else:
                report["status"] = "failed"
        except KeyboardInterrupt:
            report["status"] = "interrupted"
            report["job_error"] = "Generation interrupted by user (KeyboardInterrupt)."
            active_prompt = None
            if active_ref["prompt_id"]:
                active_prompt = next(
                    (
                        item for item in reversed(report.get("prompts", []))
                        if item.get("prompt_id") == active_ref["prompt_id"]
                    ),
                    None,
                )
            if active_prompt is None:
                active_prompt = next(
                    (
                        item for item in reversed(report.get("prompts", []))
                        if item.get("status") == "running" and item.get("comfyui_prompt_id")
                    ),
                    None,
                )
            cancel_id = active_ref["comfyui_prompt_id"] or (
                active_prompt.get("comfyui_prompt_id") if active_prompt else None
            )
            if active_prompt and self.backend == "modal":
                if active_ref.get("modal_call_id") or active_prompt.get("modal_call_id"):
                    active_prompt["status"] = "interrupted_waiting_for_modal"
            elif active_prompt and cancel_id:
                try:
                    cancellation = self.comfyui_client.cancel_queued_prompt(cancel_id)
                    active_prompt["cancellation"] = cancellation
                    if cancellation.get("state") == "running":
                        active_prompt["status"] = "interrupted_waiting_for_comfyui"
                    elif cancellation.get("cancelled"):
                        active_prompt["status"] = "interrupted_cancelled_queued"
                except Exception as cancel_exc:
                    active_prompt["cancellation_error"] = (
                        f"{type(cancel_exc).__name__}: {cancel_exc}"
                    )
            raise
        except Exception as exc:
            report["status"] = "failed"
            report["job_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            report["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            report["last_run_duration_seconds"] = round(time.monotonic() - job_clock, 2)
            self.save_job_report(job_id, report)
        return report
