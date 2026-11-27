"""HTTP API for OFN detector training and inference."""

from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddos_ofn import BuilderConfig, DetectorConfig
from ddos_ofn.service import (
    DatasetRegistry,
    ModelRegistry,
    TrainingJobRunner,
    TrainingJobStore,
    detect_traffic,
    train_model_from_payload,
)

_UNAUTHORIZED = object()


def _parse_api_keys_json(raw: str | None) -> dict[str, str]:
    if raw is None or raw.strip() == "":
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("api key map must be valid JSON") from exc
    if not isinstance(payload, dict) or not payload:
        raise ValueError("api key map must be a non-empty JSON object")

    parsed: dict[str, str] = {}
    for owner_id, token in payload.items():
        owner_name = str(owner_id).strip()
        token_value = str(token).strip()
        if not owner_name or not token_value:
            raise ValueError("api key map entries must use non-empty owner ids and tokens")
        parsed[owner_name] = token_value
    return parsed


class OFNHTTPServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler_class: type[BaseHTTPRequestHandler],
        *,
        model_dir: str | Path,
        api_key: str | None = None,
        api_keys: dict[str, str] | None = None,
    ) -> None:
        super().__init__(server_address, request_handler_class)
        model_path = Path(model_dir)
        self.registry = ModelRegistry(model_path)
        self.dataset_registry = DatasetRegistry(model_path.parent / "datasets", db_path=self.registry.db_path)
        self.job_store = TrainingJobStore(self.registry.db_path)
        self.auth_tokens: dict[str, str] = {}
        if api_key:
            self.auth_tokens[str(api_key)] = "default"
        if api_keys:
            for owner_id, token in api_keys.items():
                self.auth_tokens[str(token)] = str(owner_id)
        self.job_runner = TrainingJobRunner(
            registry=self.registry,
            dataset_registry=self.dataset_registry,
            job_store=self.job_store,
        )

    def server_close(self) -> None:
        self.job_runner.shutdown()
        super().server_close()


class OFNAPIHandler(BaseHTTPRequestHandler):
    server_version = "OFNDetectorAPI/0.3"

    @property
    def registry(self) -> ModelRegistry:
        return self.server.registry  # type: ignore[attr-defined]

    @property
    def job_store(self) -> TrainingJobStore:
        return self.server.job_store  # type: ignore[attr-defined]

    @property
    def job_runner(self) -> TrainingJobRunner:
        return self.server.job_runner  # type: ignore[attr-defined]

    @property
    def dataset_registry(self) -> DatasetRegistry:
        return self.server.dataset_registry  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _authorize_request(self, path: str) -> str | None | object:
        auth_tokens = getattr(self.server, "auth_tokens", {})
        if not auth_tokens or not path.startswith("/v1/"):
            return None

        auth_header = self.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            self._json_response(401, {"error": "missing or invalid bearer token"})
            return _UNAUTHORIZED

        owner_id = auth_tokens.get(auth_header[len("Bearer ") :].strip())
        if owner_id is None:
            self._json_response(401, {"error": "missing or invalid bearer token"})
            return _UNAUTHORIZED
        return owner_id

    def _json_response(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length) if content_length else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("request body must be valid JSON") from exc

    def _validate_train_payload(self, payload: dict[str, Any]) -> None:
        source = str(payload.get("source", "synthetic"))
        if source == "csv" and "csv_paths" in payload:
            raise ValueError("API csv training does not accept csv_paths; upload datasets and use dataset_ids")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        owner_id = self._authorize_request(parsed.path)
        if owner_id is _UNAUTHORIZED:
            return
        if parsed.path == "/health":
            self._json_response(
                200,
                {
                    "status": "ok",
                    "model_count": len(self.registry.list_models()),
                    "job_count": len(self.job_store.list_jobs()),
                },
            )
            return
        if parsed.path == "/v1/models":
            self._json_response(200, {"models": self.registry.list_models(owner_id=owner_id)})
            return
        if parsed.path == "/v1/datasets":
            self._json_response(200, {"datasets": self.dataset_registry.list_datasets(owner_id=owner_id)})
            return
        if parsed.path == "/v1/jobs":
            self._json_response(200, {"jobs": self.job_store.list_jobs(owner_id=owner_id)})
            return
        if parsed.path.startswith("/v1/models/"):
            model_id = parsed.path.rsplit("/", 1)[-1]
            try:
                record = self.registry.load_model_record(model_id, owner_id=owner_id)
            except FileNotFoundError as exc:
                self._json_response(404, {"error": str(exc)})
                return
            self._json_response(200, record)
            return
        if parsed.path.startswith("/v1/datasets/"):
            dataset_id = parsed.path.rsplit("/", 1)[-1]
            try:
                dataset = self.dataset_registry.load_dataset_record(dataset_id, owner_id=owner_id)
            except FileNotFoundError as exc:
                self._json_response(404, {"error": str(exc)})
                return
            self._json_response(200, dataset)
            return
        if parsed.path.startswith("/v1/jobs/"):
            job_id = parsed.path.rsplit("/", 1)[-1]
            try:
                job = self.job_store.get_job(job_id, owner_id=owner_id)
            except FileNotFoundError as exc:
                self._json_response(404, {"error": str(exc)})
                return
            self._json_response(200, job)
            return
        self._json_response(404, {"error": "route not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        owner_id = self._authorize_request(parsed.path)
        if owner_id is _UNAUTHORIZED:
            return
        try:
            payload = self._read_json()
            if parsed.path == "/v1/detect":
                response = detect_traffic(
                    payload["traffic"],
                    payload["router_ids"],
                    labels=payload.get("labels"),
                    scenario_name=payload.get("scenario_name", "api"),
                    feature_names=payload.get("feature_names"),
                    registry=self.registry,
                    model_id=payload.get("model_id"),
                    builder_config=BuilderConfig(**payload.get("builder_config", {})) if payload.get("builder_config") else None,
                    detector_config=DetectorConfig(**payload.get("detector_config", {})) if payload.get("detector_config") else None,
                    owner_id=owner_id if isinstance(owner_id, str) else None,
                )
                self._json_response(200, response)
                return

            if parsed.path == "/v1/datasets":
                dataset = self.dataset_registry.create_dataset(
                    name=str(payload.get("name", "dataset")),
                    csv_text=str(payload["csv_text"]),
                    filename=str(payload["filename"]) if payload.get("filename") else None,
                    metadata=dict(payload.get("metadata", {})),
                    owner_id=owner_id if isinstance(owner_id, str) else None,
                )
                self._json_response(201, dataset)
                return

            if parsed.path == "/v1/train":
                self._validate_train_payload(payload)
                record = train_model_from_payload(
                    payload,
                    registry=self.registry,
                    dataset_registry=self.dataset_registry,
                    owner_id=owner_id if isinstance(owner_id, str) else None,
                )
                self._json_response(201, record)
                return
            if parsed.path == "/v1/train/jobs":
                self._validate_train_payload(payload)
                job = self.job_runner.submit(payload, owner_id=owner_id if isinstance(owner_id, str) else None)
                self._json_response(202, job)
                return
        except FileNotFoundError as exc:
            self._json_response(404, {"error": str(exc)})
            return
        except (KeyError, TypeError, ValueError) as exc:
            self._json_response(400, {"error": str(exc)})
            return

        self._json_response(404, {"error": "route not found"})


def create_server(
    *,
    host: str,
    port: int,
    model_dir: str | Path,
    api_key: str | None = None,
    api_keys: dict[str, str] | None = None,
) -> OFNHTTPServer:
    return OFNHTTPServer((host, port), OFNAPIHandler, model_dir=model_dir, api_key=api_key, api_keys=api_keys)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", default=str(Path("artifacts") / "models"))
    parser.add_argument("--api-key", default=os.environ.get("OFN_API_KEY"))
    parser.add_argument("--api-keys-json", default=os.environ.get("OFN_API_KEYS_JSON"))
    args = parser.parse_args()

    api_keys = _parse_api_keys_json(args.api_keys_json)
    server = create_server(
        host=args.host,
        port=args.port,
        model_dir=args.model_dir,
        api_key=args.api_key,
        api_keys=api_keys or None,
    )
    print(f"api_server_running http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
