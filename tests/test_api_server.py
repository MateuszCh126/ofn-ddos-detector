import json
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ddos_ofn.service import ModelRegistry
from scripts.api_server import create_server


def _request_json(method: str, url: str, payload: dict | None = None, headers: dict[str, str] | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    request = Request(url, data=data, method=method, headers=request_headers)
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def test_api_server_health_and_detect_endpoint(tmp_path):
    model_dir = tmp_path / "models"
    registry = ModelRegistry(model_dir)
    registry.ensure_storage()

    server = create_server(host="127.0.0.1", port=0, model_dir=model_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"

    try:
        health = _request_json("GET", f"{base_url}/health")
        assert health["status"] == "ok"
        assert health["model_count"] == 0
        assert health["job_count"] == 0

        detect = _request_json(
            "POST",
            f"{base_url}/v1/detect",
            {
                "scenario_name": "api-test",
                "router_ids": ["router_a", "router_b"],
                "traffic": [
                    [10.0, 20.0],
                    [12.0, 18.0],
                    [14.0, 22.0],
                    [30.0, 45.0],
                ],
                "labels": [0, 0, 0, 1],
                "feature_names": ["packet_count"],
            },
        )
        assert detect["scenario_name"] == "api-test"
        assert len(detect["predictions"]) == 4

        train = _request_json(
            "POST",
            f"{base_url}/v1/train",
            {
                "name": "api-trained-model",
                "source": "synthetic",
                "suite": "basic",
                "simulation_config": {
                    "routers": 6,
                    "steps": 72,
                    "seed": 7,
                    "attack_start": 30,
                    "attack_duration": 18,
                },
                "ga_config": {
                    "population_size": 6,
                    "generations": 1,
                    "elite_count": 2,
                    "seed": 21,
                },
            },
        )
        assert train["name"] == "api-trained-model"
        models = _request_json("GET", f"{base_url}/v1/models")
        assert len(models["models"]) == 1

        health = _request_json("GET", f"{base_url}/health")
        assert health["model_count"] == 1
        assert health["job_count"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_api_server_async_training_job_endpoint(tmp_path):
    model_dir = tmp_path / "models"
    server = create_server(host="127.0.0.1", port=0, model_dir=model_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"

    try:
        job = _request_json(
            "POST",
            f"{base_url}/v1/train/jobs",
            {
                "name": "api-async-model",
                "source": "synthetic",
                "suite": "basic",
                "simulation_config": {
                    "routers": 6,
                    "steps": 72,
                    "seed": 9,
                    "attack_start": 30,
                    "attack_duration": 18,
                },
                "ga_config": {
                    "population_size": 6,
                    "generations": 1,
                    "elite_count": 2,
                    "seed": 23,
                },
            },
        )
        assert job["name"] == "api-async-model"
        assert job["status"] in {"pending", "running"}

        jobs = _request_json("GET", f"{base_url}/v1/jobs")
        assert len(jobs["jobs"]) == 1
        assert jobs["jobs"][0]["job_id"] == job["job_id"]

        deadline = time.time() + 30
        while time.time() < deadline:
            current = _request_json("GET", f"{base_url}/v1/jobs/{job['job_id']}")
            if current["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)
        else:
            raise AssertionError("async training job did not finish in time")

        assert current["status"] == "completed"
        assert current["model_id"]
        assert current["result"]["model_id"] == current["model_id"]

        models = _request_json("GET", f"{base_url}/v1/models")
        model_ids = [model["model_id"] for model in models["models"]]
        assert current["model_id"] in model_ids

        record = _request_json("GET", f"{base_url}/v1/models/{current['model_id']}")
        assert record["name"] == "api-async-model"

        health = _request_json("GET", f"{base_url}/health")
        assert health["model_count"] == 1
        assert health["job_count"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_api_server_dataset_upload_and_csv_training(tmp_path):
    model_dir = tmp_path / "models"
    server = create_server(host="127.0.0.1", port=0, model_dir=model_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"

    try:
        dataset = _request_json(
            "POST",
            f"{base_url}/v1/datasets",
            {
                "name": "uploaded-csv",
                "filename": "traffic.csv",
                "csv_text": "\n".join(
                    [
                        "step,label,router_a,router_b",
                        "0,0,10,20",
                        "1,0,12,18",
                        "2,0,14,19",
                        "3,0,16,21",
                        "4,1,30,45",
                        "5,1,34,48",
                        "6,1,36,50",
                        "7,1,38,52",
                    ]
                ),
            },
        )
        assert dataset["name"] == "uploaded-csv"
        assert dataset["labels_present"] is True

        datasets = _request_json("GET", f"{base_url}/v1/datasets")
        assert len(datasets["datasets"]) == 1
        assert datasets["datasets"][0]["dataset_id"] == dataset["dataset_id"]

        train = _request_json(
            "POST",
            f"{base_url}/v1/train",
            {
                "name": "dataset-backed-model",
                "source": "csv",
                "dataset_ids": [dataset["dataset_id"]],
                "train_fraction": 0.5,
                "min_segment_steps": 2,
                "csv_options": {"csv_format": "wide"},
                "ga_config": {
                    "population_size": 6,
                    "generations": 1,
                    "elite_count": 2,
                    "seed": 31,
                },
            },
        )
        assert train["name"] == "dataset-backed-model"
        assert train["source"] == "csv"
        assert train["metadata"]["dataset_ids"] == [dataset["dataset_id"]]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_api_server_rejects_raw_csv_paths_in_train_payload(tmp_path):
    model_dir = tmp_path / "models"
    server = create_server(host="127.0.0.1", port=0, model_dir=model_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"

    try:
        for path in (f"{base_url}/v1/train", f"{base_url}/v1/train/jobs"):
            try:
                _request_json(
                    "POST",
                    path,
                    {
                        "name": "unsafe-train",
                        "source": "csv",
                        "csv_paths": ["C:/tmp/traffic.csv"],
                    },
                )
            except HTTPError as exc:
                assert exc.code == 400
                error = json.loads(exc.read().decode("utf-8"))
                assert "dataset_ids" in error["error"]
            else:
                raise AssertionError("expected raw csv_paths payload to be rejected")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_api_server_optionally_enforces_bearer_auth(tmp_path):
    model_dir = tmp_path / "models"
    server = create_server(host="127.0.0.1", port=0, model_dir=model_dir, api_key="secret-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"

    try:
        health = _request_json("GET", f"{base_url}/health")
        assert health["status"] == "ok"

        try:
            _request_json("GET", f"{base_url}/v1/models")
        except HTTPError as exc:
            assert exc.code == 401
            error = json.loads(exc.read().decode("utf-8"))
            assert "bearer token" in error["error"]
        else:
            raise AssertionError("expected unauthorized request to fail")

        models = _request_json(
            "GET",
            f"{base_url}/v1/models",
            headers={"Authorization": "Bearer secret-token"},
        )
        assert models["models"] == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_api_server_isolates_resources_by_bearer_principal(tmp_path):
    model_dir = tmp_path / "models"
    server = create_server(
        host="127.0.0.1",
        port=0,
        model_dir=model_dir,
        api_keys={"tenant-a": "token-a", "tenant-b": "token-b"},
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    tenant_a = {"Authorization": "Bearer token-a"}
    tenant_b = {"Authorization": "Bearer token-b"}

    try:
        dataset = _request_json(
            "POST",
            f"{base_url}/v1/datasets",
            {
                "name": "tenant-a-dataset",
                "filename": "traffic.csv",
                "csv_text": "\n".join(
                    [
                        "step,label,router_a,router_b",
                        "0,0,10,20",
                        "1,0,12,18",
                        "2,0,14,19",
                        "3,0,16,21",
                        "4,1,30,45",
                        "5,1,34,48",
                        "6,1,36,50",
                        "7,1,38,52",
                    ]
                ),
            },
            headers=tenant_a,
        )
        model = _request_json(
            "POST",
            f"{base_url}/v1/train",
            {
                "name": "tenant-a-model",
                "source": "csv",
                "dataset_ids": [dataset["dataset_id"]],
                "train_fraction": 0.5,
                "min_segment_steps": 2,
                "csv_options": {"csv_format": "wide"},
                "ga_config": {
                    "population_size": 6,
                    "generations": 1,
                    "elite_count": 2,
                    "seed": 41,
                },
            },
            headers=tenant_a,
        )
        job = _request_json(
            "POST",
            f"{base_url}/v1/train/jobs",
            {
                "name": "tenant-a-job",
                "source": "synthetic",
                "suite": "basic",
                "simulation_config": {
                    "routers": 6,
                    "steps": 72,
                    "seed": 11,
                    "attack_start": 30,
                    "attack_duration": 18,
                },
                "ga_config": {
                    "population_size": 6,
                    "generations": 1,
                    "elite_count": 2,
                    "seed": 43,
                },
            },
            headers=tenant_a,
        )

        assert _request_json("GET", f"{base_url}/v1/datasets", headers=tenant_b)["datasets"] == []
        assert _request_json("GET", f"{base_url}/v1/models", headers=tenant_b)["models"] == []
        assert _request_json("GET", f"{base_url}/v1/jobs", headers=tenant_b)["jobs"] == []

        for path in (
            f"{base_url}/v1/datasets/{dataset['dataset_id']}",
            f"{base_url}/v1/models/{model['model_id']}",
            f"{base_url}/v1/jobs/{job['job_id']}",
        ):
            try:
                _request_json("GET", path, headers=tenant_b)
            except HTTPError as exc:
                assert exc.code == 404
            else:
                raise AssertionError("expected cross-tenant resource access to fail")

        try:
            _request_json(
                "POST",
                f"{base_url}/v1/train",
                {
                    "name": "tenant-b-model",
                    "source": "csv",
                    "dataset_ids": [dataset["dataset_id"]],
                    "train_fraction": 0.5,
                    "min_segment_steps": 2,
                    "csv_options": {"csv_format": "wide"},
                },
                headers=tenant_b,
            )
        except HTTPError as exc:
            assert exc.code == 404
        else:
            raise AssertionError("expected cross-tenant dataset use to fail")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
