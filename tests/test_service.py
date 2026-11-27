from pathlib import Path
import time

import pytest

from ddos_ofn.config import GAConfig, SimulationConfig
from ddos_ofn.service import (
    DatasetRegistry,
    ModelRegistry,
    TrainingJobRunner,
    TrainingJobStore,
    detect_traffic,
    train_model_from_payload,
    train_synthetic_model,
)
from ddos_ofn.simulation import generate_scenario


CSV_DATA = """step,label,router_a,router_b
0,0,10,20
1,0,12,18
2,0,14,19
3,0,16,21
4,1,30,45
5,1,34,48
6,1,36,50
7,1,38,52
"""


def test_train_synthetic_model_registers_artifact(tmp_path):
    registry = ModelRegistry(tmp_path / "models")

    record = train_synthetic_model(
        name="svc-test-model",
        simulation_config=SimulationConfig(routers=6, steps=72, seed=5, attack_start=30, attack_duration=18),
        suite="basic",
        registry=registry,
        ga_config=GAConfig(population_size=6, generations=2, elite_count=2, seed=13),
    )

    assert record["model_id"]
    assert Path(record["path"]).exists()
    assert registry.list_models()[0]["model_id"] == record["model_id"]


def test_model_registry_persists_metadata_across_instances(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    record = train_synthetic_model(
        name="svc-persist-model",
        simulation_config=SimulationConfig(routers=6, steps=72, seed=3, attack_start=30, attack_duration=18),
        suite="basic",
        registry=registry,
        ga_config=GAConfig(population_size=6, generations=1, elite_count=2, seed=11),
    )

    reloaded_registry = ModelRegistry(tmp_path / "models", db_path=registry.db_path)
    models = reloaded_registry.list_models()

    assert models[0]["model_id"] == record["model_id"]
    assert models[0]["path"] == record["path"]


def test_detect_traffic_uses_registered_model(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    record = train_synthetic_model(
        name="svc-detect-model",
        simulation_config=SimulationConfig(routers=6, steps=72, seed=7, attack_start=30, attack_duration=18),
        suite="basic",
        registry=registry,
        ga_config=GAConfig(population_size=6, generations=2, elite_count=2, seed=19),
    )
    scenario = generate_scenario(
        "ddos_ramp",
        SimulationConfig(routers=6, steps=72, seed=11, attack_start=30, attack_duration=18),
    )

    payload = detect_traffic(
        scenario.traffic,
        scenario.router_ids,
        labels=scenario.labels,
        scenario_name=scenario.name,
        feature_names=scenario.feature_names,
        registry=registry,
        model_id=record["model_id"],
    )

    assert payload["model_id"] == record["model_id"]
    assert payload["labels_present"] is True
    assert len(payload["predictions"]) == scenario.traffic.shape[0]
    assert "metrics" in payload


def test_dataset_registry_stores_uploaded_csv_and_metadata(tmp_path):
    dataset_registry = DatasetRegistry(tmp_path / "datasets", db_path=tmp_path / "service.db")

    record = dataset_registry.create_dataset(
        name="uploaded-traffic",
        filename="traffic.csv",
        csv_text=CSV_DATA,
        metadata={"source": "api-test"},
    )

    assert record["dataset_id"]
    assert Path(record["path"]).exists()
    assert record["row_count"] == 8
    assert record["labels_present"] is True
    assert dataset_registry.list_datasets()[0]["dataset_id"] == record["dataset_id"]


def test_train_model_from_payload_supports_dataset_ids(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    dataset_registry = DatasetRegistry(tmp_path / "datasets", db_path=registry.db_path)
    dataset = dataset_registry.create_dataset(
        name="training-traffic",
        filename="traffic.csv",
        csv_text=CSV_DATA,
    )

    record = train_model_from_payload(
        {
            "name": "csv-dataset-model",
            "source": "csv",
            "dataset_ids": [dataset["dataset_id"]],
            "train_fraction": 0.5,
            "min_segment_steps": 2,
            "csv_options": {"csv_format": "wide"},
            "ga_config": {
                "population_size": 6,
                "generations": 1,
                "elite_count": 2,
                "seed": 29,
            },
        },
        registry=registry,
        dataset_registry=dataset_registry,
    )

    assert record["source"] == "csv"
    assert record["metadata"]["dataset_ids"] == [dataset["dataset_id"]]
    assert Path(record["path"]).exists()


def test_service_registries_filter_resources_by_owner(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    dataset_registry = DatasetRegistry(tmp_path / "datasets", db_path=registry.db_path)
    job_store = TrainingJobStore(registry.db_path)

    dataset = dataset_registry.create_dataset(
        name="tenant-a-dataset",
        filename="traffic.csv",
        csv_text=CSV_DATA,
        owner_id="tenant-a",
    )
    record = train_model_from_payload(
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
                "seed": 37,
            },
        },
        registry=registry,
        dataset_registry=dataset_registry,
        owner_id="tenant-a",
    )
    job = job_store.create_job(
        name="tenant-a-job",
        source="synthetic",
        request_payload={"name": "tenant-a-job"},
        owner_id="tenant-a",
    )

    assert len(registry.list_models(owner_id="tenant-a")) == 1
    assert registry.list_models(owner_id="tenant-b") == []
    assert len(dataset_registry.list_datasets(owner_id="tenant-a")) == 1
    assert dataset_registry.list_datasets(owner_id="tenant-b") == []
    assert len(job_store.list_jobs(owner_id="tenant-a")) == 1
    assert job_store.list_jobs(owner_id="tenant-b") == []

    assert registry.load_model_record(record["model_id"], owner_id="tenant-a")["owner_id"] == "tenant-a"
    assert dataset_registry.load_dataset_record(dataset["dataset_id"], owner_id="tenant-a")["owner_id"] == "tenant-a"
    assert job_store.get_job(job["job_id"], owner_id="tenant-a")["owner_id"] == "tenant-a"

    with pytest.raises(FileNotFoundError):
        registry.load_model_record(record["model_id"], owner_id="tenant-b")
    with pytest.raises(FileNotFoundError):
        dataset_registry.load_dataset_record(dataset["dataset_id"], owner_id="tenant-b")
    with pytest.raises(FileNotFoundError):
        job_store.get_job(job["job_id"], owner_id="tenant-b")


def test_training_job_runner_completes_job_and_registers_model(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    job_store = TrainingJobStore(registry.db_path)
    runner = TrainingJobRunner(registry=registry, job_store=job_store, max_workers=1)
    try:
        job = runner.submit(
            {
                "name": "async-job-model",
                "source": "synthetic",
                "suite": "basic",
                "simulation_config": {
                    "routers": 6,
                    "steps": 72,
                    "seed": 5,
                    "attack_start": 30,
                    "attack_duration": 18,
                },
                "ga_config": {
                    "population_size": 6,
                    "generations": 1,
                    "elite_count": 2,
                    "seed": 17,
                },
            }
        )

        deadline = time.time() + 30
        while time.time() < deadline:
            current = job_store.get_job(job["job_id"])
            if current["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)
        else:
            raise AssertionError("training job did not finish in time")

        assert current["status"] == "completed"
        assert current["model_id"]
        assert registry.list_models()[0]["model_id"] == current["model_id"]
    finally:
        runner.shutdown()
