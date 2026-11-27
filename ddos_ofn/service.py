"""Service layer for training, inference, and model registry."""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ddos_ofn.config import BuilderConfig, DetectorConfig, GAConfig, SimulationConfig
from ddos_ofn.datasets import build_real_train_validation_sets, build_train_validation_sets
from ddos_ofn.detector import DDoSDetector
from ddos_ofn.ga_optimize import optimize_detector
from ddos_ofn.metrics import evaluate_predictions
from ddos_ofn.schemas import DetectionTrace, SimulationResult


DEFAULT_MODEL_DIR = Path("artifacts") / "models"
DEFAULT_DATASET_DIR = Path("artifacts") / "datasets"
DEFAULT_SERVICE_DB = Path("artifacts") / "service.db"


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, default=_json_default)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    tmp_path.replace(path)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _dataclass_to_dict(instance: Any) -> dict[str, Any]:
    if not is_dataclass(instance):
        raise TypeError(f"expected dataclass instance, got {type(instance).__name__}")
    return asdict(instance)


def _build_model_id(name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-")
    slug = "-".join(part for part in slug.split("-") if part) or "model"
    return f"{slug}-{uuid.uuid4().hex[:8]}"


def _build_dataset_id(name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-")
    slug = "-".join(part for part in slug.split("-") if part) or "dataset"
    return f"{slug}-{uuid.uuid4().hex[:8]}"


def _build_job_id(name: str) -> str:
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-")
    slug = "-".join(part for part in slug.split("-") if part) or "train-job"
    return f"{slug}-{uuid.uuid4().hex[:8]}"


def _coerce_dataclass_payload(cls: type[Any], payload: dict[str, Any] | None) -> Any | None:
    if payload is None:
        return None
    field_names = {field.name for field in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    filtered = {key: value for key, value in payload.items() if key in field_names}
    return cls(**filtered)


def _connect_sqlite(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def _table_has_column(connection: sqlite3.Connection, table_name: str, column_name: str) -> bool:
    rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    return any(row["name"] == column_name for row in rows)


def _ensure_owner_column(connection: sqlite3.Connection, table_name: str) -> None:
    if not _table_has_column(connection, table_name, "owner_id"):
        connection.execute(f"ALTER TABLE {table_name} ADD COLUMN owner_id TEXT")


def _owner_where_clause(owner_id: str | None, *, prefix: str = "WHERE") -> tuple[str, tuple[Any, ...]]:
    if owner_id is None:
        return "", ()
    return f" {prefix} owner_id = ?", (owner_id,)


def _initialize_database(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect_sqlite(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS models (
                model_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                router_count INTEGER NOT NULL,
                feature_names_json TEXT NOT NULL,
                best_fitness REAL NOT NULL,
                path TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                owner_id TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS training_jobs (
                job_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                model_id TEXT,
                error TEXT,
                request_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                owner_id TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                labels_present INTEGER NOT NULL,
                path TEXT NOT NULL,
                fieldnames_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                owner_id TEXT
            )
            """
        )
        _ensure_owner_column(connection, "models")
        _ensure_owner_column(connection, "training_jobs")
        _ensure_owner_column(connection, "datasets")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_models_owner_id ON models(owner_id)")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_training_jobs_owner_id ON training_jobs(owner_id)")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_datasets_owner_id ON datasets(owner_id)")
        connection.commit()


def _inspect_csv_file(path: Path) -> tuple[int, list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            fieldnames = [field.strip() for field in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"CSV file {path} is missing a header row") from exc

        if not fieldnames or not any(fieldnames):
            raise ValueError(f"CSV file {path} is missing a header row")

        row_count = sum(1 for _ in reader)

    if row_count == 0:
        raise ValueError(f"CSV file {path} does not contain any data rows")
    return row_count, fieldnames


def _trace_payload(trace: DetectionTrace, *, model_id: str | None, labels_present: bool, feature_names: list[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model_id": model_id,
        "scenario_name": trace.scenario_name,
        "labels_present": labels_present,
        "router_ids": list(trace.router_ids),
        "feature_names": list(feature_names),
        "predictions": trace.predictions.tolist(),
        "scores": [float(score) for score in trace.scores.tolist()],
        "max_score": float(np.max(trace.scores)) if trace.scores.size else 0.0,
        "alarm_steps": int(np.sum(trace.predictions)),
    }
    if labels_present:
        metrics = evaluate_predictions(trace.labels, trace.predictions)
        payload["metrics"] = {
            "recall": metrics.recall,
            "precision": metrics.precision,
            "f1": metrics.f1,
            "false_positive_rate": metrics.false_positive_rate,
            "detection_delay": metrics.detection_delay,
        }
    return payload


def _validation_summary(
    validation_set: list[SimulationResult],
    *,
    builder_config: BuilderConfig,
    detector_config: DetectorConfig,
    weights: dict[str, float],
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for scenario in validation_set:
        detector = DDoSDetector(builder_config, detector_config, weights=weights)
        trace = detector.run(
            scenario.traffic,
            scenario.router_ids,
            scenario.labels,
            scenario.name,
            feature_names=scenario.feature_names,
        )
        metrics = evaluate_predictions(trace.labels, trace.predictions)
        summary[scenario.name] = {
            "recall": metrics.recall,
            "precision": metrics.precision,
            "f1": metrics.f1,
            "false_positive_rate": metrics.false_positive_rate,
            "detection_delay": metrics.detection_delay,
        }
    return summary


def _build_summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": record["model_id"],
        "name": record["name"],
        "created_at": record["created_at"],
        "source": record["source"],
        "router_count": len(record.get("router_ids", [])),
        "feature_names": list(record.get("feature_names", [])),
        "best_fitness": float(record.get("best_fitness", 0.0)),
        "path": record.get("path"),
    }


class ModelRegistry:
    """Store trained detector models as JSON artifacts with SQLite metadata."""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, db_path: str | Path | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.db_path = Path(db_path) if db_path is not None else self.model_dir.parent / DEFAULT_SERVICE_DB.name
        self._lock = threading.Lock()

    def ensure_storage(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        _initialize_database(self.db_path)

    def list_models(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        self.ensure_storage()
        where_sql, params = _owner_where_clause(owner_id)
        with _connect_sqlite(self.db_path) as connection:
            rows = connection.execute(
                f"""
                SELECT model_id, name, created_at, source, router_count, feature_names_json, best_fitness, path, owner_id
                FROM models
                {where_sql}
                ORDER BY created_at DESC
                """,
                params,
            ).fetchall()
        return [
            {
                "model_id": row["model_id"],
                "name": row["name"],
                "created_at": row["created_at"],
                "source": row["source"],
                "router_count": int(row["router_count"]),
                "feature_names": json.loads(row["feature_names_json"]),
                "best_fitness": float(row["best_fitness"]),
                "path": row["path"],
                "owner_id": row["owner_id"],
            }
            for row in rows
        ]

    def save_model_record(self, record: dict[str, Any], *, owner_id: str | None = None) -> dict[str, Any]:
        self.ensure_storage()
        model_id = record["model_id"]
        artifact_path = self.model_dir / f"{model_id}.json"
        record_to_store = dict(record)
        record_to_store["path"] = str(artifact_path)
        record_to_store["owner_id"] = owner_id if owner_id is not None else record.get("owner_id")
        _write_json_atomic(artifact_path, record_to_store)

        with self._lock:
            with _connect_sqlite(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO models (
                        model_id, name, created_at, source, router_count, feature_names_json, best_fitness, path, metadata_json, owner_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        record_to_store["name"],
                        record_to_store["created_at"],
                        record_to_store["source"],
                        len(record_to_store.get("router_ids", [])),
                        json.dumps(record_to_store.get("feature_names", [])),
                        float(record_to_store.get("best_fitness", 0.0)),
                        record_to_store["path"],
                        json.dumps(record_to_store.get("metadata", {}), default=_json_default),
                        record_to_store.get("owner_id"),
                    ),
                )
                connection.commit()
        return record_to_store

    def load_model_record(self, model_id: str, *, owner_id: str | None = None) -> dict[str, Any]:
        self.ensure_storage()
        where_sql, params = _owner_where_clause(owner_id, prefix="AND")
        with _connect_sqlite(self.db_path) as connection:
            row = connection.execute(
                f"""
                SELECT path
                FROM models
                WHERE model_id = ?
                {where_sql}
                """,
                (model_id, *params),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"model '{model_id}' does not exist")
        artifact_path = Path(row["path"])
        if not artifact_path.exists():
            raise FileNotFoundError(f"model '{model_id}' does not exist")
        return json.loads(artifact_path.read_text(encoding="utf-8"))


class DatasetRegistry:
    """Store uploaded CSV datasets as files with SQLite metadata."""

    def __init__(self, dataset_dir: str | Path = DEFAULT_DATASET_DIR, db_path: str | Path | None = None) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.db_path = Path(db_path) if db_path is not None else self.dataset_dir.parent / DEFAULT_SERVICE_DB.name
        self._lock = threading.Lock()

    def ensure_storage(self) -> None:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        _initialize_database(self.db_path)

    def list_datasets(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        self.ensure_storage()
        where_sql, params = _owner_where_clause(owner_id)
        with _connect_sqlite(self.db_path) as connection:
            rows = connection.execute(
                f"""
                SELECT dataset_id, name, created_at, row_count, labels_present, path, fieldnames_json, metadata_json, owner_id
                FROM datasets
                {where_sql}
                ORDER BY created_at DESC
                """,
                params,
            ).fetchall()
        return [self._decode_dataset_row(row) for row in rows]

    def create_dataset(
        self,
        *,
        name: str,
        csv_text: str,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_storage()
        if not csv_text.strip():
            raise ValueError("csv_text must not be empty")

        suffix = Path(filename or "").suffix or ".csv"
        dataset_id = _build_dataset_id(filename or name)
        dataset_path = self.dataset_dir / f"{dataset_id}{suffix}"
        dataset_path.write_text(csv_text, encoding="utf-8")

        row_count, fieldnames = _inspect_csv_file(dataset_path)
        record = {
            "dataset_id": dataset_id,
            "name": name,
            "created_at": _utcnow_iso(),
            "row_count": row_count,
            "labels_present": "label" in fieldnames,
            "path": str(dataset_path),
            "fieldnames": fieldnames,
            "metadata": dict(metadata or {}),
            "owner_id": owner_id,
        }

        with self._lock:
            with _connect_sqlite(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO datasets (
                        dataset_id, name, created_at, row_count, labels_present, path, fieldnames_json, metadata_json, owner_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["dataset_id"],
                        record["name"],
                        record["created_at"],
                        int(record["row_count"]),
                        int(bool(record["labels_present"])),
                        record["path"],
                        json.dumps(record["fieldnames"]),
                        json.dumps(record["metadata"], default=_json_default),
                        record["owner_id"],
                    ),
                )
                connection.commit()
        return record

    def load_dataset_record(self, dataset_id: str, *, owner_id: str | None = None) -> dict[str, Any]:
        self.ensure_storage()
        where_sql, params = _owner_where_clause(owner_id, prefix="AND")
        with _connect_sqlite(self.db_path) as connection:
            row = connection.execute(
                f"""
                SELECT dataset_id, name, created_at, row_count, labels_present, path, fieldnames_json, metadata_json, owner_id
                FROM datasets
                WHERE dataset_id = ?
                {where_sql}
                """,
                (dataset_id, *params),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"dataset '{dataset_id}' does not exist")
        return self._decode_dataset_row(row)

    def resolve_paths(self, dataset_ids: list[str], *, owner_id: str | None = None) -> list[str]:
        return [self.load_dataset_record(dataset_id, owner_id=owner_id)["path"] for dataset_id in dataset_ids]

    def _decode_dataset_row(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "dataset_id": row["dataset_id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "row_count": int(row["row_count"]),
            "labels_present": bool(row["labels_present"]),
            "path": row["path"],
            "fieldnames": json.loads(row["fieldnames_json"]),
            "metadata": json.loads(row["metadata_json"]),
            "owner_id": row["owner_id"],
        }


class TrainingJobStore:
    """Persist async training jobs in SQLite."""

    def __init__(self, db_path: str | Path = DEFAULT_SERVICE_DB) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()

    def ensure_storage(self) -> None:
        _initialize_database(self.db_path)

    def create_job(
        self,
        *,
        name: str,
        source: str,
        request_payload: dict[str, Any],
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_storage()
        job_id = _build_job_id(name)
        created_at = _utcnow_iso()
        with self._lock:
            with _connect_sqlite(self.db_path) as connection:
                connection.execute(
                    """
                    INSERT INTO training_jobs (
                        job_id, name, source, status, created_at, started_at, completed_at, model_id, error, request_json, result_json, owner_id
                    ) VALUES (?, ?, ?, 'pending', ?, NULL, NULL, NULL, NULL, ?, ?, ?)
                    """,
                    (
                        job_id,
                        name,
                        source,
                        created_at,
                        json.dumps(request_payload, default=_json_default),
                        json.dumps({}, default=_json_default),
                        owner_id,
                    ),
                )
                connection.commit()
        return self.get_job(job_id, owner_id=owner_id)

    def list_jobs(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        self.ensure_storage()
        where_sql, params = _owner_where_clause(owner_id)
        with _connect_sqlite(self.db_path) as connection:
            rows = connection.execute(
                f"""
                SELECT job_id, name, source, status, created_at, started_at, completed_at, model_id, error, result_json, owner_id
                FROM training_jobs
                {where_sql}
                ORDER BY created_at DESC
                """,
                params,
            ).fetchall()
        return [self._decode_job_row(row) for row in rows]

    def get_job(self, job_id: str, *, owner_id: str | None = None) -> dict[str, Any]:
        self.ensure_storage()
        where_sql, params = _owner_where_clause(owner_id, prefix="AND")
        with _connect_sqlite(self.db_path) as connection:
            row = connection.execute(
                f"""
                SELECT job_id, name, source, status, created_at, started_at, completed_at, model_id, error, result_json, owner_id
                FROM training_jobs
                WHERE job_id = ?
                {where_sql}
                """,
                (job_id, *params),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"job '{job_id}' does not exist")
        return self._decode_job_row(row)

    def get_request_payload(self, job_id: str) -> dict[str, Any]:
        self.ensure_storage()
        with _connect_sqlite(self.db_path) as connection:
            row = connection.execute(
                "SELECT request_json FROM training_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(f"job '{job_id}' does not exist")
        return json.loads(row["request_json"])

    def mark_running(self, job_id: str) -> None:
        self._update_job(
            job_id,
            """
            UPDATE training_jobs
            SET status = 'running', started_at = ?, error = NULL
            WHERE job_id = ?
            """,
            (_utcnow_iso(), job_id),
        )

    def mark_completed(self, job_id: str, *, model_id: str, result: dict[str, Any]) -> None:
        self._update_job(
            job_id,
            """
            UPDATE training_jobs
            SET status = 'completed', completed_at = ?, model_id = ?, error = NULL, result_json = ?
            WHERE job_id = ?
            """,
            (_utcnow_iso(), model_id, json.dumps(result, default=_json_default), job_id),
        )

    def mark_failed(self, job_id: str, *, error: str) -> None:
        self._update_job(
            job_id,
            """
            UPDATE training_jobs
            SET status = 'failed', completed_at = ?, error = ?, result_json = ?
            WHERE job_id = ?
            """,
            (_utcnow_iso(), error, json.dumps({}, default=_json_default), job_id),
        )

    def _update_job(self, job_id: str, sql: str, params: tuple[Any, ...]) -> None:
        self.ensure_storage()
        with self._lock:
            with _connect_sqlite(self.db_path) as connection:
                cursor = connection.execute(sql, params)
                if cursor.rowcount == 0:
                    raise FileNotFoundError(f"job '{job_id}' does not exist")
                connection.commit()

    def _decode_job_row(self, row: sqlite3.Row) -> dict[str, Any]:
        result = json.loads(row["result_json"]) if row["result_json"] else {}
        return {
            "job_id": row["job_id"],
            "name": row["name"],
            "source": row["source"],
            "status": row["status"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "model_id": row["model_id"],
            "error": row["error"],
            "result": result,
            "owner_id": row["owner_id"],
        }


def train_model_from_payload(
    payload: dict[str, Any],
    *,
    registry: ModelRegistry | None = None,
    dataset_registry: DatasetRegistry | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    """Train a model from an API-style request payload."""

    registry = registry or ModelRegistry()
    source = str(payload.get("source", "synthetic"))
    name = str(payload.get("name", "ofn-model"))
    builder_config = _coerce_dataclass_payload(BuilderConfig, payload.get("builder_config"))
    detector_config = _coerce_dataclass_payload(DetectorConfig, payload.get("detector_config"))
    ga_config = _coerce_dataclass_payload(GAConfig, payload.get("ga_config"))

    if source == "synthetic":
        return train_synthetic_model(
            name=name,
            simulation_config=_coerce_dataclass_payload(SimulationConfig, payload.get("simulation_config")),
            suite=str(payload.get("suite", "basic")),
            registry=registry,
            builder_config=builder_config,
            detector_config=detector_config,
            ga_config=ga_config,
            owner_id=owner_id,
        )
    if source == "csv":
        dataset_ids = payload.get("dataset_ids")
        csv_paths = payload.get("csv_paths")
        resolved_paths: list[str] = []
        if isinstance(csv_paths, list):
            resolved_paths.extend(str(path) for path in csv_paths)
        elif csv_paths is not None:
            raise ValueError("csv_paths must be a list when provided")

        if dataset_ids is not None:
            if not isinstance(dataset_ids, list) or not dataset_ids:
                raise ValueError("dataset_ids must be a non-empty list for csv training")
            active_dataset_registry = dataset_registry or DatasetRegistry(db_path=registry.db_path)
            resolved_paths.extend(
                active_dataset_registry.resolve_paths(
                    [str(dataset_id) for dataset_id in dataset_ids],
                    owner_id=owner_id,
                )
            )

        if not resolved_paths:
            raise ValueError("csv training requires at least one csv_paths entry or dataset_id")

        return train_csv_model(
            name=name,
            csv_paths=resolved_paths,
            registry=registry,
            builder_config=builder_config,
            detector_config=detector_config,
            ga_config=ga_config,
            train_fraction=float(payload.get("train_fraction", 0.7)),
            min_segment_steps=int(payload.get("min_segment_steps", 16)),
            csv_options=dict(payload.get("csv_options", {})),
            metadata={"dataset_ids": [str(dataset_id) for dataset_id in dataset_ids]} if isinstance(dataset_ids, list) else None,
            owner_id=owner_id,
        )
    raise ValueError("source must be either 'synthetic' or 'csv'")


class TrainingJobRunner:
    """Execute model training jobs asynchronously."""

    def __init__(
        self,
        *,
        registry: ModelRegistry | None = None,
        dataset_registry: DatasetRegistry | None = None,
        job_store: TrainingJobStore | None = None,
        max_workers: int = 2,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.dataset_registry = dataset_registry or DatasetRegistry(db_path=self.registry.db_path)
        self.job_store = job_store or TrainingJobStore(self.registry.db_path)
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ofn-train")

    def submit(self, payload: dict[str, Any], *, owner_id: str | None = None) -> dict[str, Any]:
        source = str(payload.get("source", "synthetic"))
        name = str(payload.get("name", "ofn-model"))
        job = self.job_store.create_job(name=name, source=source, request_payload=payload, owner_id=owner_id)
        self.executor.submit(self._run, job["job_id"])
        return job

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=False)

    def _run(self, job_id: str) -> None:
        self.job_store.mark_running(job_id)
        try:
            job = self.job_store.get_job(job_id)
            payload = self.job_store.get_request_payload(job_id)
            record = train_model_from_payload(
                payload,
                registry=self.registry,
                dataset_registry=self.dataset_registry,
                owner_id=job["owner_id"],
            )
            self.job_store.mark_completed(
                job_id,
                model_id=record["model_id"],
                result={
                    "model_id": record["model_id"],
                    "best_fitness": float(record.get("best_fitness", 0.0)),
                    "path": record.get("path"),
                    "created_at": record.get("created_at"),
                },
            )
        except Exception as exc:
            self.job_store.mark_failed(job_id, error=str(exc))


def _detector_from_record(record: dict[str, Any]) -> tuple[BuilderConfig, DetectorConfig, dict[str, float], list[str]]:
    builder_config = BuilderConfig(**record["builder_config"])
    detector_config = DetectorConfig(**record["detector_config"])
    weights = {str(key): float(value) for key, value in record["weights"].items()}
    feature_names = [str(name) for name in record.get("feature_names", ["packet_count"])]
    return builder_config, detector_config, weights, feature_names


def detect_traffic(
    traffic: np.ndarray,
    router_ids: list[str],
    *,
    labels: np.ndarray | None = None,
    scenario_name: str = "custom",
    feature_names: list[str] | None = None,
    registry: ModelRegistry | None = None,
    model_id: str | None = None,
    builder_config: BuilderConfig | None = None,
    detector_config: DetectorConfig | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    """Run inference using either a stored model or baseline configs."""

    active_feature_names = list(feature_names or ["packet_count"])
    if model_id is not None:
        if registry is None:
            registry = ModelRegistry()
        record = registry.load_model_record(model_id, owner_id=owner_id)
        builder_cfg, detector_cfg, weights, active_feature_names = _detector_from_record(record)
    else:
        builder_cfg = builder_config or BuilderConfig()
        detector_cfg = detector_config or DetectorConfig()
        weights = {}

    detector = DDoSDetector(builder_cfg, detector_cfg, weights=weights)
    final_labels = np.zeros(len(np.asarray(traffic))) if labels is None else np.asarray(labels, dtype=np.int8)
    trace = detector.run(
        np.asarray(traffic, dtype=np.float64),
        list(router_ids),
        final_labels,
        scenario_name,
        feature_names=active_feature_names,
    )
    return _trace_payload(
        trace,
        model_id=model_id,
        labels_present=labels is not None,
        feature_names=active_feature_names,
    )


def register_trained_model(
    *,
    name: str,
    train_set: list[SimulationResult],
    valid_set: list[SimulationResult],
    source: str,
    registry: ModelRegistry | None = None,
    builder_config: BuilderConfig | None = None,
    detector_config: DetectorConfig | None = None,
    ga_config: GAConfig | None = None,
    metadata: dict[str, Any] | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    """Train a model, evaluate it, and save the artifact to the registry."""

    registry = registry or ModelRegistry()
    builder_cfg = builder_config or BuilderConfig()
    base_detector_cfg = detector_config or DetectorConfig()
    ga_cfg = ga_config or GAConfig()

    result = optimize_detector(train_set, builder_cfg, base_detector_cfg, ga_cfg)
    tuned_detector_cfg = DetectorConfig(
        alert_threshold=result.alert_threshold,
        clear_threshold=result.clear_threshold,
        alert_windows=result.alert_windows,
        clear_windows=result.clear_windows,
        min_positive_routers=result.min_positive_routers,
        min_total_score=base_detector_cfg.min_total_score,
    )
    record = {
        "model_id": _build_model_id(name),
        "name": name,
        "created_at": _utcnow_iso(),
        "source": source,
        "builder_config": _dataclass_to_dict(builder_cfg),
        "detector_config": _dataclass_to_dict(tuned_detector_cfg),
        "ga_config": _dataclass_to_dict(ga_cfg),
        "router_ids": list(train_set[0].router_ids),
        "feature_names": list(train_set[0].feature_names),
        "weights": result.weights,
        "best_fitness": result.best_fitness,
        "validation": _validation_summary(
            valid_set,
            builder_config=builder_cfg,
            detector_config=tuned_detector_cfg,
            weights=result.weights,
        ),
        "metadata": dict(metadata or {}),
    }
    return registry.save_model_record(record, owner_id=owner_id)


def train_synthetic_model(
    *,
    name: str,
    simulation_config: SimulationConfig | None = None,
    suite: str = "basic",
    registry: ModelRegistry | None = None,
    builder_config: BuilderConfig | None = None,
    detector_config: DetectorConfig | None = None,
    ga_config: GAConfig | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    """Train and register a model on synthetic data."""

    sim_cfg = simulation_config or SimulationConfig()
    train_set, valid_set = build_train_validation_sets(sim_cfg, suite=suite)
    return register_trained_model(
        name=name,
        train_set=train_set,
        valid_set=valid_set,
        source="synthetic",
        registry=registry,
        builder_config=builder_config,
        detector_config=detector_config,
        ga_config=ga_config,
        metadata={"suite": suite, "simulation_config": _dataclass_to_dict(sim_cfg)},
        owner_id=owner_id,
    )


def train_csv_model(
    *,
    name: str,
    csv_paths: list[str] | list[Path],
    registry: ModelRegistry | None = None,
    builder_config: BuilderConfig | None = None,
    detector_config: DetectorConfig | None = None,
    ga_config: GAConfig | None = None,
    train_fraction: float = 0.7,
    min_segment_steps: int = 16,
    csv_options: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    """Train and register a model on labeled CSV scenarios."""

    options = dict(csv_options or {})
    train_set, valid_set = build_real_train_validation_sets(
        csv_paths,
        train_fraction=train_fraction,
        min_segment_steps=min_segment_steps,
        **options,
    )
    return register_trained_model(
        name=name,
        train_set=train_set,
        valid_set=valid_set,
        source="csv",
        registry=registry,
        builder_config=builder_config,
        detector_config=detector_config,
        ga_config=ga_config,
        metadata={
            "csv_paths": [str(Path(path)) for path in csv_paths],
            "train_fraction": train_fraction,
            "min_segment_steps": min_segment_steps,
            "csv_options": options,
            **dict(metadata or {}),
        },
        owner_id=owner_id,
    )
