import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype
import yaml


REQUIRED_CONFIG_FIELDS = ("seed", "window", "version")
REQUIRED_DATA_COLUMN = "close"


class ValidationError(Exception):
    """Raised for expected input or configuration validation failures."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal deterministic MLOps batch job.")
    parser.add_argument("--input", required=True, help="Path to OHLCV CSV input.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output", required=True, help="Path to write metrics JSON.")
    parser.add_argument("--log-file", required=True, help="Path to write detailed logs.")
    return parser.parse_args()


def setup_logging(log_file: str) -> None:
    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def load_config(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise ValidationError(f"Config file not found: {config_path}")
    if not path.is_file():
        raise ValidationError(f"Config path is not a file: {config_path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ValidationError(f"Invalid YAML config: {exc}") from exc
    except OSError as exc:
        raise ValidationError(f"Unable to read config file: {exc}") from exc

    if not isinstance(config, dict):
        raise ValidationError("Invalid config structure: expected a YAML mapping")

    missing = [field for field in REQUIRED_CONFIG_FIELDS if field not in config]
    if missing:
        raise ValidationError(f"Invalid config structure: missing required fields {missing}")

    seed = config["seed"]
    window = config["window"]
    version = config["version"]

    if not isinstance(seed, int):
        raise ValidationError("Invalid config: seed must be an integer")
    if not isinstance(window, int) or window <= 0:
        raise ValidationError("Invalid config: window must be a positive integer")
    if not isinstance(version, str) or not version.strip():
        raise ValidationError("Invalid config: version must be a non-empty string")

    np.random.seed(seed)
    logging.info("Config loaded and validated: seed=%s window=%s version=%s", seed, window, version)
    return {"seed": seed, "window": window, "version": version}


def read_csv_tolerant(input_path: str) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise ValidationError(f"Input file not found: {input_path}")
    if not path.is_file():
        raise ValidationError(f"Input path is not a file: {input_path}")
    if path.stat().st_size == 0:
        raise ValidationError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValidationError(f"Input CSV is empty: {input_path}") from exc
    except pd.errors.ParserError as exc:
        raise ValidationError(f"Invalid CSV format: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValidationError(f"Invalid CSV encoding: {exc}") from exc
    except OSError as exc:
        raise ValidationError(f"Unable to read input file: {exc}") from exc

    if len(df.columns) == 1 and "," in str(df.columns[0]):
        try:
            df = pd.read_csv(path, quoting=csv.QUOTE_NONE)
        except Exception as exc:
            raise ValidationError(f"Invalid CSV format: {exc}") from exc
        df.columns = [str(column).strip().strip('"') for column in df.columns]
        for column in df.columns:
            if is_object_dtype(df[column]) or is_string_dtype(df[column]):
                df[column] = df[column].astype(str).str.strip().str.strip('"')

    df.columns = [str(column).strip() for column in df.columns]
    if df.empty:
        raise ValidationError(f"Input CSV has no data rows: {input_path}")
    if REQUIRED_DATA_COLUMN not in df.columns:
        raise ValidationError(f"Missing required column: {REQUIRED_DATA_COLUMN}")

    df[REQUIRED_DATA_COLUMN] = pd.to_numeric(df[REQUIRED_DATA_COLUMN], errors="coerce")
    if df[REQUIRED_DATA_COLUMN].isna().any():
        raise ValidationError("Column 'close' contains non-numeric or missing values")

    logging.info("Dataset loaded and validated: rows=%s columns=%s", len(df), list(df.columns))
    return df


def compute_metrics(df: pd.DataFrame, config: Dict[str, Any], started_at: float) -> Dict[str, Any]:
    window = config["window"]
    logging.info("Computing rolling mean: window=%s min_periods=%s", window, window)
    rolling_mean = df[REQUIRED_DATA_COLUMN].rolling(window=window, min_periods=window).mean()

    logging.info("Generating binary signal from close > rolling_mean")
    valid_rows = rolling_mean.notna()
    signals = (df.loc[valid_rows, REQUIRED_DATA_COLUMN] > rolling_mean.loc[valid_rows]).astype(int)
    rows_processed = int(len(df))
    signal_count = int(valid_rows.sum())
    signal_rate = float(signals.mean()) if signal_count else 0.0
    latency_ms = int(round((time.perf_counter() - started_at) * 1000))

    metrics = {
        "version": config["version"],
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": latency_ms,
        "seed": config["seed"],
        "status": "success",
    }
    logging.info("Metrics summary: %s", metrics)
    return metrics


def write_metrics(output_path: str, metrics: Dict[str, Any]) -> None:
    with Path(output_path).open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")


def main() -> int:
    args = parse_args()
    started_at = time.perf_counter()
    setup_logging(args.log_file)
    logging.info("Job start")

    version = "unknown"
    try:
        config = load_config(args.config)
        version = config["version"]
        df = read_csv_tolerant(args.input)
        metrics = compute_metrics(df, config, started_at)
        write_metrics(args.output, metrics)
        print(json.dumps(metrics, indent=2))
        logging.info("Job end: status=success")
        return 0
    except Exception as exc:
        metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        try:
            write_metrics(args.output, metrics)
        finally:
            logging.exception("Job failed: %s", exc)
            logging.info("Job end: status=error")
            print(json.dumps(metrics, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
