
from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from feature_repo.features import OFFLINE_FEATURES_URI
from src.common.spark_session import get_spark_session


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""

    # 1. Initialize Spark and load input data
    spark = get_spark_session("Employee Churn Features")

    df = spark.read.parquet(str(input_path))

    # 2. Define rolling windows
    window_7d = (
        Window.partitionBy("emp_id")
        .orderBy("event_timestamp")
        .rowsBetween(-6, 0)
    )

    window_30d = (
        Window.partitionBy("emp_id")
        .orderBy("event_timestamp")
        .rowsBetween(-29, 0)
    )

    # 3. Calculate rolling features
    df = (
        df.withColumn(
            "avg_daily_hours_7d",
            F.avg("daily_hours").over(window_7d),
        )
        .withColumn(
            "avg_daily_hours_30d",
            F.avg("daily_hours").over(window_30d),
        )
        .withColumn(
            "overtime_days_7d",
            F.sum(
                F.when(F.col("daily_hours") > 9.0, 1)
                .otherwise(0)
            ).over(window_7d),
        )
        .withColumn(
            "weekend_work_days_30d",
            F.sum("is_weekend_work").over(window_30d),
        )
        .withColumn(
            "avg_billable_ratio_30d",
            F.avg("billable_ratio").over(window_30d),
        )
        .withColumn(
            "created_timestamp",
            F.current_timestamp(),
        )
    )

    # 4. Verify generated features
    df.printSchema()

    df.filter(F.col("emp_id") == "EMP_0001").select(
        "emp_id",
        "event_timestamp",
        "daily_hours",
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
    ).orderBy("event_timestamp").show(15, truncate=False)

    print(f"Total rows: {df.count()}")

    # 5. Remove target variable from offline features
    features_df = df.drop("churned_within_30d")

    # Convert S3 URI to Spark-compatible S3A URI
    s3a_uri = output_uri.replace("s3://", "s3a://", 1)

    # Ensure compatible Parquet timestamps
    spark.conf.set(
        "spark.sql.parquet.outputTimestampType",
        "TIMESTAMP_MICROS",
    )

    # 6. Save features to MinIO
    print(f"Writing features to {s3a_uri}")

    features_df.write.mode("overwrite").parquet(s3a_uri)

    # Verify saved features
    saved_df = spark.read.parquet(s3a_uri)

    print(f"Saved rows: {saved_df.count()}")
    print(f"Saved columns: {len(saved_df.columns)}")
    print("Features successfully saved to MinIO.")

    # 7. Register Feast definitions and materialize features
    if not skip_materialize:
        print("Applying Feast definitions...")

        subprocess.run(
            ["feast", "-c", str(feast_repo), "apply"],
            check=True,
        )

        store = FeatureStore(repo_path=str(feast_repo))

        # Determine materialization time range
        bounds = df.select(
            F.min("event_timestamp").cast("long").alias("start"),
            F.max("event_timestamp").cast("long").alias("end"),
        ).first()

        start_date = datetime.fromtimestamp(
            bounds["start"],
            tz=timezone.utc,
        )

        end_date = datetime.fromtimestamp(
            bounds["end"],
            tz=timezone.utc,
        ) + timedelta(seconds=1)

        print(f"Materialization start: {start_date}")
        print(f"Materialization end: {end_date}")

        # 8. Materialize features into Redis
        print("Materializing features into Redis...")

        store.materialize(
            start_date=start_date,
            end_date=end_date,
        )

        # Feature names used for verification
        feature_names = [
            "avg_daily_hours_7d",
            "avg_daily_hours_30d",
            "overtime_days_7d",
            "weekend_work_days_30d",
            "avg_billable_ratio_30d",
        ]

        feature_refs = [
            f"employee_churn_features:{name}"
            for name in feature_names
        ]

        # 9. Verify historical features
        print("Verifying historical features...")

        sample = (
            df.filter(F.col("emp_id") == "EMP_0001")
            .select(
                "emp_id",
                "event_timestamp",
                *feature_names,
            )
            .orderBy("event_timestamp")
            .limit(10)
            .toPandas()
        )

        sample["event_timestamp"] = pd.to_datetime(
            sample["event_timestamp"],
            utc=True,
        )

        sample = sample.sort_values(
            "event_timestamp"
        ).reset_index(drop=True)

        entity_df = sample[
            ["emp_id", "event_timestamp"]
        ].copy()

        historical_df = store.get_historical_features(
            entity_df=entity_df,
            features=feature_refs,
        ).to_df()

        historical_df = historical_df.sort_values(
            "event_timestamp"
        ).reset_index(drop=True)

        # Verify row count and timestamps
        assert len(historical_df) == len(sample)

        pd.testing.assert_series_equal(
            pd.to_datetime(
                historical_df["event_timestamp"],
                utc=True,
            ),
            sample["event_timestamp"],
            check_dtype=False,
        )

        # Verify historical feature values
        assert historical_df[feature_names].notna().all().all()

        np.testing.assert_allclose(
            historical_df[feature_names].to_numpy(dtype=float),
            sample[feature_names].to_numpy(dtype=float),
        )

        print("\nHistorical features:")
        print(historical_df.to_string(index=False))

        print("Historical feature verification: PASSED")

        # 10. Verify online features from Redis
        print("Verifying online features...")

        online_features = store.get_online_features(
            features=feature_refs,
            entity_rows=[
                {"emp_id": "EMP_0001"},
            ],
        ).to_dict()

        latest_row = (
            df.filter(F.col("emp_id") == "EMP_0001")
            .orderBy(F.col("event_timestamp").desc())
            .first()
        )

        # Compare Redis features with latest Spark values
        for name in feature_names:
            assert online_features[name][0] is not None

            np.testing.assert_allclose(
                online_features[name][0],
                latest_row[name],
            )

        print("\nOnline features from Redis:")
        print(online_features)

        print("Online feature verification: PASSED")

    # 11. Stop Spark
    spark.stop()

    print("\nFeature engineering completed successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build employee churn features and sync Feast."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset.",
    )

    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help="Target MinIO S3 URI for offline features.",
    )

    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository.",
    )

    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply and materialization.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
