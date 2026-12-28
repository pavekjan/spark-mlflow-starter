"""Open the Feast store with DuckDB (the offline engine) connected to MinIO."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import ibis
from feast import FeatureStore

import feature_repo.features as feast_defs
from src.common.config import Settings


def open_feature_store(repo_path: Path | str) -> FeatureStore:
    """Return the FeatureStore, ready to read ``s3://`` sources from MinIO.

    Feast does not pass ``s3_endpoint_override`` to DuckDB for Parquet sources. Without this
    setup DuckDB sends the request to the real AWS S3.
    """
    if feast_defs.OFFLINE_FEATURES_URI.startswith("s3://"):
        settings = Settings.from_env()
        endpoint = urlparse(settings.s3_endpoint_url)

        def quote(value: str) -> str:
            return "'" + value.replace("'", "''") + "'"

        connection = ibis.duckdb.connect()
        connection.raw_sql("INSTALL httpfs")  # no download when it is baked into the image
        connection.raw_sql("LOAD httpfs")
        connection.raw_sql(
            "CREATE SECRET minio (TYPE s3, URL_STYLE 'path', "
            f"KEY_ID {quote(settings.aws_access_key_id)}, "
            f"SECRET {quote(settings.aws_secret_access_key)}, "
            f"ENDPOINT {quote(endpoint.netloc)}, "
            f"USE_SSL {str(endpoint.scheme == 'https').lower()})"
        )
        ibis.set_backend(connection)

    return FeatureStore(repo_path=str(repo_path))
