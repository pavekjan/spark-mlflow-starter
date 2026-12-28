FROM python:3.11-slim-bookworm

ARG HADOOP_AWS_VERSION=3.3.4
ARG AWS_SDK_VERSION=1.12.262

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      openjdk-17-jre-headless \
      libgomp1 \
      curl \
      procps \
      ca-certificates && \
    ln -sfn "$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" /usr/lib/jvm/java-17 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY docker/certs/ /tmp/extra-certs/
RUN find /tmp/extra-certs -maxdepth 1 -name '*.crt' -exec cp {} /usr/local/share/ca-certificates/ \; && \
    update-ca-certificates && \
    rm -rf /tmp/extra-certs

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt
ENV UV_NATIVE_TLS=true

COPY --from=ghcr.io/astral-sh/uv:0.9.1 /uv /uvx /usr/local/bin/

WORKDIR /opt/workspace

COPY pyproject.toml uv.lock ./

ENV UV_PROJECT_ENVIRONMENT=/opt/venv
RUN uv sync --frozen --dev --no-install-project

ENV PATH="/opt/venv/bin:${PATH}"
ENV JAVA_HOME=/usr/lib/jvm/java-17
ENV PYSPARK_PYTHON=/opt/venv/bin/python
ENV PYSPARK_DRIVER_PYTHON=/opt/venv/bin/python
ENV PYTHONPATH=/opt/workspace

# Pre-bake Hadoop-AWS & AWS SDK JARs into PySpark's jars dir so s3a:// against MinIO works offline.
RUN PYSPARK_JARS_DIR="$(python -c 'import pathlib, pyspark; print(pathlib.Path(pyspark.__file__).resolve().parent / "jars")')" && \
    curl -fsSL -o "${PYSPARK_JARS_DIR}/hadoop-aws-${HADOOP_AWS_VERSION}.jar" \
      "https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/${HADOOP_AWS_VERSION}/hadoop-aws-${HADOOP_AWS_VERSION}.jar" && \
    curl -fsSL -o "${PYSPARK_JARS_DIR}/aws-java-sdk-bundle-${AWS_SDK_VERSION}.jar" \
      "https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/${AWS_SDK_VERSION}/aws-java-sdk-bundle-${AWS_SDK_VERSION}.jar"

RUN groupadd --gid 1000 mlops && \
    useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash mlops && \
    mkdir -p /opt/workspace/data /opt/workspace/reports /opt/workspace/notebooks && \
    chown -R mlops:mlops /opt/workspace /opt/venv

USER mlops

RUN python -c "import pathlib, site; (pathlib.Path(site.getsitepackages()[0]) / 'corptech_workspace.pth').write_text('/opt/workspace\n')"

# Feast reads MinIO through DuckDB; pre-bake its S3 extension so it works offline.
RUN python -c "import duckdb; duckdb.connect().execute('INSTALL httpfs')"

EXPOSE 8888 4040

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.token=", "--ServerApp.password=", "--ServerApp.root_dir=/opt/workspace"]
