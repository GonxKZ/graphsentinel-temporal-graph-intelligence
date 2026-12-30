# The Python is that of uv, because the SQLite of Debian 13 can corrupt a database in WAL mode.
FROM ghcr.io/astral-sh/uv:0.12.24-trixie-slim@sha256:71b09e37995e49a5aed44c63be80d3e15dcb39e18e31c24a2925b66d4b6d5980 AS build
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1
WORKDIR /app
# Nothing is installed later, and the libraries that pip carries inside have known faults.
COPY .python-version ./
RUN uv python install && rm -r /opt/python/cpython-3.12.*/lib/python3.12/site-packages/pip* \
  /opt/python/cpython-3.12.*/lib/python3.12/ensurepip
# The dependencies go before the code, because they change less.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --extra service --no-install-project
COPY README.md LICENSE ./
COPY src src
RUN uv sync --locked --no-default-groups --extra service --no-editable
RUN mkdir --mode 700 /data

# It has a C library and certificates, and neither a shell nor a way to install anything.
FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd
COPY --from=build /opt/python /opt/python
COPY --from=build /app/.venv /app/.venv
# A new volume takes from here its owner, so that the service can write in it.
COPY --from=build --chown=65532:65532 /data /data
ENV PATH=/app/.venv/bin GRAPHSENTINEL_DATA=/data
USER 65532:65532
# There is no Git here, so whoever builds the image says from which commit.
ARG GRAPHSENTINEL_COMMIT
ENV GRAPHSENTINEL_COMMIT=$GRAPHSENTINEL_COMMIT
HEALTHCHECK NONE
ENTRYPOINT ["graphsentinel"]
CMD ["demo"]
