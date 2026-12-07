# PostgreSQL 17 plus the HypoPG extension.
# pg_stat_statements ships inside the official image (contrib), so only HypoPG is installed here.
# HypoPG comes from the PGDG apt repository that the official postgres image already has configured.
FROM postgres:17

RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-17-hypopg \
    && rm -rf /var/lib/apt/lists/*
