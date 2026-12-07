"""Tests for scripts/load_tpch.py that need neither DuckDB data nor a running database."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "load_tpch.py"
spec = importlib.util.spec_from_file_location("load_tpch", SCRIPT)
assert spec is not None and spec.loader is not None
load_tpch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_tpch)


def test_sf_dir_name():
    assert load_tpch.sf_dir_name(0.1) == "sf0.1"
    assert load_tpch.sf_dir_name(1) == "sf1"
    assert load_tpch.sf_dir_name(10.0) == "sf10"


def test_eight_tables_each_with_ddl():
    assert len(load_tpch.TABLES) == 8
    assert set(load_tpch.DDL) == set(load_tpch.TABLES)


def test_primary_keys_only_no_secondary_indexes():
    for table, ddl in load_tpch.DDL.items():
        upper = ddl.upper()
        assert "PRIMARY KEY" in upper, f"{table} has no primary key"
        assert "CREATE INDEX" not in upper
        assert "REFERENCES" not in upper  # no foreign keys either


def test_read_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nPOSTGRES_PASSWORD='secret'\n\nOTHER=1\n")
    assert load_tpch.read_env_file(env) == {"POSTGRES_PASSWORD": "secret", "OTHER": "1"}
    assert load_tpch.read_env_file(tmp_path / "missing") == {}
