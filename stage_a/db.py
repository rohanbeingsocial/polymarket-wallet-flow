"""Postgres connection for Stage A.

DSN from PMWI_DSN, else localhost/pmwi as postgres; libpq reads the password from
%APPDATA%\\postgresql\\pgpass.conf, so nothing secret lives in the code.

    python db.py init      # create the pmwi database if missing and apply schema.sql
"""
import os
import sys
from pathlib import Path

import psycopg2

DSN = os.environ.get("PMWI_DSN", "host=localhost port=5432 dbname=pmwi user=postgres")
SCHEMA = Path(__file__).with_name("schema.sql")


def connect(dsn=DSN):
    return psycopg2.connect(dsn)


def init():
    admin = psycopg2.connect(DSN.replace("dbname=pmwi", "dbname=postgres"))
    admin.autocommit = True
    with admin.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_database WHERE datname = 'pmwi'")
        if not cur.fetchone():
            cur.execute("CREATE DATABASE pmwi")
            print("created database pmwi")
    admin.close()
    with connect() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text(encoding="utf-8"))
    print(f"schema applied from {SCHEMA.name}")


if __name__ == "__main__":
    if sys.argv[1:] == ["init"]:
        init()
    else:
        print(__doc__)
