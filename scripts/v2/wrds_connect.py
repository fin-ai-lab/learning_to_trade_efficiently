"""A read-only connection to WRDS's Postgres server, for the scripts that pull from it (pull_wrds_spreads.py).

The WRDS account is the one ~/.pgpass (or $PGPASSFILE) names for the host; psycopg2 reads the password from the same file.
Every session is opened read-only, with an hour's statement timeout.
"""
from __future__ import annotations

import os
from pathlib import Path

import psycopg2

HOST = "wrds-pgdata.wharton.upenn.edu"


def connect():
    pg = Path(os.environ.get("PGPASSFILE", Path.home() / ".pgpass"))
    user = next(line for line in pg.read_text().splitlines() if line.startswith(HOST + ":")).split(":", 4)[3]
    return psycopg2.connect(host=HOST, port=9737, dbname="wrds", user=user, sslmode="require", connect_timeout=75,
                            options="-c default_transaction_read_only=on -c statement_timeout=3600000")
