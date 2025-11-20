import os
import json
import pymysql


def _mysql_config():
    return {
        "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", "password"),
        "database": os.getenv("MYSQL_DB", "sv"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
    }


def get_conn():
    cfg = _mysql_config()
    try:
        return pymysql.connect(
            host=cfg["host"],
            user=cfg["user"],
            password=cfg["password"],
            database=cfg["database"],
            port=cfg["port"],
            autocommit=True,
        )
    except pymysql.MySQLError as exc:
        raise RuntimeError(
            f"Unable to connect to MySQL at {cfg['host']}:{cfg['port']} "
            f"for database '{cfg['database']}'. "
            "Ensure Docker MySQL container is running and env vars are correct."
        ) from exc


def ensure_tables():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS voice_users (
                    user_id VARCHAR(64) PRIMARY KEY,
                    embedding JSON NOT NULL,
                    samples_count INT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    feature_config_version VARCHAR(64) NOT NULL,
                    model_version VARCHAR(128) NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS voice_logs (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY,
                    user_id VARCHAR(64),
                    score DOUBLE,
                    success BOOLEAN,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
    finally:
        conn.close()


def upsert_user(user_id: str, embedding_list, samples_count: int, feature_version: str, model_version: str):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO voice_users(user_id, embedding, samples_count, feature_config_version, model_version)
                VALUES (%s, CAST(%s AS JSON), %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                  embedding=VALUES(embedding),
                  samples_count=VALUES(samples_count),
                  feature_config_version=VALUES(feature_config_version),
                  model_version=VALUES(model_version);
                """,
                (user_id, json.dumps(embedding_list), samples_count, feature_version, model_version),
            )
    finally:
        conn.close()


def get_user_embedding(user_id: str):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT embedding FROM voice_users WHERE user_id=%s", (user_id,))
            row = cur.fetchone()
            if not row:
                return None
            return json.loads(row[0])
    finally:
        conn.close()


def get_all_users():
    """Return list of tuples (user_id, embedding_list) for all users."""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT user_id, embedding FROM voice_users")
            rows = cur.fetchall()
            return [(r[0], json.loads(r[1])) for r in rows]
    finally:
        conn.close()


def log_login(user_id: str, score: float, success: bool):
    """Insert a login attempt record into voice_logs for auditing/testing."""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO voice_logs (user_id, score, success) VALUES (%s, %s, %s)",
                (user_id, float(score) if score is not None else None, bool(success)),
            )
    finally:
        conn.close()


