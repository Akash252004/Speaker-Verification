import argparse
import os
import sqlite3
import json
import numpy as np
from embed import compute_logmel
from sv.model import build_inference_model
import tensorflow as tf


def ensure_db(db_path: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS voice_templates (
            user_id TEXT PRIMARY KEY,
            embedding TEXT NOT NULL,
            samples_count INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            feature_config_version TEXT NOT NULL,
            model_version TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("user_id", type=str)
    parser.add_argument("wav", type=str, nargs="+", help="3–5 WAV files at 16 kHz mono")
    parser.add_argument("--db", type=str, default="voice_templates.db")
    parser.add_argument("--feature_version", type=str, default="logmel80_25ms_10ms_cmvn_v1")
    parser.add_argument("--model_version", type=str, default="sv_tempcnn_bilstm_attn_arcface_d256_v1")
    args = parser.parse_args()

    ensure_db(args.db)
    model = build_inference_model(input_dim=80, embedding_dim=256, lstm_units=256)

    embs = []
    for p in args.wav:
        feat = compute_logmel(p)
        feat = tf.expand_dims(feat, 0)
        emb = model.predict(feat, verbose=0)[0]
        # emb already L2-normalized in the model
        embs.append(emb)
    embs = np.stack(embs, axis=0)
    owner = np.mean(embs, axis=0)
    owner = owner / (np.linalg.norm(owner) + 1e-8)

    row = {
        "user_id": args.user_id,
        "embedding": owner.tolist(),
        "samples_count": len(args.wav),
        "created_at": tf.timestamp().numpy().item(),
        "feature_config_version": args.feature_version,
        "model_version": args.model_version,
    }

    conn = sqlite3.connect(args.db)
    cur = conn.cursor()
    cur.execute(
        "REPLACE INTO voice_templates(user_id, embedding, samples_count, created_at, feature_config_version, model_version) VALUES (?, ?, ?, ?, ?, ?)",
        (
            row["user_id"],
            json.dumps(row["embedding"]),
            row["samples_count"],
            str(row["created_at"]),
            row["feature_config_version"],
            row["model_version"],
        ),
    )
    conn.commit()
    conn.close()
    print("Enrolled:", args.user_id)


if __name__ == "__main__":
    main()


