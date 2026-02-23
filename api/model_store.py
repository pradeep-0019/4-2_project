import os
import json
import threading
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEQ_DIR = os.path.join(PROJECT_ROOT, "data", "features", "sequences", "full")
REGION_MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "regions")


# -------------------------
# Helpers: cached loaders
# -------------------------
_SEQ_CACHE = {}
_INDEX_CACHE = {}
_MODEL_CACHE = {}

def _load_sequences(split: str):
    """
    Loads X_{split}.npy from SEQ_DIR.
    split in {"train","val","test"}
    """
    key = f"X_{split}"
    if key in _SEQ_CACHE:
        return _SEQ_CACHE[key]

    path = os.path.join(SEQ_DIR, f"X_{split}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing sequences file: {path}")

    X = np.load(path, mmap_mode="r")  # memory efficient
    _SEQ_CACHE[key] = X
    return X

def _load_customer_index(region_id: str):
    if region_id in _INDEX_CACHE:
        return _INDEX_CACHE[region_id]

    path = os.path.join(SEQ_DIR, f"customer_index_region_{region_id}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing customer index: {path}. "
            f"Run the one-time notebook cell to create it."
        )

    df = pd.read_csv(path, dtype={"customer_id": str, "split": str, "row_idx": int, "region_id": str})
    _INDEX_CACHE[region_id] = df
    return df

class RegionEnsembleBundle:
    """
    Loads region ensemble: rnn/lstm/gru keras + ensemble weights.json
    """
    def __init__(self, region_id: str):
        self.region_id = region_id
        self.lock = threading.Lock()

        base = os.path.join(REGION_MODELS_DIR, region_id)
        rnn_path  = os.path.join(base, "rnn", "best_rnn.keras")
        lstm_path = os.path.join(base, "lstm", "best_lstm.keras")
        gru_path  = os.path.join(base, "gru", "best_gru.keras")
        w_path    = os.path.join(base, "ensemble", "ensemble_weights.json")

        for p in [rnn_path, lstm_path, gru_path, w_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing model asset: {p}")

        self.rnn = tf.keras.models.load_model(rnn_path)
        self.lstm = tf.keras.models.load_model(lstm_path)
        self.gru = tf.keras.models.load_model(gru_path)

        raw_weights = json.load(open(w_path, "r"))
        # handle nested "weights" key if present
        if "weights" in raw_weights:
            self.weights = raw_weights["weights"]
        else:
            self.weights = raw_weights

        # expected: {"rnn":0.3333,"lstm":0.3333,"gru":0.3333}
        for k in ["rnn", "lstm", "gru"]:
            if k not in self.weights:
                raise ValueError(f"ensemble_weights.json must contain '{k}' key")

        # default threshold (your best VAL threshold)
        # you can store per-region threshold file too; for now hardcode / fallback
        self.threshold = 0.81  # from your ensemble_avg_region_109 output

        self.model_name = f"ensemble_avg_region_{region_id}"

    def predict_proba(self, seq_3x51: np.ndarray) -> float:
        """
        seq_3x51: shape (1,3,51) float32
        """
        with self.lock:
            pr = float(self.rnn.predict(seq_3x51, verbose=0).reshape(-1)[0])
            pl = float(self.lstm.predict(seq_3x51, verbose=0).reshape(-1)[0])
            pg = float(self.gru.predict(seq_3x51, verbose=0).reshape(-1)[0])

        w = self.weights
        p = (w["rnn"] * pr) + (w["lstm"] * pl) + (w["gru"] * pg)
        return float(p)

def _get_bundle(region_id: str) -> RegionEnsembleBundle:
    if region_id in _MODEL_CACHE:
        return _MODEL_CACHE[region_id]
    bundle = RegionEnsembleBundle(region_id)
    _MODEL_CACHE[region_id] = bundle
    return bundle

# -------------------------
# Flask App
# -------------------------
app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.get("/regions")
def regions():
    # list folders inside models/regions
    if not os.path.exists(REGION_MODELS_DIR):
        return jsonify({"status": "ok", "regions": []})

    regions = sorted([d for d in os.listdir(REGION_MODELS_DIR) if os.path.isdir(os.path.join(REGION_MODELS_DIR, d))])
    return jsonify({"status": "ok", "regions": regions})

@app.get("/customers")
def customers():
    """
    Query params:
    region_id (required)
    split in {"train","val","test"} optional (default "test")
    search optional (substring)
    limit optional (default 200)
    """
    region_id = request.args.get("region_id", "").strip()
    if not region_id:
        return jsonify({"status": "error", "message": "region_id is required"}), 400

    split = request.args.get("split", "test").strip().lower()
    if split not in ["train", "val", "test"]:
        return jsonify({"status": "error", "message": "split must be train/val/test"}), 400

    search = request.args.get("search", "").strip()
    limit = int(request.args.get("limit", "200"))

    try:
        df = _load_customer_index(region_id)
        sub = df[df["split"] == split]

        if search:
            sub = sub[sub["customer_id"].str.contains(search, case=False, na=False)]

        # return unique ids (some datasets may have duplicates)
        ids = sub["customer_id"].dropna().astype(str).unique().tolist()
        ids = ids[:limit]

        return jsonify({
            "status": "ok",
            "region_id": region_id,
            "split": split,
            "count": len(ids),
            "customers": ids
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.post("/predict_by_customer")
def predict_by_customer():
    """
    Body JSON:
    {
      "region_id": "109",
      "customer_id": "xxxxxxxx",
      "split": "test"   (optional, default test)
    }
    """
    try:
        data = request.get_json(force=True)
        region_id = str(data.get("region_id", "")).strip()
        customer_id = str(data.get("customer_id", "")).strip()
        split = str(data.get("split", "test")).strip().lower()

        if not region_id or not customer_id:
            return jsonify({"status": "error", "message": "region_id and customer_id are required"}), 400
        if split not in ["train", "val", "test"]:
            return jsonify({"status": "error", "message": "split must be train/val/test"}), 400

        # 1) lookup row_idx for customer
        idx_df = _load_customer_index(region_id)
        match = idx_df[(idx_df["split"] == split) & (idx_df["customer_id"] == customer_id)]
        if match.empty:
            # fallback: try any split
            match_any = idx_df[idx_df["customer_id"] == customer_id]
            if match_any.empty:
                return jsonify({"status": "error", "message": f"customer_id not found: {customer_id}"}), 404
            # if found elsewhere, pick first
            split = str(match_any.iloc[0]["split"])
            row_idx = int(match_any.iloc[0]["row_idx"])
        else:
            row_idx = int(match.iloc[0]["row_idx"])

        # 2) fetch sequence
        X = _load_sequences(split)              # shape (N,3,51)
        seq = np.array(X[row_idx], dtype=np.float32)  # (3,51)
        seq = np.expand_dims(seq, axis=0)       # (1,3,51)

        # 3) predict using region ensemble
        bundle = _get_bundle(region_id)
        p = bundle.predict_proba(seq)
        thr = float(bundle.threshold)
        label = int(p >= thr)

        return jsonify({
            "status": "ok",
            "bundle_type": "ensemble",
            "region_id": region_id,
            "model": bundle.model_name,
            "customer_id": customer_id,
            "split_used": split,
            "row_idx": row_idx,
            "churn_probability": p,
            "threshold": thr,
            "churn_label": label
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    # Run: python api/app.py
    app.run(host="0.0.0.0", port=8000, debug=False)
