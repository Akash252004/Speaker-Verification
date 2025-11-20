import argparse
import os
import tensorflow as tf
from tensorflow import keras

from sv.model import build_inference_model


def export_tflite(model: keras.Model, out_path: str):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Dynamic shapes supported for first dim; keep float32
    tflite_model = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_model)
    print("Saved TFLite:", out_path)


def export_onnx(model: keras.Model, out_path: str):
    try:
        import tf2onnx
    except ImportError:
        raise SystemExit("tf2onnx not installed. pip install tf2onnx")

    spec = (tf.TensorSpec((None, None, 80), tf.float32, name="logmel"),)
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
    with open(out_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print("Saved ONNX:", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--onnx", type=str, default=None)
    parser.add_argument("--tflite", type=str, default=None)
    args = parser.parse_args()

    model = build_inference_model(input_dim=80, embedding_dim=args.embedding_dim, lstm_units=256)
    if args.onnx:
        os.makedirs(os.path.dirname(args.onnx), exist_ok=True) if os.path.dirname(args.onnx) else None
        export_onnx(model, args.onnx)
    if args.tflite:
        os.makedirs(os.path.dirname(args.tflite), exist_ok=True) if os.path.dirname(args.tflite) else None
        export_tflite(model, args.tflite)
    if not args.onnx and not args.tflite:
        print("Nothing to export. Pass --onnx or --tflite path.")


if __name__ == "__main__":
    main()


