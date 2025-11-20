import csv
import pathlib
import random


def split_paths(paths, train_ratio=0.8, val_ratio=0.1, seed=42):
    random.Random(seed).shuffle(paths)
    n = len(paths)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = paths[:n_train]
    val = paths[n_train:n_train + n_val]
    test = paths[n_train + n_val:]
    return train, val, test


def main():
    # Prefer resampled folder if present
    data_root = pathlib.Path("data16k") if pathlib.Path("data16k").exists() else pathlib.Path("data")
    speakers = [p for p in data_root.iterdir() if p.is_dir() and p.name.isdigit()]

    train_rows = []
    val_rows = []
    test_rows = []

    for sp in sorted(speakers):
        wavs = sorted(str(p).replace('\\','/') for p in sp.glob("*.wav"))
        if not wavs:
            continue
        tr, va, te = split_paths(wavs, 0.8, 0.1, seed=43)
        sid = sp.name  # use folder name (e.g., 01..60) as speaker_id
        train_rows.extend([[w, sid] for w in tr])
        val_rows.extend([[w, sid] for w in va])
        test_rows.extend([[w, sid] for w in te])

    pathlib.Path("manifests").mkdir(exist_ok=True)
    with open("manifests/train_manifest.csv", "w", newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(["path","speaker_id"]); w.writerows(train_rows)
    with open("manifests/val_manifest.csv", "w", newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(["path","speaker_id"]); w.writerows(val_rows)
    with open("manifests/test_manifest.csv", "w", newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(["path","speaker_id"]); w.writerows(test_rows)

    print("Wrote manifests: train={}, val={}, test={}".format(len(train_rows), len(val_rows), len(test_rows)))


if __name__ == "__main__":
    main()


