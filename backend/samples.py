import json
from config import SAMPLES_FILE


def ensure_data_file():
    SAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not SAMPLES_FILE.exists():
        SAMPLES_FILE.write_text("[]", encoding="utf-8")


def load_samples():
    ensure_data_file()

    try:
        with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data if isinstance(data, list) else []

    except Exception:
        return []


def save_samples(samples):
    ensure_data_file()

    with open(SAMPLES_FILE, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)


def clear_samples():
    save_samples([])


def add_sample_record(length_mm, width_mm, height_mm, features):
    samples = load_samples()

    sample = {
        "length_mm": float(length_mm),
        "width_mm": float(width_mm),
        "height_mm": float(height_mm),
        "features": features,
    }

    samples.append(sample)
    save_samples(samples)

    return sample


def feature_distance(f1, f2):
    d1 = abs(f1["ratio_long"] - f2["ratio_long"])
    d2 = abs(f1["ratio_short"] - f2["ratio_short"])

    d3 = abs(f1["box_area_pix"] - f2["box_area_pix"]) / max(
        f1["box_area_pix"],
        f2["box_area_pix"],
        1.0,
    )

    return d1 * 2.0 + d2 * 2.0 + d3


def predict_height_from_samples(features):
    samples = load_samples()

    if len(samples) == 0:
        return None, []

    scored = []

    for sample in samples:
        if "features" not in sample:
            continue

        dist = feature_distance(features, sample["features"])
        scored.append((dist, sample))

    if not scored:
        return None, []

    scored.sort(key=lambda x: x[0])
    topk = scored[: min(3, len(scored))]

    eps = 1e-6
    weights = []
    heights = []

    for dist, sample in topk:
        weight = 1.0 / (dist + eps)
        weights.append(weight)
        heights.append(float(sample["height_mm"]))

    pred_height = sum(w * h for w, h in zip(weights, heights)) / sum(weights)

    refs = []

    for dist, sample in topk:
        refs.append(
            {
                "length_mm": sample["length_mm"],
                "width_mm": sample["width_mm"],
                "height_mm": sample["height_mm"],
                "distance": round(dist, 4),
            }
        )

    return round(pred_height, 1), refs