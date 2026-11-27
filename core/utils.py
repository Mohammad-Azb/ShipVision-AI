from collections import Counter


def get_class_name(names, class_id: int) -> str:
    """Resolve a class ID using Ultralytics' names mapping or a names list."""
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), f"Class {class_id}")))

    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])

    return f"Class {class_id}"


def summarize_detections(result) -> dict:
    """Return total detections, unique classes and per-class counts."""
    counts = Counter()
    confidences = []

    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        class_ids = boxes.cls.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()

        for class_id in class_ids:
            name = get_class_name(result.names, int(class_id))
            counts[name] += 1

    sorted_counts = dict(sorted(counts.items(), key=lambda item: item[0].lower()))

    return {
        "total": int(sum(sorted_counts.values())),
        "unique_classes": len(sorted_counts),
        "counts": sorted_counts,
        "mean_confidence": (
            float(sum(confidences) / len(confidences)) if confidences else 0.0
        ),
        "confidences": confidences,
    }
