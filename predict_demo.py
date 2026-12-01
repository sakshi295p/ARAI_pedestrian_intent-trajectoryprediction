"""CPU-only baseline demo for IDD-PeD intention and trajectory prediction."""

import argparse
import csv
import math
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


TRAIN_SETS = ("gp_set_0001", "gp_set_0002", "gp_set_0004", "gp_set_0006", "gp_set_0007")
TEST_SETS = ("gp_set_0003", "gp_set_0005", "gp_set_0008", "gp_set_0009")
OBSERVE_LENGTH = 15
PREDICT_LENGTH = 45
LABELS = {"yes", "maybe", "no"}


def read_tracks(xml_path):
    root = ET.parse(xml_path).getroot()
    width = int(root.findtext("./meta/task/original_size/width"))
    height = int(root.findtext("./meta/task/original_size/height"))
    set_id = xml_path.parent.name
    video_id = xml_path.stem
    intentions = {}
    tracks = []

    for track in root.findall("./track"):
        if track.get("label") != "POI":
            continue
        boxes = track.findall("./box")
        if not boxes:
            continue
        attrs = {item.get("name"): (item.text or "").strip()
                 for item in boxes[0].findall("./attribute")}
        pedestrian_id = attrs.get("id")
        label = attrs.get("crossing_motive", "").lower()
        if pedestrian_id and label in LABELS:
            intentions[pedestrian_id] = label

    for track in root.findall("./track"):
        if track.get("label") != "pedestrian":
            continue

        boxes = []
        labels = []
        for box in track.findall("./box"):
            if box.get("outside") != "0":
                continue
            attrs = {item.get("name"): (item.text or "").strip()
                     for item in box.findall("./attribute")}
            pedestrian_id = attrs.get("id")
            if not pedestrian_id:
                continue
            boxes.append({
                "frame": int(box.get("frame")),
                "x1": float(box.get("xtl")),
                "y1": float(box.get("ytl")),
                "x2": float(box.get("xbr")),
                "y2": float(box.get("ybr")),
            })
            label = attrs.get("crossing_motive", "").lower()
            if label in LABELS:
                labels.append(label)

        if not boxes:
            continue
        boxes.sort(key=lambda item: item["frame"])
        tracks.append({
            "set_id": set_id,
            "video_id": video_id,
            "pedestrian_id": pedestrian_id,
            "width": width,
            "height": height,
            "boxes": boxes,
            "label": Counter(labels).most_common(1)[0][0] if labels
            else intentions.get(pedestrian_id),
        })
    return tracks


def track_features(track, observations):
    boxes = track["boxes"][:observations]
    if len(boxes) < observations:
        raise ValueError("Not enough observed boxes to build track features")

    first, last = boxes[0], boxes[-1]
    first_x = (first["x1"] + first["x2"]) / 2.0
    first_y = (first["y1"] + first["y2"]) / 2.0
    last_x = (last["x1"] + last["x2"]) / 2.0
    last_y = (last["y1"] + last["y2"]) / 2.0
    width = track["width"]
    height = track["height"]
    span = max(1, last["frame"] - first["frame"])
    mean_box_width = statistics.mean(box["x2"] - box["x1"] for box in boxes)
    mean_box_height = statistics.mean(box["y2"] - box["y1"] for box in boxes)

    return [
        first_x / width,
        first_y / height,
        last_x / width,
        last_y / height,
        (last_x - first_x) / width * (observations - 1) / span,
        (last_y - first_y) / height * (observations - 1) / span,
        mean_box_width / width,
        mean_box_height / height,
        ((last["x2"] - last["x1"]) - (first["x2"] - first["x1"])) / width,
        ((last["y2"] - last["y1"]) - (first["y2"] - first["y1"])) / height,
    ]


def sigmoid(value):
    value = max(-40.0, min(40.0, value))
    return 1.0 / (1.0 + math.exp(-value))


class IntentionClassifier:
    def __init__(self, means, scales, weights):
        self.means = means
        self.scales = scales
        self.weights = weights

    def predict_probability(self, features):
        normalized = [(value - mean) / scale
                      for value, mean, scale in zip(features, self.means, self.scales)]
        return sigmoid(self.weights[0] + sum(
            weight * value for weight, value in zip(self.weights[1:], normalized)
        ))


def train_intention_classifier(samples, epochs=1200, learning_rate=0.25, regularization=0.001):
    if not samples:
        raise ValueError("No labeled pedestrian tracks with at least 15 boxes were found in training sets.")
    labels = [target for _, target in samples]
    if len(set(labels)) != 2:
        raise ValueError("Training data must include both crossing and non-crossing examples.")

    feature_count = len(samples[0][0])
    means = [statistics.mean(row[index] for row, _ in samples)
             for index in range(feature_count)]
    scales = []
    for index, mean in enumerate(means):
        scale = statistics.pstdev(row[index] for row, _ in samples)
        scales.append(scale if scale > 1e-8 else 1.0)

    normalized_samples = [
        ([(value - means[index]) / scales[index] for index, value in enumerate(row)], target)
        for row, target in samples
    ]
    counts = Counter(labels)
    class_weights = {label: len(labels) / (2.0 * count) for label, count in counts.items()}
    weights = [0.0] * (feature_count + 1)

    for _ in range(epochs):
        gradients = [0.0] * len(weights)
        total_weight = 0.0
        for row, target in normalized_samples:
            sample_weight = class_weights[target]
            probability = sigmoid(weights[0] + sum(
                weights[index + 1] * value for index, value in enumerate(row)
            ))
            error = (probability - target) * sample_weight
            gradients[0] += error
            for index, value in enumerate(row):
                gradients[index + 1] += error * value
            total_weight += sample_weight

        weights[0] -= learning_rate * gradients[0] / total_weight
        for index in range(1, len(weights)):
            gradient = gradients[index] / total_weight + regularization * weights[index]
            weights[index] -= learning_rate * gradient

    return IntentionClassifier(means, scales, weights)


def linear_slope(frames, values):
    mean_frame = statistics.mean(frames)
    mean_value = statistics.mean(values)
    denominator = sum((frame - mean_frame) ** 2 for frame in frames)
    if denominator == 0:
        return 0.0
    return sum((frame - mean_frame) * (value - mean_value)
               for frame, value in zip(frames, values)) / denominator


def forecast_boxes(track, observations, horizon):
    boxes = track["boxes"][:observations]
    frames = [box["frame"] for box in boxes]
    center_x = [(box["x1"] + box["x2"]) / 2.0 for box in boxes]
    center_y = [(box["y1"] + box["y2"]) / 2.0 for box in boxes]
    slope_x = linear_slope(frames, center_x)
    slope_y = linear_slope(frames, center_y)
    box_width = statistics.mean(box["x2"] - box["x1"] for box in boxes)
    box_height = statistics.mean(box["y2"] - box["y1"] for box in boxes)
    last_frame = frames[-1]
    last_x = center_x[-1]
    last_y = center_y[-1]
    predictions = []

    for step in range(1, horizon + 1):
        frame = last_frame + step
        predicted_x = last_x + slope_x * step
        predicted_y = last_y + slope_y * step
        x1 = max(0.0, min(track["width"], predicted_x - box_width / 2.0))
        y1 = max(0.0, min(track["height"], predicted_y - box_height / 2.0))
        x2 = max(x1, min(track["width"], predicted_x + box_width / 2.0))
        y2 = max(y1, min(track["height"], predicted_y + box_height / 2.0))
        predictions.append({
            "frame": frame,
            "horizon": step,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "center_x": (x1 + x2) / 2.0,
            "center_y": (y1 + y2) / 2.0,
        })
    return predictions


def annotation_files(annotation_root, set_ids):
    files = []
    for set_id in set_ids:
        set_path = annotation_root / set_id
        if set_path.is_dir():
            files.extend(sorted(set_path.glob("*.xml")))
    return files


def main():
    parser = argparse.ArgumentParser(
        description="Train a small CPU baseline on IDD-PeD and forecast held-out tracks."
    )
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data" / "IDDPedestrian")
    parser.add_argument("--test-set", choices=TEST_SETS, default="gp_set_0009")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs" / "pedestrian_predictions.csv")
    parser.add_argument("--observe", type=int, default=OBSERVE_LENGTH)
    parser.add_argument("--predict", type=int, default=PREDICT_LENGTH)
    args = parser.parse_args()

    if args.observe < 2 or args.predict < 1:
        parser.error("--observe must be at least 2 and --predict must be positive")

    annotation_root = args.data / "annotations" / "gopro"
    if not annotation_root.is_dir():
        parser.error("Annotation directory not found: {}".format(annotation_root))

    training_tracks = []
    for path in annotation_files(annotation_root, TRAIN_SETS):
        training_tracks.extend(read_tracks(path))

    training_samples = []
    for track in training_tracks:
        if track["label"] is not None and len(track["boxes"]) >= args.observe:
            target = int(track["label"] in ("yes", "maybe"))
            training_samples.append((track_features(track, args.observe), target))

    classifier = train_intention_classifier(training_samples)

    test_files = annotation_files(annotation_root, (args.test_set,))
    if not test_files:
        parser.error("No annotation XML files found for test set {}".format(args.test_set))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "set_id", "video_id", "pedestrian_id", "observed_until_frame",
        "forecast_frame", "horizon_frames", "intent_probability_crossing",
        "intent_prediction", "x1", "y1", "x2", "y2", "center_x", "center_y",
    ]
    predicted_count = 0
    tested_labels = []
    trajectory_errors = []

    with args.output.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for path in test_files:
            for track in read_tracks(path):
                if len(track["boxes"]) < args.observe:
                    continue
                features = track_features(track, args.observe)
                probability = classifier.predict_probability(features)
                intent = "crossing" if probability >= 0.5 else "not_crossing"
                observed_until = track["boxes"][args.observe - 1]["frame"]
                predictions = forecast_boxes(track, args.observe, args.predict)
                actual_by_frame = {box["frame"]: box for box in track["boxes"]}

                if track["label"] is not None:
                    tested_labels.append((track["label"] in ("yes", "maybe"), probability >= 0.5))

                for prediction in predictions:
                    writer.writerow({
                        "set_id": track["set_id"],
                        "video_id": track["video_id"],
                        "pedestrian_id": track["pedestrian_id"],
                        "observed_until_frame": observed_until,
                        "forecast_frame": prediction["frame"],
                        "horizon_frames": prediction["horizon"],
                        "intent_probability_crossing": "{:.6f}".format(probability),
                        "intent_prediction": intent,
                        "x1": "{:.2f}".format(prediction["x1"]),
                        "y1": "{:.2f}".format(prediction["y1"]),
                        "x2": "{:.2f}".format(prediction["x2"]),
                        "y2": "{:.2f}".format(prediction["y2"]),
                        "center_x": "{:.2f}".format(prediction["center_x"]),
                        "center_y": "{:.2f}".format(prediction["center_y"]),
                    })
                    actual = actual_by_frame.get(prediction["frame"])
                    if actual is not None:
                        actual_x = (actual["x1"] + actual["x2"]) / 2.0
                        actual_y = (actual["y1"] + actual["y2"]) / 2.0
                        trajectory_errors.append(math.hypot(
                            prediction["center_x"] - actual_x,
                            prediction["center_y"] - actual_y,
                        ))
                predicted_count += 1

    if predicted_count == 0:
        args.output.unlink(missing_ok=True)
        raise ValueError("No test pedestrians had at least {} observed boxes.".format(args.observe))

    print("Baseline: motion logistic regression + constant-velocity box forecast")
    print("Training tracks: {}".format(len(training_samples)))
    print("Predicted pedestrians: {}".format(predicted_count))
    if tested_labels:
        accuracy = sum(expected == actual for expected, actual in tested_labels) / len(tested_labels)
        label_counts = Counter(
            "crossing" if expected else "not_crossing"
            for expected, _ in tested_labels
        )
        print("Held-out labels: {}".format(dict(label_counts)))
        print("Held-out intention accuracy: {:.3f} ({} labeled pedestrians)".format(
            accuracy, len(tested_labels)
        ))
        if len(label_counts) < 2:
            print("Note: this test set has only one intention class; accuracy is not a balanced quality measure.")
    if trajectory_errors:
        print("Held-out center displacement error: {:.2f}px mean over {} forecast frames".format(
            statistics.mean(trajectory_errors), len(trajectory_errors)
        ))
    print("CSV: {}".format(args.output.resolve()))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ET.ParseError, ValueError) as error:
        print("Prediction failed: {}".format(error), file=sys.stderr)
        sys.exit(1)
