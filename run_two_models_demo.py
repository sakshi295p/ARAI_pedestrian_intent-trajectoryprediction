"""Fine-tune the bundled intention model and Social-LSTM on available IDD-PeD data."""

import argparse
import csv
import importlib.util
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from predict_demo import forecast_boxes


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "IDDPedestrian"
ANNOTATIONS = DATA_ROOT / "annotations" / "gopro"
PIP_ROOT = ROOT / "Pedestrian-Intention-Prediction-master" / "intention_prediction"
SOCIAL_ROOT = ROOT / "social-lstm-master"
PIP_CHECKPOINT = PIP_ROOT / "models" / "cnnlstm2-vgg16-lausanne-noembedder_with_model.pt"
TRAIN_SETS = ("gp_set_0001", "gp_set_0002", "gp_set_0004", "gp_set_0006", "gp_set_0007")
OBSERVE = 8
PREDICT = 12


def _attributes(box):
    return {
        item.get("name"): (item.text or "").strip()
        for item in box.findall("./attribute")
    }


def read_tracks(xml_path):
    root = ET.parse(str(xml_path)).getroot()
    width = int(root.findtext("./meta/task/original_size/width"))
    height = int(root.findtext("./meta/task/original_size/height"))
    intentions = {}
    tracks = []

    id_lookup = {}
    for track in root.findall("./track"):
        if track.get("label") != "POI":
            continue
        boxes = track.findall("./box")
        if not boxes:
            continue
        attrs = _attributes(boxes[0])
        pedestrian_id = attrs.get("id")
        intention = attrs.get("crossing_motive", "").lower()
        if pedestrian_id and intention in ("yes", "maybe", "no"):
            intentions[pedestrian_id] = intention

    for track in root.findall("./track"):
        if track.get("label") != "pedestrian":
            continue

        boxes = []
        labels = []
        pedestrian_id = track.get("id")
        for box in track.findall("./box"):
            if box.get("outside") != "0":
                continue
            attrs = _attributes(box)
            pedestrian_id = attrs.get("id") or pedestrian_id
            boxes.append({
                "frame": int(box.get("frame")),
                "x1": float(box.get("xtl")),
                "y1": float(box.get("ytl")),
                "x2": float(box.get("xbr")),
                "y2": float(box.get("ybr")),
            })
            label = attrs.get("crossing_motive", "").lower()
            if label in ("yes", "maybe", "no"):
                labels.append(label)

        if not boxes or not pedestrian_id:
            continue
        boxes.sort(key=lambda box: box["frame"])
        if pedestrian_id not in id_lookup:
            id_lookup[pedestrian_id] = len(id_lookup)
        tracks.append({
            "id": id_lookup[pedestrian_id],
            "pedestrian_id": pedestrian_id,
            "boxes": boxes,
            "label": Counter(labels).most_common(1)[0][0]
            if labels else intentions.get(pedestrian_id),
            "width": width,
            "height": height,
        })
    return tracks


def video_for(xml_path):
    filename = xml_path.stem + ".MP4"
    candidates = (
        ROOT / filename,
        DATA_ROOT / "videos" / "gopro" / xml_path.parent.name / filename,
        ROOT / xml_path.parent.name / filename,
    )
    return next((path for path in candidates if path.is_file()), None)


def _tensor_from_crop(frame, box, cv2, torch):
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, int(box["x1"])))
    y1 = max(0, min(height - 1, int(box["y1"])))
    x2 = max(x1 + 1, min(width, int(box["x2"])))
    y2 = max(y1 + 1, min(height, int(box["y2"])))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (40, 100), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy()).float() / 255.0
    mean = tensor.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = tensor.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    return (tensor - mean) / std


def crop_sequence(capture, boxes, cv2, torch):
    images = []
    for box in boxes[:OBSERVE]:
        capture.set(cv2.CAP_PROP_POS_FRAMES, box["frame"])
        success, frame = capture.read()
        if not success:
            return None
        image = _tensor_from_crop(frame, box, cv2, torch)
        if image is None:
            return None
        images.append(image)
    return torch.stack(images)


def intention_model(torch):
    if not PIP_CHECKPOINT.is_file():
        raise FileNotFoundError("Intention checkpoint not found: {}".format(PIP_CHECKPOINT))

    spec = importlib.util.spec_from_file_location(
        "_iddped_pip_models",
        str(PIP_ROOT / "scripts" / "models.py"),
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    checkpoint = torch.load(str(PIP_CHECKPOINT), map_location="cpu", weights_only=False)
    args = checkpoint["args"]

    # The checkpoint contains VGG weights, so avoid downloading ImageNet weights
    # when constructing the model before loading the checkpoint.
    torchvision_models = module.models
    original_vgg16 = torchvision_models.vgg16
    torchvision_models.vgg16 = lambda pretrained=True, **kwargs: original_vgg16(weights=None)
    try:
        model = module.CNNLSTM2(
            embedding_dim=args["embedding_dim"],
            h_dim=args["h_dim"],
            dropout=0.0,
        )
    finally:
        torchvision_models.vgg16 = original_vgg16
    model.load_state_dict(checkpoint["best_state"])
    return model


def encode_intention_samples(model, samples, torch):
    flat_images = torch.cat([images for images, _ in samples], dim=0)
    features = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(flat_images), 32):
            batch = flat_images[start:start + 32]
            encoded = model.model(batch).flatten(start_dim=1)
            features.append(encoded)
    return torch.cat(features).view(len(samples), OBSERVE, -1), torch.tensor(
        [label for _, label in samples], dtype=torch.long
    )


def fit_intention_model(model, samples, epochs, torch):
    if len({label for _, label in samples}) < 2:
        raise ValueError("Available training clips must include both intention classes.")

    features, labels = encode_intention_samples(model, samples, torch)
    counts = torch.bincount(labels, minlength=2).float()
    class_weights = counts.sum() / (2 * counts.clamp_min(1))
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    trainable = list(model.lstm.parameters()) + list(model.linear_classifier.parameters())
    optimizer = torch.optim.Adam(trainable, lr=0.001)
    model.train()

    for _ in range(epochs):
        order = torch.randperm(len(labels))
        for start in range(0, len(order), 8):
            indexes = order[start:start + 8]
            sequence = features[indexes].transpose(0, 1)
            sequence = model.model_dropout(model.model_relu(sequence))
            _, (hidden, _) = model.lstm(sequence)
            logits = model.linear_classifier(
                model.lstm_dropout(model.lstm_relu(hidden.squeeze(0)))
            )
            loss = criterion(logits, labels[indexes])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    return counts.tolist()


def collect_intention_samples(cv2, torch, max_tracks):
    candidates = []
    for set_id in TRAIN_SETS:
        for xml_path in sorted((ANNOTATIONS / set_id).glob("*.xml")):
            video_path = video_for(xml_path)
            if video_path is None:
                continue
            by_label = defaultdict(list)
            for track in read_tracks(xml_path):
                if track["label"] in ("yes", "maybe", "no") and len(track["boxes"]) >= OBSERVE:
                    by_label[0 if track["label"] == "no" else 1].append(track)
            rng = random.Random(42 + len(candidates))
            selected = []
            per_class = max(1, max_tracks // 2)
            for label, tracks in by_label.items():
                rng.shuffle(tracks)
                selected.extend((video_path, track, label) for track in tracks[:per_class])
            candidates.extend(selected)

    samples = []
    by_video = defaultdict(list)
    for video_path, track, label in candidates:
        by_video[video_path].append((track, label))
    for video_path, video_tracks in by_video.items():
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            print("Skipping unreadable training video: {}".format(video_path))
            continue
        for track, label in video_tracks:
            images = crop_sequence(capture, track["boxes"], cv2, torch)
            if images is not None:
                samples.append((images, label))
        capture.release()
    return samples


def scene_frames(tracks):
    frames = defaultdict(dict)
    for track in tracks:
        for box in track["boxes"]:
            x = (box["x1"] + box["x2"]) / 2.0
            y = (box["y1"] + box["y2"]) / 2.0
            frames[box["frame"]][track["id"]] = (x, y)
    return frames


def social_windows(xml_paths, limit, observe, predict):
    windows = []
    sequence_length = observe + predict
    for xml_path in xml_paths:
        tracks = read_tracks(xml_path)
        frames = scene_frames(tracks)
        frame_numbers = sorted(frames)
        dims = (tracks[0]["width"], tracks[0]["height"]) if tracks else (1, 1)
        for offset in range(0, len(frame_numbers) - sequence_length + 1, sequence_length):
            selected_frames = frame_numbers[offset:offset + sequence_length]
            if len(selected_frames) != sequence_length:
                continue
            window = [frames[frame] for frame in selected_frames]
            if (
                sum(bool(frame) for frame in window) >= sequence_length // 2
                and max(len(frame) for frame in window) >= 2
            ):
                windows.append((window, dims))
    rng = random.Random(2026)
    rng.shuffle(windows)
    return windows[:limit]


def make_dense_sequence(frames, torch):
    ids = sorted({ped_id for frame in frames for ped_id in frame})
    if not ids:
        raise ValueError("Social-LSTM window contains no pedestrian positions.")
    lookup = {ped_id: index for index, ped_id in enumerate(ids)}
    coordinates = torch.zeros(len(frames), len(ids), 2)
    present = []
    first_values = {}
    vectorized = torch.zeros_like(coordinates)

    for step, frame in enumerate(frames):
        present.append(sorted(frame))
        for ped_id, position in frame.items():
            index = lookup[ped_id]
            coordinates[step, index] = torch.tensor(position, dtype=torch.float32)
            first_values.setdefault(ped_id, coordinates[step, index].clone())
            vectorized[step, index] = coordinates[step, index] - first_values[ped_id]
    return coordinates, vectorized, present, lookup, first_values


def social_model_args(sequence_length):
    return SimpleNamespace(
        input_size=2,
        output_size=5,
        rnn_size=64,
        embedding_size=32,
        grid_size=4,
        neighborhood_size=32,
        maxNumPeds=64,
        dropout=0.1,
        use_cuda=False,
        gru=False,
        seq_length=sequence_length,
    )


def fit_social_model(windows, epochs, torch):
    sys.path.insert(0, str(SOCIAL_ROOT))
    from grid import getSequenceGridMask
    from helper import Gaussian2DLikelihood, vectorize_seq
    from model import SocialModel

    args = social_model_args(OBSERVE + PREDICT - 1)
    model = SocialModel(args)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=0.01, weight_decay=0.0005)

    for _ in range(epochs):
        random.shuffle(windows)
        for frames, dimensions in windows:
            coordinates, _, present, lookup, _ = make_dense_sequence(frames, torch)
            grids = getSequenceGridMask(
                coordinates,
                dimensions,
                present,
                args.neighborhood_size,
                args.grid_size,
                False,
            )
            vectorized, _ = vectorize_seq(coordinates, present, lookup)
            hidden = torch.zeros(len(lookup), args.rnn_size)
            cell = torch.zeros(len(lookup), args.rnn_size)
            outputs, _, _ = model(
                vectorized[:-1],
                grids[:-1],
                hidden,
                cell,
                present[:-1],
                [len(ids) for ids in present[:-1]],
                None,
                lookup,
            )
            loss = Gaussian2DLikelihood(outputs, vectorized[1:], present[1:], lookup)
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

    model.eval()
    return model


def predict_social(model, tracks, target, torch):
    sys.path.insert(0, str(SOCIAL_ROOT))
    from grid import getGridMask
    from helper import getCoef

    observed_boxes = target["boxes"][:OBSERVE]
    frame_numbers = [box["frame"] for box in observed_boxes]
    frames = scene_frames(tracks)
    observations = [frames[frame] for frame in frame_numbers]
    target_id = target["id"]

    nearby = observations[-1]
    if target_id not in nearby:
        raise ValueError("Selected pedestrian is absent from the last observed frame.")
    target_xy = nearby[target_id]
    neighbor_ids = sorted(nearby)
    neighbor_ids.sort(key=lambda ped_id: (
        (nearby[ped_id][0] - target_xy[0]) ** 2 +
        (nearby[ped_id][1] - target_xy[1]) ** 2
    ))
    selected_ids = set(neighbor_ids[:16])
    observations = [
        {ped_id: position for ped_id, position in frame.items() if ped_id in selected_ids}
        for frame in observations
    ]

    coordinates, vectorized, present, lookup, first_values = make_dense_sequence(observations, torch)
    args = model.args
    hidden = torch.zeros(len(lookup), args.rnn_size)
    cell = torch.zeros(len(lookup), args.rnn_size)
    dimensions = (target["width"], target["height"])

    with torch.no_grad():
        for step in range(OBSERVE - 1):
            grid = getGridMask(
                coordinates[step],
                dimensions,
                len(present[step]),
                args.neighborhood_size,
                args.grid_size,
            )
            _, hidden, cell = model(
                vectorized[step].view(1, len(lookup), 2),
                [torch.from_numpy(grid).float()],
                hidden,
                cell,
                [present[step]],
                [len(present[step])],
                None,
                lookup,
            )

        current = vectorized[-1].clone()
        all_ids = sorted(lookup)
        predictions = []
        for step in range(PREDICT):
            absolute = current.clone()
            for ped_id, index in lookup.items():
                absolute[index] += first_values[ped_id]
            grid = getGridMask(
                absolute,
                dimensions,
                len(all_ids),
                args.neighborhood_size,
                args.grid_size,
            )
            output, hidden, cell = model(
                current.view(1, len(lookup), 2),
                [torch.from_numpy(grid).float()],
                hidden,
                cell,
                [all_ids],
                [len(all_ids)],
                None,
                lookup,
            )
            mux, muy, _, _, _ = getCoef(output)
            current = torch.stack((mux[0], muy[0]), dim=1)
            target_index = lookup[target_id]
            point = current[target_index] + first_values[target_id]
            predictions.append((float(point[0]), float(point[1])))
    return frame_numbers, predictions


def predict_intention(model, capture, track, cv2, torch):
    images = crop_sequence(capture, track["boxes"], cv2, torch)
    if images is None:
        raise ValueError("Could not read the observed crop sequence for pedestrian {}.".format(track["id"]))
    with torch.no_grad():
        logits = model([images])
        return float(torch.softmax(logits, dim=1)[0, 1])


def trajectory_comparison_rows(video_name, track, observed_frames, social_predictions,
                               baseline_predictions, frame_step):
    rows = []
    for index, box in enumerate(track["boxes"]):
        rows.append({
            "model": "Ground truth",
            "video": video_name,
            "pedestrian_id": track["pedestrian_id"],
            "frame": box["frame"],
            "segment": "observed" if index < OBSERVE else "actual_future",
            "x": (box["x1"] + box["x2"]) / 2.0,
            "y": (box["y1"] + box["y2"]) / 2.0,
        })

    for model_name, predictions in (
        ("Social-LSTM", social_predictions),
        ("Constant-velocity baseline", baseline_predictions),
    ):
        for step, (x, y) in enumerate(predictions, 1):
            rows.append({
                "model": model_name,
                "video": video_name,
                "pedestrian_id": track["pedestrian_id"],
                "frame": observed_frames[-1] + frame_step * step,
                "segment": "predicted",
                "x": x,
                "y": y,
            })
    return rows


def render_demo(
    video_path,
    frame_number,
    track,
    observed_frames,
    social_predictions,
    baseline_predictions,
    actual_trajectory,
    probability,
    output_path,
    plot_path,
    cv2,
):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError("Could not open test video: {}".format(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, image = capture.read()
    capture.release()
    if not success:
        raise OSError("Could not read test frame {}.".format(frame_number))

    history = []
    for box in track["boxes"][:OBSERVE]:
        history.append((
            int((box["x1"] + box["x2"]) / 2.0),
            int((box["y1"] + box["y2"]) / 2.0),
        ))
    actual_path = [
        (int((box["x1"] + box["x2"]) / 2.0), int((box["y1"] + box["y2"]) / 2.0))
        for box in track["boxes"]
    ]
    for left, right in zip(actual_path, actual_path[1:]):
        cv2.line(image, left, right, (180, 180, 180), 2)
    for left, right in zip(history, history[1:]):
        cv2.line(image, left, right, (255, 220, 0), 3)
    social_path = [history[-1]] + social_predictions if history else social_predictions
    baseline_path = [history[-1]] + baseline_predictions if history else baseline_predictions
    for left, right in zip(social_path, social_path[1:]):
        cv2.line(
            image,
            (int(left[0]), int(left[1])),
            (int(right[0]), int(right[1])),
            (0, 165, 255),
            3,
        )
    for left, right in zip(baseline_path, baseline_path[1:]):
        cv2.line(
            image,
            (int(left[0]), int(left[1])),
            (int(right[0]), int(right[1])),
            (255, 0, 180),
            3,
        )
    if history:
        cv2.circle(image, history[-1], 7, (255, 220, 0), -1)
    if social_predictions:
        cv2.circle(
            image,
            (int(social_predictions[-1][0]), int(social_predictions[-1][1])),
            8,
            (0, 0, 255),
            -1,
        )
    last_box = track["boxes"][OBSERVE - 1]
    cv2.rectangle(
        image,
        (int(last_box["x1"]), int(last_box["y1"])),
        (int(last_box["x2"]), int(last_box["y2"])),
        (255, 220, 0),
        2,
    )

    intent = "CROSSING" if probability >= 0.5 else "NOT CROSSING"
    cv2.rectangle(image, (0, 0), (image.shape[1], 74), (20, 24, 36), -1)
    cv2.putText(
        image,
        "PIP: {} ({:.1f}%) | Social-LSTM: {} steps | IDD-PeD label: {}".format(
            intent, probability * 100.0, len(social_predictions), track["label"] or "unknown"
        ),
        (24, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    cv2.putText(image, "Observed", (24, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
    cv2.putText(image, "Social-LSTM forecast", (160, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2)
    cv2.putText(image, "Constant-velocity baseline", (430, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 180), 2)
    cv2.putText(image, "Full ground truth", (790, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (65, 65, 65), 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError("Could not save demo image: {}".format(output_path))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(9, 6))
    axis.plot(
        [point[0] for point in history],
        [point[1] for point in history],
        color="#28c8d8",
        marker="o",
        label="Observed input",
    )
    axis.plot(
        [point[0] for point in actual_trajectory],
        [point[1] for point in actual_trajectory],
        color="#a8b0be",
        linestyle="--",
        marker=".",
        label="Full ground truth",
    )
    axis.plot(
        [point[0] for point in social_path],
        [point[1] for point in social_path],
        color="#ff9a3c",
        marker="o",
        label="Social-LSTM forecast",
    )
    axis.plot(
        [point[0] for point in baseline_path],
        [point[1] for point in baseline_path],
        color="#c85ac8",
        marker="o",
        label="Constant-velocity baseline",
    )
    axis.invert_yaxis()
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel("Pixel x")
    axis.set_ylabel("Pixel y")
    axis.set_title(
        "Pedestrian {} | P(crossing)={:.1f}% | frames {}-{}".format(
            track["pedestrian_id"], probability * 100.0, observed_frames[0], observed_frames[-1]
        )
    )
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(str(plot_path), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "two_new_models")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-tracks-per-video", type=int, default=16)
    parser.add_argument("--social-windows", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.train_tracks_per_video < 2 or args.social_windows < 1:
        parser.error("Training limits must be positive, with at least two intention tracks per video.")

    import cv2
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(7)
    random.seed(7)
    test_xml = ANNOTATIONS / "gp_set_0009" / "gp_set_0009_vid_0001.xml"
    test_video = video_for(test_xml)
    if test_video is None:
        parser.error("Test video is missing: {}".format(test_xml.stem + ".MP4"))

    train_samples = collect_intention_samples(cv2, torch, args.train_tracks_per_video)
    if not train_samples:
        parser.error("No labeled IDD-PeD tracks with available source videos were found.")
    intention = intention_model(torch)
    counts = fit_intention_model(intention, train_samples, args.epochs, torch)

    social_xmls = [
        path
        for set_id in TRAIN_SETS
        for path in sorted((ANNOTATIONS / set_id).glob("*.xml"))
    ]
    windows = social_windows(social_xmls, args.social_windows, OBSERVE, PREDICT)
    if not windows:
        parser.error("No Social-LSTM training windows could be built from IDD-PeD annotations.")
    social = fit_social_model(windows, args.epochs, torch)

    test_tracks = read_tracks(test_xml)
    eligible = [track for track in test_tracks if len(track["boxes"]) >= OBSERVE]
    if not eligible:
        parser.error("No test pedestrian has enough annotated observations.")
    def observed_distance(track):
        boxes = track["boxes"][:OBSERVE]
        return sum(
            ((right["x1"] + right["x2"] - left["x1"] - left["x2"]) / 2.0) ** 2
            + ((right["y1"] + right["y2"] - left["y1"] - left["y2"]) / 2.0) ** 2
            for left, right in zip(boxes, boxes[1:])
        )

    target = max(eligible, key=observed_distance)

    capture = cv2.VideoCapture(str(test_video))
    if not capture.isOpened():
        parser.error("Could not open test video: {}".format(test_video))
    probability = predict_intention(intention, capture, target, cv2, torch)
    capture.release()

    observed_frames, predicted = predict_social(social, test_tracks, target, torch)
    frame_step = 1
    if len(observed_frames) > 1:
        frame_step = max(1, round((observed_frames[-1] - observed_frames[0]) / (len(observed_frames) - 1)))
    actual_trajectory = [
        ((box["x1"] + box["x2"]) / 2.0, (box["y1"] + box["y2"]) / 2.0)
        for box in target["boxes"]
    ]
    baseline_predictions = [
        (box["center_x"], box["center_y"])
        for box in forecast_boxes(target, OBSERVE, PREDICT)
    ]
    actual_by_frame = {
        box["frame"]: (
            (box["x1"] + box["x2"]) / 2.0,
            (box["y1"] + box["y2"]) / 2.0,
        )
        for box in target["boxes"]
    }
    prediction_path = args.output_dir / "predictions.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with prediction_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=(
            "model", "video", "pedestrian_id", "observed_until_frame", "forecast_frame",
            "intent_probability_crossing", "intent_prediction", "intent_ground_truth",
            "x", "y", "actual_x", "actual_y",
        ))
        writer.writeheader()
        for step, (x, y) in enumerate(predicted, 1):
            writer.writerow({
                "model": "Social-LSTM",
                "video": test_video.name,
                "pedestrian_id": target["id"],
                "observed_until_frame": observed_frames[-1],
                "forecast_frame": observed_frames[-1] + frame_step * step,
                "intent_probability_crossing": "{:.6f}".format(probability),
                "intent_prediction": "crossing" if probability >= 0.5 else "not_crossing",
                "intent_ground_truth": target["label"] or "",
                "x": "{:.2f}".format(x),
                "y": "{:.2f}".format(y),
                "actual_x": "{:.2f}".format(actual_by_frame[observed_frames[-1] + frame_step * step][0])
                if observed_frames[-1] + frame_step * step in actual_by_frame else "",
                "actual_y": "{:.2f}".format(actual_by_frame[observed_frames[-1] + frame_step * step][1])
                if observed_frames[-1] + frame_step * step in actual_by_frame else "",
            })

    comparison_path = args.output_dir / "trajectory_comparison.csv"
    comparison_rows = trajectory_comparison_rows(
        test_video.name,
        target,
        observed_frames,
        predicted,
        baseline_predictions,
        frame_step,
    )
    with comparison_path.open("w", newline="", encoding="utf-8") as comparison_file:
        writer = csv.DictWriter(
            comparison_file,
            fieldnames=("model", "video", "pedestrian_id", "frame", "segment", "x", "y"),
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    image_path = args.output_dir / "two_models_demo.jpg"
    plot_path = args.output_dir / "trajectory_plot.jpg"
    render_demo(
        test_video,
        observed_frames[-1],
        target,
        observed_frames,
        predicted,
        baseline_predictions,
        actual_trajectory,
        probability,
        image_path,
        plot_path,
        cv2,
    )
    print("Intention model: Pedestrian-Intention-Prediction CNN-LSTM, fine-tuned on {} available IDD-PeD clips ({} non-crossing / {} crossing tracks).".format(
        len(train_samples), int(counts[0]), int(counts[1])
    ))
    print("Trajectory model: Social-LSTM, trained on {} IDD-PeD trajectory windows.".format(len(windows)))
    print("Test pedestrian: {} | P(crossing)={:.3f}".format(target["id"], probability))
    print("Image: {}".format(image_path.resolve()))
    print("Trajectory plot: {}".format(plot_path.resolve()))
    print("Full trajectory comparison CSV: {}".format(comparison_path.resolve()))
    print("CSV: {}".format(prediction_path.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
