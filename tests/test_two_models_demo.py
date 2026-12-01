import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from run_two_models_demo import OBSERVE, read_tracks, trajectory_comparison_rows


class TwoModelsDemoTests(unittest.TestCase):
    def test_comparison_contains_full_ground_truth_and_both_forecasts(self):
        boxes = [
            {"frame": 100 + index, "x1": index, "y1": index + 10,
             "x2": index + 2, "y2": index + 12}
            for index in range(OBSERVE + 1)
        ]
        track = {"pedestrian_id": "gp_10", "boxes": boxes}

        rows = trajectory_comparison_rows(
            "sample.MP4",
            track,
            [box["frame"] for box in boxes[:OBSERVE]],
            [(20.0, 30.0), (21.0, 31.0)],
            [(22.0, 32.0), (23.0, 33.0)],
            1,
        )

        ground_truth = [row for row in rows if row["model"] == "Ground truth"]
        social_forecast = [row for row in rows if row["model"] == "Social-LSTM"]
        baseline_forecast = [
            row for row in rows if row["model"] == "Constant-velocity baseline"
        ]
        self.assertEqual(len(ground_truth), OBSERVE + 1)
        self.assertEqual(ground_truth[0]["segment"], "observed")
        self.assertEqual(ground_truth[-1]["segment"], "actual_future")
        self.assertEqual([row["frame"] for row in social_forecast], [108, 109])
        self.assertEqual([row["frame"] for row in baseline_forecast], [108, 109])

    def test_reads_string_pedestrian_ids_and_poi_intentions(self):
        root = ET.Element("annotations")
        meta = ET.SubElement(root, "meta")
        task = ET.SubElement(meta, "task")
        size = ET.SubElement(task, "original_size")
        ET.SubElement(size, "width").text = "640"
        ET.SubElement(size, "height").text = "480"

        poi = ET.SubElement(root, "track", label="POI")
        poi_box = ET.SubElement(poi, "box", frame="0")
        ET.SubElement(poi_box, "attribute", name="id").text = "gp_10"
        ET.SubElement(poi_box, "attribute", name="crossing_motive").text = "yes"

        pedestrian = ET.SubElement(root, "track", label="pedestrian")
        box = ET.SubElement(
            pedestrian,
            "box",
            frame="0",
            outside="0",
            xtl="10",
            ytl="20",
            xbr="30",
            ybr="60",
        )
        ET.SubElement(box, "attribute", name="id").text = "gp_10"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.xml"
            ET.ElementTree(root).write(path, encoding="utf-8")

            tracks = read_tracks(path)

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["pedestrian_id"], "gp_10")
        self.assertEqual(tracks[0]["id"], 0)
        self.assertEqual(tracks[0]["label"], "yes")


if __name__ == "__main__":
    unittest.main()
