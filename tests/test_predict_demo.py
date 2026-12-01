import unittest

from predict_demo import forecast_boxes, train_intention_classifier


class PredictionDemoTests(unittest.TestCase):
    def test_constant_velocity_forecast_uses_only_observation_boxes(self):
        track = {
            "width": 100,
            "height": 100,
            "boxes": [
                {"frame": 0, "x1": 10, "y1": 20, "x2": 20, "y2": 30},
                {"frame": 1, "x1": 12, "y1": 22, "x2": 22, "y2": 32},
                {"frame": 2, "x1": 14, "y1": 24, "x2": 24, "y2": 34},
                {"frame": 3, "x1": 90, "y1": 90, "x2": 100, "y2": 100},
            ],
        }

        prediction = forecast_boxes(track, observations=3, horizon=1)[0]

        self.assertEqual(prediction["frame"], 3)
        self.assertAlmostEqual(prediction["center_x"], 21.0)
        self.assertAlmostEqual(prediction["center_y"], 31.0)

    def test_intention_classifier_returns_bounded_probability(self):
        samples = [
            ([0.0, 0.0], 0),
            ([0.1, 0.0], 0),
            ([0.9, 1.0], 1),
            ([1.0, 0.9], 1),
        ]
        model = train_intention_classifier(samples, epochs=300)

        probability = model.predict_probability([0.95, 0.95])

        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        self.assertGreater(probability, model.predict_probability([0.05, 0.05]))


if __name__ == "__main__":
    unittest.main()
