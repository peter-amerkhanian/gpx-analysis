import unittest

import pandas as pd

from gpx_analysis.site.surface import gravel_percent


class GravelPercentTests(unittest.TestCase):
    def test_unknown_roads_are_included_in_denominator(self) -> None:
        segments = pd.DataFrame(
            {
                "step_dist_m": [20.0, 30.0, 50.0],
                "road_type": ["gravel", "road", None],
            }
        )

        self.assertEqual(gravel_percent(segments), 20.0)

    def test_missing_road_type_still_contributes_to_route_distance(self) -> None:
        segments = pd.DataFrame({"step_dist_m": [40.0, 60.0]})

        self.assertEqual(gravel_percent(segments), 0.0)


if __name__ == "__main__":
    unittest.main()
