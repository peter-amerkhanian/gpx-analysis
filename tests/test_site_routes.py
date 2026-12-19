import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gpx_analysis.site.routes import load_routes


class RouteSlugTests(unittest.TestCase):
    def test_infers_slug_and_rejects_duplicate_filenames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "routes.yml"
            name = "OAK_Hills_Skyline_Loop.gpx"
            (root / "nested").mkdir()
            (root / "nested" / name).touch()
            entry = f"routes:\n  - source: nested/{name}\n"
            manifest.write_text(entry)
            self.assertEqual(load_routes(manifest, root)[0].slug, "OAK_Hills_Skyline_Loop")

            (root / name).touch()
            manifest.write_text(entry + f"  - source: {name}\n")
            with self.assertRaisesRegex(ValueError, "Duplicate route slug"):
                load_routes(manifest, root)
