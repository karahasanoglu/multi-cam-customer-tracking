"""Dashboard: adlar, oturum kaydı ve hazır sonuçlara erişim."""
import tempfile
import unittest
from pathlib import Path

from cafe.analysis import recording
from cafe.core import clips
from cafe.core.results import build
from cafe.dashboard import serve, sessions


class DashboardTests(unittest.TestCase):
    def test_clips_are_numbered_inside_their_venue(self):
        self.assertEqual(clips.clip_name("C_s02"), "Clip 1")
        self.assertEqual(clips.clip_name("C_s05"), "Clip 4")
        self.assertEqual(clips.venue_name("E"), "Korea · Cafe E")

    def test_only_live_sessions_are_served(self):
        path = lambda p: serve.Handler.translate_path(None, p)  # noqa: E731
        self.assertEqual(path("/sessions/x/data.json"), str(build.OUT / "sessions/x/data.json"))
        self.assertEqual(path("/clips/x/data.json"), str(serve.STATIC / "clips/x/data.json"))
        self.assertEqual(path("/"), str(serve.STATIC / "index.html"))

    def test_saved_tracks_are_the_shown_boxes(self):
        row = lambda f, c, l: (f, f / 5, c, l, 99, None, None, "Sitting", "", 0, 0, 1, 1)  # noqa: E731
        t = recording.tracks_of([row(1, 1, 1), row(1, 2, 1), row(1, 1, 2), row(2, 1, 1)], [(0, 7), (1, 7), (2, 3), (3, 7)], {3}, 1)
        self.assertEqual(t[["camera", "global_id", "status"]].values.tolist(), [[1, 7, "confirmed"], [2, 7, "confirmed"], [1, 3, "staff"]])

    def test_number_shown_as_staff_stays_staff_in_the_record(self):
        """19 ekranda personeldi, sonra 32 ile birleşti; 8'in ilk kutuları müşteri görünse de son listede personel."""
        self.assertEqual(recording.staff_of({32, 8}, {19: [4, 352], 32: [0, 88], 8: [30, 2], 5: [500, 3]}), {8, 19, 32})

    def test_start_clears_only_old_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ("20261224_013210_F_s06/people", ".ab12_x9z", "notlarim"):
                (root / d).mkdir(parents=True)
            (root / "dosya.txt").write_text("x")
            self.assertEqual(sessions.clear(root), 2)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["dosya.txt", "notlarim"])
            self.assertEqual(sessions.clear(root / "yok"), 0)

    def test_second_server_cannot_take_the_port(self):
        with serve.Server(("127.0.0.1", 0), serve.Handler) as first, self.assertRaises(OSError):
            serve.Server(first.server_address, serve.Handler)


if __name__ == "__main__":
    unittest.main()
