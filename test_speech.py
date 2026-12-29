"""uv run --with numpy python -m unittest"""
import re, tempfile, unittest
from pathlib import Path

import speech
from media import FPS


def shown(words):
    """The caption lines as (start, end, text) in seconds, without the styling codes."""
    with tempfile.TemporaryDirectory() as tmp:
        speech.ass_file(f"{tmp}/c.ass", words, lambda t: 1390)
        lines = [x.split(",", 9) for x in Path(f"{tmp}/c.ass").read_text().splitlines() if x.startswith("Dialogue")]
    sec = lambda t: sum(float(x) * k for x, k in zip(t.split(":"), (3600, 60, 1)))
    return [(sec(x[1]), sec(x[2]), re.sub(r"\{.*?\}", "", x[9])) for x in lines]


class Captions(unittest.TestCase):
    def test_only_one_caption_line_at_a_time_in_the_opening(self):
        lines = shown([{"w": "So", "s": 0.12, "e": 0.2}, {"w": "we", "s": 0.2, "e": 0.28},
                       {"w": "begin.", "s": 0.28, "e": 0.7}, {"w": "Now", "s": 0.8, "e": 1.1}])
        self.assertEqual(lines[0][0], 0)  # the first frame already has a caption
        for a, b in zip(lines, lines[1:]):
            self.assertGreaterEqual(b[0], a[1])

    def test_a_short_first_caption_does_not_sit_under_the_second(self):
        lines = shown([{"w": "No.", "s": 0.05, "e": 0.2}, {"w": "Never", "s": 0.25, "e": 0.7}])
        self.assertGreaterEqual(lines[1][0], lines[0][1])

    def test_a_word_inside_a_cut_pause_stays_in_the_captions(self):
        keeps = [(0, 2 * FPS), (4 * FPS, 6 * FPS)]  # the pause from 2 s to 4 s is cut
        words = [{"w": "wait", "s": 1.5, "e": 1.9}, {"w": "a", "s": 2.6, "e": 2.8},
                 {"w": "minute", "s": 4.1, "e": 4.6}]
        said = speech.remap_words(words, keeps, 0, {})
        self.assertEqual([w["w"] for w in said], ["wait", "a", "minute"])
        self.assertAlmostEqual(said[1]["s"], 2)  # at the seam
        self.assertIn("wait a minute", [text for _, _, text in shown(said)])


if __name__ == "__main__":
    unittest.main()
