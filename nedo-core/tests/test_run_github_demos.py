"""Regression checks for asset provenance and cached rollout/video consistency."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_github_demos as demos


class RolloutCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.outputs = self.root / "outputs"
        self.web = self.root / "web"
        self.web.mkdir()
        self.folder = self.outputs / "sphere"
        self.folder.mkdir(parents=True)
        self.weights = self.root / "weights.pt"
        self.weights.write_bytes(b"weights")
        for name, value in {"ROOT": self.root, "OUTPUTS": self.outputs,
                            "WEB_OUTPUTS": self.web, "WEIGHTS": self.weights}.items():
            p = patch.object(demos, name, value)
            p.start()
            self.addCleanup(p.stop)
        demos.write_json(self.folder / "result.json", {"status": "complete"})
        (self.folder / "rollout.npz").write_bytes(b"old trajectory")
        demos.write_json(self.folder / "run_metadata.json", {"fingerprint": "old"})
        self.video = self.web / "sphere.mp4"
        self.video.write_bytes(b"old video")
        demos.write_json(self.folder / "video_metadata.json", {"sha256": demos.sha256(self.video), "fingerprint": "old"})

    def fake_execute(self, arguments, log, env=None):
        if arguments[0].name == "infer.py":
            self.folder.mkdir()
            demos.write_json(self.folder / "result.json", {"status": "complete"})
            (self.folder / "rollout.npz").write_bytes(b"new trajectory")
        else:
            Path(arguments[-1]).write_bytes(b"new video")

    def run_case(self, fingerprint):
        with patch.object(demos, "describe_inputs", return_value={"fingerprint": fingerprint}), \
             patch.object(demos, "hardware", return_value={"name": "test"}), \
             patch.object(demos, "publish_results"), \
             patch.object(demos, "execute", side_effect=self.fake_execute) as execute:
            demos.run_case("sphere", skip_existing=True)
            return [call.args[0][0].name for call in execute.call_args_list]

    def test_changed_inputs_recompute_and_archive_old_video_with_old_rollout(self):
        self.assertEqual(self.run_case("new"), ["infer.py", "render.py"])
        archive = next((self.outputs / "archive").iterdir())
        self.assertEqual((archive / "rollout.npz").read_bytes(), b"old trajectory")
        self.assertEqual((archive / "published-rollout.mp4").read_bytes(), b"old video")
        self.assertEqual(self.video.read_bytes(), b"new video")
        self.assertEqual(demos.read_json(self.folder / "run_metadata.json")["fingerprint"], "new")

    def test_identical_inputs_and_verified_video_do_no_work(self):
        self.assertEqual(self.run_case("old"), [])

    def test_changed_video_is_rendered_again_without_repeating_inference(self):
        self.video.write_bytes(b"mismatched video")
        self.assertEqual(self.run_case("old"), ["render.py"])
        self.assertEqual(self.video.read_bytes(), b"new video")

    def test_video_from_different_inputs_is_not_reused_even_if_bytes_match(self):
        demos.write_json(self.folder / "video_metadata.json",
                         {"sha256": demos.sha256(self.video), "fingerprint": "unrelated"})
        self.assertEqual(self.run_case("old"), ["render.py"])

    def test_failed_render_does_not_leave_previous_video_published(self):
        def fail_render(arguments, log, env=None):
            if arguments[0].name == "render.py":
                raise RuntimeError("render failed")
            self.fake_execute(arguments, log, env)
        with patch.object(demos, "describe_inputs", return_value={"fingerprint": "new"}), \
             patch.object(demos, "hardware", return_value={"name": "test"}), \
             patch.object(demos, "publish_results"), \
             patch.object(demos, "execute", side_effect=fail_render):
            with self.assertRaises(RuntimeError):
                demos.run_case("sphere", True)
        self.assertFalse(self.video.exists())
        self.assertTrue(next((self.outputs / "archive").iterdir()).joinpath("published-rollout.mp4").exists())

    def test_tet_count_comes_from_recorded_input_even_if_current_assets_change(self):
        demos.write_json(self.folder / "run_metadata.json", {"mesh_counts": {"tets": 123}})
        self.assertEqual(demos.element_counts(self.folder, None)[0], 123)


if __name__ == "__main__":
    unittest.main()
