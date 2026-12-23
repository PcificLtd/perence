import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import record


class RecordTest(unittest.TestCase):
    def test_container_cpu_v1_throttling_is_a_delta_in_nanoseconds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            cpu, memory = root/"cpu", root/"memory"
            cpu.mkdir()
            memory.mkdir()
            (cpu/"cpu.cfs_quota_us").write_text("1537500\n")
            (cpu/"cpu.cfs_period_us").write_text("100000\n")
            (memory/"memory.usage_in_bytes").write_text("1048576")
            (cpu/"cpu.stat").write_text("nr_periods 12\nnr_throttled 7\nthrottled_time 12345\n")
            before = record.group_snapshot(root)
            (cpu/"cpu.stat").write_text("nr_periods 17\nnr_throttled 10\nthrottled_time 12946\nextra 4\n")
            (memory/"memory.usage_in_bytes").write_text("8192")
            self.assertEqual(record.group_usage(before, record.group_snapshot(root)), {
                "version": 1, "quota_cpus": 15.375, "periods_delta": 5,
                "throttled_periods_delta": 3, "throttled_ns_delta": 601,
                "memory_start_bytes": 1048576, "memory_end_bytes": 8192})
            (cpu/"cpu.cfs_quota_us").write_text("-1")
            self.assertIsNone(record.group_snapshot(root)["quota_cpus"])

    def test_missing_unlimited_reset_or_partially_unreadable_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            self.assertEqual(record.group_snapshot(root), {})
            (root/"cpu.max").write_text("max 100000\n")
            (root/"cpu.stat").write_text("nr_periods 8\nnr_throttled 2\nthrottled_usec 300\n")
            before = record.group_snapshot(root)
            self.assertIsNone(before["quota_cpus"])
            self.assertEqual(record.group_usage(before, {}), {})
            (root/"cpu.stat").write_text("nr_periods 3\nnr_throttled unknown\nthrottled_usec 317\n")
            (root/"cpu.max").write_text("150000 0\n")
            (root/"memory.current").write_bytes(b"\xff")
            after = record.group_snapshot(root)
            self.assertNotIn("quota_cpus", after)
            self.assertEqual(record.group_usage(before, after),
                             {"version": 2, "quota_cpus": None, "throttled_ns_delta": 17000})
            (root/"cpu.max").write_text("150000 100000")
            self.assertEqual(record.group_snapshot(root)["quota_cpus"], 1.5)

    def test_cpu_count_respects_allowed_set(self):
        with patch.object(os, "sched_getaffinity", return_value={1, 3, 5}, create=True):
            self.assertEqual(record.available_cpus(), 3)
        with patch.object(os, "sched_getaffinity", side_effect=OSError(), create=True):
            self.assertEqual(record.available_cpus(), os.cpu_count())

    def test_samples_command_status_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake = root / "nvidia-smi"
            fake.write_text("#!/bin/sh\necho '0, 595.1, 1410, 1593, 120, 500, 37, 9000, 78'\n")
            fake.chmod(0o755)
            script = pathlib.Path(__file__).parents[1] / "scripts" / "record.py"
            command = [sys.executable, str(script), str(root / "run"), "--", sys.executable,
                       "-c", "import sys,time; print('marker'); time.sleep(0.2); sys.exit(13)"]
            env = dict(os.environ, PATH=str(root)+":"+os.environ["PATH"])
            result = subprocess.run(command, env=env, capture_output=True)
            self.assertEqual(result.returncode, 13)
            self.assertIn("marker", (root/"run"/"output.log").read_text())
            summary = json.loads((root/"run"/"run.json").read_text())
            self.assertEqual(summary["status"], 13)
            self.assertAlmostEqual(summary["mean_w"], 120.)
            self.assertGreater(summary["joules"], 20.)
            self.assertGreaterEqual(summary["samples"], 2)
            host = summary["host"]
            self.assertGreaterEqual(host["available_cpus"], 1)
            self.assertIsInstance(host["cgroup"], dict)
            usage = host["command_and_waited_children"]
            for key in ("user_s", "system_s", "minor_faults", "major_faults", "inblock", "oublock"):
                self.assertGreaterEqual(usage[key], 0)
            self.assertGreater(usage["largest_rss_bytes"], 0)
            self.assertNotEqual(subprocess.run(command, env=env, capture_output=True).returncode, 13)


if __name__ == "__main__":
    unittest.main()
