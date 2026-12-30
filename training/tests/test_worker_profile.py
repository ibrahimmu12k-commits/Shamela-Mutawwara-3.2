"""Exercise deep self-check's fallback reporting without starting a GPU server."""
import io
import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

WORKER = Path(__file__).resolve().parents[2] / "ext_runtime/src/shamela_ocr_worker.py"


class WorkerProfile(unittest.TestCase):
    def test_reports_started_profile_after_fallback(self):
        modules = {name: MagicMock() for name in (
            "manuscript_detector", "ocr_arbitrate", "ocr_tuning", "pdfengine",
            "qalam_bridge", "turath", "vlm_local")}
        for module in modules.values():
            module.__file__ = str(WORKER)
        vlm = modules["vlm_local"]
        vlm.vlm_hardware_status.return_value = dict(available=True, model_name="Nuqta-4B",
                                                     backend="vulkan_gpu")
        manager = vlm.get_manager.return_value
        manager._ensure_started.return_value = dict(model_name="Nuqta-0.8B", backend="cpu", ngl=0)
        manager._health_ok.return_value = True
        modules["ocr_tuning"].cpu_only.return_value = False
        with (patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path[:]),
              patch.object(sys, "stdout", io.StringIO()), patch.dict(os.environ),
              patch("importlib.util.find_spec", return_value=None)):
            worker = runpy.run_path(str(WORKER))
            check = worker["cmd_self_check"]
            reports = []
            check.__globals__["emit"] = reports.append
            check(deep_vlm=True, mode="vlm_max")
        self.assertEqual(reports[0]["selected_vlm_profile"]["model_name"], "Nuqta-0.8B")
        self.assertEqual(reports[0]["hardware"]["accelerator"], "CPU")
        vlm.shutdown_vlm_server.assert_called_once()
