"""Engine contract regression checks; no models, providers or media files required."""
from dataclasses import asdict
from tempfile import TemporaryDirectory
from pathlib import Path
import ast
import json
import unittest

from domains.engines.control.catalog import discover, load_catalog
from domains.engines.handler_contracts import FIXED, engine_contract


class HandlerContractsTest(unittest.TestCase):
    def test_every_source_and_packaged_engine_exports_the_same_host_contract(self):
        root = Path(__file__).resolve().parents[1]
        source = discover(root)
        self.assertTrue(source)
        with TemporaryDirectory() as folder:
            catalog = Path(folder) / "engine-catalog.json"
            catalog.write_text(json.dumps({"engines": [asdict(d) for d in source.values()]}),
                               encoding="utf-8")
            packaged = load_catalog(catalog)
        self.assertEqual(source.keys(), packaged.keys())
        for name, declaration in source.items():
            with self.subTest(handler=name):
                contract = engine_contract(declaration)
                self.assertEqual(contract, engine_contract(packaged[name]))
                self.assertTrue(contract["purpose"].strip())
                message = contract["messages"][0]
                self.assertEqual(message["message_type"], "Durable")
                operations = message["data_schema"]["properties"]["op"]["enum"]
                self.assertEqual("batch" in operations, not declaration.multi_stage)
                self.assertEqual(message["example"]["result"]["engine"], name)

    def test_fixed_routes_keep_their_names_and_settings_probe_is_ephemeral(self):
        expected = """
            FfmpegTool cancel catalog compress_videos concat_audio concat_videos configure_ingest
            consumer_ready detect_pauses extract_audio extract_audio_segment extract_video_slice
            fit_audio_duration image_tool ingest_video inspect language_name measure_loudness
            mix_stems mux_media normalize_video ping pipeline_registry_update prewarm probe_llm
            probe_media probe_source retime_video_batch score_audio_span split_support
            term_capabilities translate_terms voice_ref_metrics
        """.split()
        self.assertEqual(set(FIXED), set(expected))
        self.assertEqual([m["message_type"] for m in FIXED["probe_llm"]["messages"]], ["Ephemeral"])
        self.assertEqual(FIXED["translate_terms"]["messages"][0]["result_schema"]["type"], "object")
        tree = ast.parse((Path(__file__).resolve().parents[1] / "control" / "domain.py").read_text(encoding="utf-8"))
        registrations = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                         and isinstance(node.func, ast.Attribute) and node.func.attr == "handler"]
        self.assertTrue(registrations)
        self.assertTrue(all(len(node.args) == 2 for node in registrations))


if __name__ == "__main__":
    unittest.main()
