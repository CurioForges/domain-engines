"""Engine contract regression checks; no models, providers or media files required."""
from dataclasses import asdict
from tempfile import TemporaryDirectory
from pathlib import Path
import ast
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from domains.engines.control.catalog import discover, load_catalog
from domains.engines.base.c4_media import MediaCall
from domains.engines.handler_contracts import (
    ENGINE_INIT, ENGINE_RESULTS, FIXED, engine_contract, inference_fields, obj, ref,
)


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

    def test_plan_covers_every_registered_handler(self):
        root = Path(__file__).resolve().parents[1]
        plan = (root / "docs/plans/c4-file-contracts.md").read_text(encoding="utf-8")
        fixed = plan.split("## 固定注册清单")[1].split("## 动态注册清单")[0]
        dynamic = plan.split("## 动态注册清单")[1].split("## 调用方迁移登记")[0]
        for section, handlers in ((fixed, FIXED), (dynamic, discover(root))):
            rows = re.findall(r"^\| `(\w+)` \|", section, re.MULTILINE)
            self.assertCountEqual(rows, handlers)


class C4BoundaryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        async def get_object(virtual_path, owner="engines"):
            return {**ref(virtual_path, owner), "physical_path": f"resolved/{virtual_path}",
                    "size": 8, "file_type": "application/octet-stream"}
        self.sdk = SimpleNamespace(domain="engines", get_object=AsyncMock(side_effect=get_object))

    async def test_resolves_files_in_args_kwargs_and_nested_tools(self):
        shape = obj(inference_fields("IndexTTSEngine"))
        with MediaCall(self.sdk) as media:
            payload = {"args": ["plain text", ref("voice.wav")],
                       "kwargs": {"emotion_audio": ref("emotion.wav"),
                                  "output_path": ref("a.wav", "engines"), "lang": "zh"}}
            call = await media.input(payload, shape)
            self.assertEqual(call["args"], ["plain text", "resolved/voice.wav"])
            self.assertEqual(call["kwargs"]["emotion_audio"], "resolved/emotion.wav")
            self.assertEqual(media.targets[call["kwargs"]["output_path"]], ref("a.wav", "engines"))
            self.assertEqual(call["kwargs"]["lang"], "zh")
            init = await media.input({"warmup_video": ref("clip.mp4")}, ENGINE_INIT["RifeEngine"])
            self.assertEqual(init, {"warmup_video": "resolved/clip.mp4"})
            retime = FIXED["retime_video_batch"]["messages"][0]["data_schema"]["properties"]["kwargs"]
            segments = [{"source": ref("clip.mp4"), "output": ref("retimed.mp4", "engines"), "speed": 2}]
            prepared = (await media.input({"segments": segments}, retime))["segments"][0]
            self.assertEqual(prepared["source"], "resolved/clip.mp4")
            self.assertEqual(media.targets[prepared["output"]], segments[0]["output"])
            self.assertEqual(prepared["speed"], 2)

    async def test_output_and_bulk_are_archived_and_ordinary_urls_pass_through(self):
        with MediaCall(self.sdk) as media, patch("domains.engines.base.c4_media._archive") as archive:
            source = {"items": [{"image": "https://example.com/figure.png"}, {"image": ref("a.png")}]}
            call = await media.input({"args": [source]}, obj(inference_fields("CuratorEngine")))
            self.assertEqual(call["args"][0], source)
            self.assertEqual(await media.result(source, ENGINE_RESULTS["CuratorEngine"]), source)
            archive.assert_not_called()

            output = media.target(ref("results/tts.wav", "engines"))
            result = await media.result({"path": output}, ENGINE_RESULTS["IndexTTSEngine"])
            self.assertEqual(result["path"]["virtual_path"], "results/tts.wav")
            self.assertNotIn("physical_path", result["path"])
            archive.assert_called_once_with(output, "results/tts.wav")

            legacy = {"$engine_data": "numpy", "version": 1, "path": "legacy.npy"}
            with self.assertRaisesRegex(ValueError, "C4"):
                await media.input(legacy)
            bulk = {**ref("array.npy"), "$engine_data": "numpy", "version": 1}
            native = await media.input(bulk)
            self.assertEqual(native, {"$engine_data": "numpy", "version": 1,
                                      "path": "resolved/array.npy"})
            returned = await media.result(native, ENGINE_RESULTS["EmbeddingEngine"])
            self.assertEqual(returned["$engine_data"], "numpy")
            self.assertNotIn("path", returned)
            self.assertNotIn("physical_path", returned)


if __name__ == "__main__":
    unittest.main()
