"""Locked parser, complete message history and tiny CPU model regressions; no GPU/checkpoint loading."""
import ast
import inspect
import unittest
from domains.engines.llm.ui_tars.engine import parse_prediction, UITarsEngine
from domains.engines.llm.ui_tars.language import UITarsLanguageEngine
from domains.engines.llm.ui_tars.vision import UITarsVisionEngine


class UITarsActionsTest(unittest.TestCase):
    def test_multiple_action_blocks_keep_order(self):
        for separator in ('\n\n', '\n\nAction: '):
            prediction = 'Action: ' + separator.join([
                "click(start_box='(100,100)')", "type(content='@first')",
                "click(start_box='(500,100)')", "type(content='@second')",
            ])
            result = parse_prediction(prediction, 1440, 1000)
            self.assertEqual([item['action_type'] for item in result], ['click', 'type', 'click', 'type'])
            self.assertEqual([item['action_inputs']['content'] for item in result if item['action_type'] == 'type'], ['@first', '@second'])

    def test_bad_later_block_does_not_hide_earlier_actions(self):
        with self.assertRaises((ValueError, AssertionError)):
            parse_prediction("Action: click(start_box='(100,100)')\n\nAction: arbitrary(code='bad')", 1440, 1000)

    def test_actions_with_single_whitespace_separator_keep_order(self):
        for separator in ('\n', ' ', '\n\n'):
            with self.subTest(separator=separator):
                prediction = 'Action: ' + separator.join([
                    "click(start_box='(100,100)')",
                    r"type(content='A (test) \'quoted\' value')",
                    "type(content='second')",
                ])
                result = parse_prediction(prediction, 1440, 1000)
                self.assertEqual([a['action_type'] for a in result], ['click', 'type', 'type'])
                self.assertEqual(result[1]['action_inputs']['content'], "A (test) 'quoted' value")
                self.assertEqual(result[2]['action_inputs']['content'], 'second')

    def test_full_history_preserves_every_instruction_image_action_and_receipt(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        from domains.engines.llm.ui_tars import engine as module

        captured = []
        class Captured(Exception):
            pass
        def capture(messages, **kwargs):
            captured.extend(messages)
            raise Captured()
        engine = object.__new__(UITarsEngine)
        engine.processor = SimpleNamespace(apply_chat_template=capture)
        history = [{"screenshot_base64": "image", "instruction": f"目标{i}",
                    "prediction": f"Thought: 第{i}轮\nAction: wait()",
                    "execution_feedback": f"第{i}轮实际回执"} for i in range(7)]
        with patch.object(module, "read_screenshot", return_value=Image.new("RGB", (10, 10))):
            with self.assertRaises(Captured):
                engine._infer_impl("当前目标", screenshot_base64="image", history=history)
        users = [m for m in captured if m["role"] == "user"]
        images = [part for message in users for part in message["content"]
                  if part.get("type") == "image"]
        self.assertEqual(len(images), 8)
        self.assertEqual(len(users), 8)
        self.assertEqual(len([m for m in captured if m["role"] == "assistant"]), 7)
        self.assertEqual([m["role"] for m in captured], ["user", "assistant"] * 7 + ["user"])
        self.assertTrue(captured[0]["content"][0]["text"].endswith('当前目标'))
        texts = [part["text"] for message in users for part in message["content"]
                 if part.get("type") == "text"]
        for i in range(7):
            self.assertIn(f"目标{i}", texts)
            self.assertIn(f"第{i}轮实际回执", texts)
            self.assertEqual(users[i]["content"][-1]["type"], "image")
            self.assertEqual(users[i + 1]["content"][0]["text"], f"第{i}轮实际回执")
        self.assertEqual(texts[-1], "当前目标")

    def test_language_budget_has_one_owner(self):
        self.assertNotIn('max_new_tokens', inspect.signature(UITarsEngine._infer_impl).parameters)
        inspect.signature(UITarsLanguageEngine._infer_impl).bind(None, features=None, inputs={})
        tree = ast.parse(inspect.getsource(inspect.getmodule(UITarsEngine)))
        language_call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                             and isinstance(node.func, ast.Attribute) and node.func.attr == 'infer'
                             and isinstance(node.func.value, ast.Name) and node.func.value.id == 'language')
        inspect.signature(UITarsLanguageEngine._infer_impl).bind(None, **{kw.arg: None for kw in language_call.keywords})

    def test_vision_encodes_each_image_and_preserves_all_feature_rows(self):
        import torch
        from types import SimpleNamespace
        calls = []
        class Encoder:
            dtype = torch.float32
            def __call__(self, pixels, grid_thw):
                calls.append((pixels.clone(), grid_thw.clone()))
                return pixels[:, :1]
        pixels = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        grids = torch.tensor([[1, 2, 2], [1, 1, 2]])
        result = UITarsVisionEngine._infer_impl(SimpleNamespace(model=Encoder(), device='cpu'), pixels, grids)
        self.assertEqual([p.shape[0] for p, _ in calls], [4, 2])
        self.assertTrue(torch.equal(calls[0][1], grids[:1]))
        self.assertTrue(torch.equal(calls[1][1], grids[1:]))
        self.assertTrue(torch.equal(result, pixels[:, :1]))

    def test_last_position_projection_preserves_greedy_generation(self):
        import torch
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from domains.engines.llm.ui_tars.language import language_model_class
        config = Qwen2_5_VLConfig(
            vision_start_token_id=29, image_token_id=30, video_token_id=28,
            text_config=dict(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=128,
                             rope_scaling={'type': 'mrope', 'mrope_section': [1, 1, 2]}),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                               out_hidden_size=32, fullatt_block_indexes=[0], patch_size=2,
                               temporal_patch_size=1, spatial_merge_size=1, window_size=4))
        torch.manual_seed(7)
        reference = Qwen2_5_VLForConditionalGeneration(config).eval()
        stage = language_model_class(torch.float32)(config).eval()
        loaded = stage.load_state_dict({key: value for key, value in reference.state_dict().items()
                                        if not key.startswith('model.visual.')}, strict=False)
        self.assertEqual(loaded.missing_keys, [])
        self.assertEqual(loaded.unexpected_keys, [])
        tokens = torch.tensor([[1, 3, 8, 2, 5]])
        with torch.inference_mode():
            expected = reference(tokens).logits[:, -1:, :]
            actual = stage(tokens).logits
            torch.testing.assert_close(actual, expected)
            self.assertEqual(tuple(actual.shape), (1, 1, 32))
            options = dict(max_new_tokens=4, do_sample=False, pad_token_id=0, eos_token_id=31)
            self.assertTrue(torch.equal(reference.generate(tokens, **options),
                                        stage.generate(tokens, **options)))


if __name__ == '__main__':
    unittest.main()
