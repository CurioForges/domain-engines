import json
import unittest
from unittest.mock import patch

from domains.engines.llm.ui_venus.engine import (
    UIVenusEngine, messages_for, parse_prediction, system_prompt,
)


class UIVenusActionsTest(unittest.TestCase):
    def test_native_browser_actions_preserve_their_execution_parameters(self):
        cases = [
            ("Click(point=(250, 750))", 'click', {'start_box': '[0.25, 0.75, 0.25, 0.75]', 'count': 1}),
            ("DoubleClick(point=(500, 500))", 'click', {'count': 2}),
            ("Hover(point=(400, 300))", 'mouse_move', {}),
            ("Drag(start=(100, 200), end=(300, 400))", 'drag', {'end_box': '[0.3, 0.4, 0.3, 0.4]'}),
            ("Scroll(point=(200, 800), direction='down')", 'wheel', {'dy': 2 / 3}),
            ("Type(content='TITLE\\nINTRO')", 'type', {'content': 'TITLE\nINTRO'}),
            ("Hotkey(keys=('ctrl', 'a'))", 'hotkey', {'key': 'ctrl a'}),
            ("PressEnter()", 'hotkey', {'key': 'Enter'}),
            ("PressHome()", 'hotkey', {'key': 'Home'}),
            ("PressBack()", 'history_back', {}),
            ("Launch(url='https://example.org')", 'visit_url', {'url': 'https://example.org'}),
            ("Wait()", 'wait', {'ms': 3000}),
            ("TakeNote(content='简介已填写')", 'pause_and_memorize_fact', {'fact': '简介已填写'}),
            ("CallUser(content='需要登录')", 'ask_user_question', {'question': '需要登录'}),
            ("Finished(content='本组完成')", 'finished', {'content': '本组完成'}),
            ("GetUrl()", 'get_url', {}),
            ("LongPress(point=(500, 500), duration=2)", 'long_press', {'duration': 2}),
            ("SelectOption(index=3)", 'select_option', {'index': 3}),
        ]
        for native, kind, inputs in cases:
            with self.subTest(native=native):
                prediction = '<think>定位控件</think><action>' + native + '</action>'
                calls, actions = parse_prediction(prediction)
                self.assertEqual(len(calls), 1)
                self.assertEqual(actions[0]['action_type'], kind)
                self.assertEqual(actions[0]['thought'], '定位控件')
                for key, value in inputs.items():
                    self.assertEqual(actions[0]['action_inputs'][key], value)
                self.assertEqual(actions[0]['text'], prediction)

    def test_all_frames_tasks_receipts_and_native_outputs_survive_history(self):
        history = [{'instruction': f'任务{i}', 'screenshot_base64': f'image{i}',
                    'prediction': f'<action>Type(content="数据{i}")</action>',
                    'execution_feedback': f'实际执行{i}'} for i in range(7)]
        with patch('domains.engines.llm.ui_venus.engine.read_screenshot', side_effect=lambda item: item['screenshot_base64']):
            messages = messages_for('当前阶段', {'screenshot_base64': 'current'}, history)
        users = [message for message in messages if message['role'] == 'user']
        self.assertEqual(len(users), 8)
        self.assertEqual([message['content'] for message in messages if message['role'] == 'assistant'],
                         [item['prediction'] for item in history])
        for i in range(7):
            self.assertIn(f'任务{i}', users[i]['content'][-1]['text'])
            self.assertIn(f'实际执行{i}', users[i + 1]['content'][0]['text'])
        self.assertIn('当前阶段', messages[0]['content'])
        self.assertIn('<action>', system_prompt('填写信息'))
        self.assertEqual(UIVenusEngine.ENV, 'fara')

    def test_reasoning_opened_by_the_native_chat_template_is_not_lost(self):
        _, actions = parse_prediction('点击【封面1】的上传入口</think><action>Click(point=(5, 6))</action>')
        self.assertEqual(actions[0]['thought'], '点击【封面1】的上传入口')

    def test_injected_system_text_replaces_per_step_instruction_in_the_system(self):
        with patch('domains.engines.llm.ui_venus.engine.read_screenshot', side_effect=lambda item: item['screenshot_base64']):
            legacy = messages_for('每步指令', {'screenshot_base64': 's0'}, [])
            injected = messages_for('每步指令', {'screenshot_base64': 's0'}, [], system='稳定任务文本')
        self.assertIn('每步指令', legacy[0]['content'])
        self.assertNotIn('每步指令', injected[0]['content'])
        self.assertIn('稳定任务文本', injected[0]['content'])
        # 每步指令仍然只出现在 user 轮次里
        self.assertIn('每步指令', injected[1]['content'][-1]['text'])

    def test_composed_system_is_byte_identical_to_the_legacy_prompt(self):
        from datetime import date
        from domains.engines.llm.ui_venus.protocol import PROMPT, compose_system
        task = '任务 A\n第二行'
        self.assertEqual(compose_system(task), PROMPT.format(current_date=date.today().isoformat(), task=task))
