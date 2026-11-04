import json
import unittest
from unittest.mock import patch
from domains.engines.llm.fara.engine import parse_prediction, messages_for, system_prompt


class FaraActionsTest(unittest.TestCase):
    def test_native_coordinate_and_click_count_follow_official_display_space(self):
        prediction = '<tool_call>\n'+json.dumps({'name':'computer_use', 'arguments':
            {'action':'triple_click', 'coordinate':[500,250]}})+'\n</tool_call>'
        calls, actions = parse_prediction(prediction)
        self.assertEqual(calls[0]['arguments']['coordinate'], [500,250])
        self.assertEqual(json.loads(actions[0]['action_inputs']['start_box']), [.5,.25,.5,.25])
        self.assertEqual(actions[0]['action_inputs']['count'], 3)

    def test_native_text_remains_a_data_reference_and_scroll_uses_official_sign(self):
        calls = [{'name':'computer_use','arguments':{'action':'type','text':'【简介】'}},
                 {'name':'computer_use','arguments':{'action':'scroll','pixels':-500}}]
        _, actions = parse_prediction('\n'.join('<tool_call>'+json.dumps(c)+'</tool_call>' for c in calls))
        self.assertEqual(actions[0]['action_inputs']['content'], '【简介】')
        self.assertEqual(actions[1]['action_inputs']['dy'], .5)

    def test_every_frame_native_call_and_receipt_survives_history(self):
        history = [{'instruction':f'目标{i}','screenshot_base64':'image','prediction':f'native{i}',
                    'execution_feedback':f'实际执行{i}'} for i in range(7)]
        with patch('domains.engines.llm.fara.engine.read_screenshot', side_effect=lambda item:item['screenshot_base64']):
            messages = messages_for('当前目标', {'screenshot_base64':'current'}, history)
        users = [m for m in messages if m['role']=='user']
        self.assertEqual(len(users), 8)
        self.assertEqual([m['content'] for m in messages if m['role']=='assistant'], [f'native{i}' for i in range(7)])
        for i in range(7):
            self.assertIn(f'目标{i}', users[i]['content'][-1]['text'])
            self.assertIn(f'实际执行{i}', users[i+1]['content'][0]['text'])
        self.assertIn('当前目标', users[-1]['content'][-1]['text'])
        self.assertIn('computer_use', system_prompt())

    def test_no_tool_call_is_an_explicit_contract_failure(self):
        with self.assertRaises(ValueError):
            parse_prediction('Only a prose answer')
