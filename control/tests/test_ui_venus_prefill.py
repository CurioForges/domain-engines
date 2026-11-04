import unittest


class UIVenusPrefillTest(unittest.TestCase):
    def test_cuda_outputs_and_recurrent_state_match_the_native_full_prompt(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('actual CUDA numerical comparison')
        from domains.engines.llm.ui_venus.linear_prefill import native_delta_rule, streaming_delta_rule
        torch.manual_seed(41)
        for dtype in (torch.float32, torch.bfloat16):
            for initial in (False, True):
                with self.subTest(dtype=dtype, initial=initial), torch.inference_mode():
                    shape = (1, 1157, 4, 64)
                    q, k, v = [torch.randn(shape, device='cuda', dtype=dtype) * .05 for _ in range(3)]
                    g = -torch.rand(shape[:-1], device='cuda', dtype=dtype) * .05
                    beta = torch.rand(shape[:-1], device='cuda', dtype=dtype)
                    state = torch.randn(1, 4, 64, 64, device='cuda') * .01 if initial else None
                    kwargs = dict(initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
                    expected, expected_state = native_delta_rule(q, k, v, g, beta, **kwargs)
                    actual, actual_state = streaming_delta_rule(q, k, v, g, beta, **kwargs)
                    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
                    torch.testing.assert_close(actual_state, expected_state, rtol=2e-4, atol=2e-4)
                    _, omitted = streaming_delta_rule(q, k, v, g, beta, output_final_state=False)
                    self.assertIsNone(omitted)

    def test_cuda_temporary_memory_is_lower_than_full_prompt_evaluation(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('actual CUDA memory comparison')
        from domains.engines.llm.ui_venus.linear_prefill import native_delta_rule, streaming_delta_rule
        with torch.inference_mode():
            shape = (1, 8193, 8, 64)
            q, k, v = [torch.randn(shape, device='cuda', dtype=torch.bfloat16) * .05 for _ in range(3)]
            g = -torch.rand(shape[:-1], device='cuda', dtype=torch.bfloat16) * .05
            beta = torch.rand(shape[:-1], device='cuda', dtype=torch.bfloat16)
            peaks = []
            for fn in (native_delta_rule, streaming_delta_rule):
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                baseline = torch.cuda.memory_allocated()
                output, state = fn(q, k, v, g, beta, output_final_state=True)
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - baseline)
                del output, state
            self.assertLess(peaks[1], peaks[0])
            print('CUDA delta-rule peak bytes: native=%d streaming=%d' % tuple(peaks))
