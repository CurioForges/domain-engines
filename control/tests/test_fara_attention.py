import unittest
from types import SimpleNamespace


class FaraAttentionTest(unittest.TestCase):
    def test_original_gqa_values_and_masks_use_the_native_efficient_kernel(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('actual CUDA kernel test')
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from domains.engines.llm.fara.attention import register_attention
        implementation = register_attention()
        forward = ALL_ATTENTION_FUNCTIONS[implementation]
        torch.manual_seed(17)
        query = torch.randn(1,16,512,256,device='cuda',dtype=torch.float32)
        key = torch.randn(1,4,512,256,device='cuda',dtype=torch.float32)
        value = torch.randn_like(key)
        before = key.clone()
        module = SimpleNamespace(num_key_value_groups=4,is_causal=True)
        for masked in (False,True):
            with self.subTest(masked=masked):
                mask=torch.ones(512,512,device='cuda',dtype=torch.bool).tril()[None,None] if masked else None
                with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
                    expected=torch.nn.functional.scaled_dot_product_attention(query,key,value,
                        attn_mask=mask,is_causal=not masked,enable_gqa=True).transpose(1,2).contiguous()
                with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    actual,_=forward(module,query,key,value,mask)
                torch.testing.assert_close(actual,expected)
                self.assertTrue(torch.equal(key,before))
