# Owner(s): ["module: sdpa"]

import functools
import os
import re
import subprocess
import sys
import textwrap
import unittest

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.testing._internal.common_cuda import (
    IS_SM90,
    PLATFORM_SUPPORTS_CUDNN_ATTENTION,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    largeTensorTest,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    parametrize,
    run_tests,
    TestCase,
)


def _child_env(**overrides):
    env = dict(os.environ, **overrides)
    for key in ("CI", "TEST_SHOWLOCALS", "DISABLED_TESTS_FILE"):
        env.pop(key, None)
    return env


RAGGED_TESTS_SUPPORTED = (
    PLATFORM_SUPPORTS_CUDNN_ATTENTION
    and IS_SM90
    and torch.backends.cudnn.version() >= 92500
)
RAGGED_TESTS_SKIP_REASON = (
    "cuDNN SDPA ragged plan coverage requires SM90 and cuDNN 9.25+"
)


def force_ragged_in_subprocess(fn):
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        if os.environ.get("PYTORCH_CUDNN_SDPA_TEST_CHILD") == "1":
            return fn(self, *args, **kwargs)
        env = _child_env(
            TORCH_CUDNN_SDPA_AVOID_RECOMPILE="1",
            PYTORCH_CUDNN_SDPA_TEST_CHILD="1",
        )
        result = subprocess.run(
            [
                sys.executable,
                __file__,
                f"{type(self).__name__}.{self._testMethodName}",
                "-v",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        stderr = self._remove_ansi_escape(result.stderr)
        if re.search(r"^OK \(skipped=1\)$", stderr, re.MULTILINE):
            self.skipTest(stderr.strip())

    return wrapped


@unittest.skipUnless(PLATFORM_SUPPORTS_CUDNN_ATTENTION, "cuDNN attention required")
class TestCudnnSDPA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def check_decode_support(self, device):
        with torch.cuda.device(device):
            if torch._C._is_cudnn_attention_decode_disabled():
                self.skipTest(
                    "cuDNN decode is disabled on this Blackwell/runtime combination"
                )

    @dtypes(torch.float16, torch.bfloat16)
    @parametrize("training", [False, True])
    @parametrize("gqa", [False, True])
    @parametrize("sq", [1, 129])
    @force_ragged_in_subprocess
    def test_packed_forward_backward(self, device, dtype, training, gqa, sq):
        major, _ = torch.cuda.get_device_capability(device)
        cudnn_version = torch.backends.cudnn.version()
        dense_training = training and major in (8, 12)
        if cudnn_version < 91801:
            self.skipTest("packed cuDNN SDPA coverage requires cuDNN 9.18.1+")
        if training and not dense_training and not RAGGED_TESTS_SUPPORTED:
            self.skipTest(RAGGED_TESTS_SKIP_REASON)
        if sq == 1:
            self.check_decode_support(device)

        torch.manual_seed(1234)
        forward_tol = 0.025 if dtype == torch.bfloat16 else 0.005
        backward_tol = 0.04 if dtype == torch.bfloat16 else 0.01
        hk = 2 if gqa else 4
        decode = gqa and sq == 1 and not training
        lengths = ((1, 300), (1, 301)) if decode else ((sq, 257), (sq, 258))
        value_dims = (64, 128) if decode else (64,) if dense_training else (128,)
        for value_dim in value_dims:
            for actual_sq, sk in lengths:
                tensors = [
                    torch.randn(2, s, h, d, device=device, dtype=dtype)
                    .transpose(1, 2)
                    .requires_grad_(training)
                    for s, h, d in (
                        (actual_sq, 4, 64),
                        (sk, hk, 64),
                        (sk, hk, value_dim),
                    )
                ]
                refs = [
                    t.detach().float().cpu().requires_grad_(training) for t in tensors
                ]
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    actual = F.scaled_dot_product_attention(*tensors, enable_gqa=gqa)
                expected = F.scaled_dot_product_attention(*refs, enable_gqa=gqa)
                self.assertEqual(
                    actual.float().cpu(), expected, atol=forward_tol, rtol=forward_tol
                )
                if training:
                    grad = torch.randn_like(actual)
                    actual.backward(grad)
                    expected.backward(grad.float().cpu())
                    for tensor, ref in zip(tensors, refs):
                        self.assertEqual(
                            tensor.grad.float().cpu(),
                            ref.grad,
                            atol=backward_tol,
                            rtol=backward_tol,
                        )

    @force_ragged_in_subprocess
    def test_dropout_uses_dense_contract(self, device):
        if 91100 < torch.backends.cudnn.version() < 91400:
            self.skipTest("cuDNN SDPA dropout requires cuDNN <= 9.11.0 or >= 9.14.0")
        q, k, v = [
            torch.randn(2, length, 4, 64, device=device, dtype=torch.float16)
            .transpose(1, 2)
            .requires_grad_()
            for length in (129, 257, 257)
        ]
        op = torch.ops.aten._scaled_dot_product_cudnn_attention.default
        args = (q, k, v, None, True, 0.125, False, False)
        torch.manual_seed(123)
        actual = op(*args)
        torch.manual_seed(123)
        repeated = op(*args)
        self.assertEqual(actual[0], repeated[0], atol=0, rtol=0)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        self.assertEqual(actual[1].stride(), fake[1].stride())
        actual[0].sum().backward()
        for tensor in (q, k, v):
            self.assertTrue(torch.isfinite(tensor.grad).all().item())

    def test_failed_build_does_not_poison_cache(self, device):
        code = textwrap.dedent("""
            import sys
            import torch
            q = torch.randn(2, 3, 16, 64, device=sys.argv[1], dtype=torch.float16)
            k = torch.randn(2, 2, 32, 64, device=sys.argv[1], dtype=torch.float16)
            for _ in range(2):
                try:
                    torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, k, None, True)
                except RuntimeError:
                    continue
                raise AssertionError('Invalid GQA head ratio unexpectedly accepted')
        """)
        stderr = self.run_dense_cache_test(code, device)
        self.assertIn("size=0 hits=0 misses=2", stderr)

    def check_dense_cache_support(self, device):
        if (
            torch.cuda.get_device_capability(device) == (10, 7)
            and torch.backends.cudnn.version() < 92500
        ):
            self.skipTest("cuDNN SDPA on SM 10.7 requires cuDNN 9.25+")

    def run_dense_cache_test(self, code, device):
        env = _child_env(
            TORCH_CUDNN_SDPA_CACHE_DEBUG="1",
            TORCH_CUDNN_SDPA_AVOID_RECOMPILE="0",
        )
        result = subprocess.run(
            [sys.executable, "-Walways", "-c", code, device],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stderr

    def test_dense_cache_singleton_batch_stride(self, device):
        self.check_dense_cache_support(device)
        code = textwrap.dedent("""
            import sys
            import torch
            import torch.nn.functional as F
            from torch.nn.attention import sdpa_kernel, SDPBackend

            torch.manual_seed(0)
            packed = torch.randn(1, 128, 3, 4, 64, device=sys.argv[1], dtype=torch.float16)
            qkv = packed.permute(2, 0, 3, 1, 4).unbind(0)
            grad = torch.randn_like(qkv[0])

            def run(inputs):
                inputs = [x.detach().requires_grad_() for x in inputs]
                out = F.scaled_dot_product_attention(*inputs)
                dout = torch.empty_like(out).copy_(grad)
                return (out, *torch.autograd.grad(out, inputs, dout))

            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                # The contiguous case also propagates the batch stride to O and dO.
                for layout in (qkv, [x.contiguous() for x in qkv]):
                    expected = run(layout)
                    for stride in (layout[0].stride(0) + 1024, 0):
                        views = [x.as_strided(x.shape, (stride, *x.stride()[1:])) for x in layout]
                        torch.testing.assert_close(run(views), expected, atol=0.01, rtol=0.01)

                # With two batches, changing only K's batch stride needs a new plan.
                k = packed.new_empty((3, 4, 128, 64)).normal_()
                q, v = k[:2].clone(), k[:2].clone()
                run((q, k[:2], v))
                run((q, k[::2], v))
        """)
        stderr = self.run_dense_cache_test(code, device)
        for direction in ("forward", "backward"):
            self.assertIn(f"hits=2 misses=1 direction={direction} mode=dense", stderr)
            # Changing the head and sequence strides needs a distinct plan.
            self.assertIn(f"hits=2 misses=2 direction={direction} mode=dense", stderr)
            self.assertIn(f"hits=4 misses=2 direction={direction} mode=dense", stderr)
            self.assertIn(f"hits=4 misses=4 direction={direction} mode=dense", stderr)

    @largeTensorTest("9GB")
    def test_dense_cache_bias_stride_64bit(self, device):
        self.check_dense_cache_support(device)
        q = torch.zeros(1, 2, 128, 64, device=device, dtype=torch.float16)
        v = torch.zeros_like(q)
        v[:, :, 64:] = 1
        # Only the head stride differs from the contiguous mask, by 2**32.
        head = 128 * 128
        storage = q.new_zeros((2**32 + 2 * head,))
        mask = storage.as_strided((1, 2, 128, 128), (2 * head, 2**32 + head, 128, 1))
        mask[:, 1, :, 64:] = -torch.inf
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            expected = F.scaled_dot_product_attention(q, q, v, mask.contiguous())
            actual = F.scaled_dot_product_attention(q, q, v, mask)
        self.assertEqual(actual, expected)

    @parametrize("broadcast", ["key", "value"])
    def test_dense_cache_broadcast_grad_layout(self, device, broadcast):
        self.check_dense_cache_support(device)
        q = torch.randn(1, 4, 128, 64, device=device, dtype=torch.float16)
        other, grad = torch.randn_like(q), torch.randn_like(q)
        base = torch.randn_like(q[0, 0], requires_grad=True)

        def backward(view):
            x = view.expand_as(q)
            k, v = (x, other) if broadcast == "key" else (other, x)
            out = F.scaled_dot_product_attention(q, k, v)
            return torch.autograd.grad(out, base, grad)[0]

        # Both views broadcast over heads. Their batch strides differ, so
        # empty_like can allocate different head and sequence strides for dK/dV.
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            expected = backward(base[None, None])
            actual = backward(base[:, None, :].transpose(0, 1).unsqueeze(1))
        self.assertEqual(actual, expected, atol=0.01, rtol=0.01)


instantiate_device_type_tests(TestCudnnSDPA, globals(), only_for="cuda")

if __name__ == "__main__":
    run_tests()
