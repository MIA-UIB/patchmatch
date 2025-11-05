import unittest

import torch
from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.optests import opcheck

import patchmatch


class TestPatchMatch(TestCase):
    def sample_inputs(self, device, *, requires_grad=False):
        def make_tensor(*size):
            return torch.randn(size, device=device, requires_grad=requires_grad)

        return [
            [make_tensor(1, 4, 20, 20), make_tensor(1, 4, 20, 20), 3, 10],
            [make_tensor(2, 4, 20, 20), make_tensor(2, 4, 20, 20), 3, 10],
            [make_tensor(4, 4, 30, 30), make_tensor(4, 4, 30, 30), 7, 5],
        ]

    def _opcheck(self, device):
        # Use opcheck to check for incorrect usage of operator registration APIs
        samples = self.sample_inputs(device, requires_grad=True)
        for args in samples:
            opcheck(
                torch.ops.patchmatch.patch_match.default,
                args,
            )

    # def test_opcheck_cpu(self):
    #     self._opcheck("cpu")

    @unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
    def test_opcheck_cuda(self):
        self._opcheck("cuda")


if __name__ == "__main__":
    unittest.main()
