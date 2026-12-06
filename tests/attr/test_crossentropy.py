import math
from types import SimpleNamespace

import pytest
import torch

from inseq.attr.step_functions import crossentropy_fn


@pytest.mark.parametrize("target_ids", [torch.tensor(2), torch.tensor([2]), torch.tensor([[2]])])
def test_crossentropy_batch_size_one(target_ids):
    # In the attribution loop target_ids are squeezed, so they are 0-dim tensors when batch_size == 1.
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    model = SimpleNamespace(output2logits=lambda output: output)
    args = SimpleNamespace(attribution_model=model, forward_output=logits, target_ids=target_ids)
    expected = -(3.0 - math.log(sum(math.exp(x) for x in (1.0, 2.0, 3.0))))
    out = crossentropy_fn(args)
    assert out.shape == (1,)
    torch.testing.assert_close(out, torch.tensor([expected]))
