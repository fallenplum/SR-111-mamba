"""CPU-only algebra and interface checks. No fitted models or measured data."""
import numpy as np
import torch
from protocol import objective
from metrics import dense_from_queries, score
from model import SelfReferenceFlow, dense_ssd, serial_ssd_reference
from views import fit_scalers, reference_scale, construct_views


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    torch.manual_seed(2024)
    rng = np.random.default_rng(2024)
    x = rng.normal(size=(2, 100, 2, 150, 3)).astype('float32')
    mask = rng.uniform(size=x.shape[:-1]) > .1
    mask[:, 4] = False
    mask[1, :20, 0] = False
    assert reference_scale(x[1], mask[1])['phase'] == 1
    scales = fit_scalers(zip(x, mask))
    empty = mask.copy()
    empty[:, :20] = False
    r, n, info = construct_views(x, empty, *scales)
    assert all(not a['valid'] for a in info) and np.array_equal(r, n)
    for arm in ('SR-111', 'SR-000', 'NORM', 'FUSE'):
        net = SelfReferenceFlow(arm).eval()
        assert sum(p.numel() for p in net.parameters()) == (108781 if arm == 'FUSE' else 100525)
        net.capture_selection = True
        pred = net.forward_physical(x, mask, *scales)
        kernel = net.selection_details['kernel']
        assert pred['queries'].shape == (2, 128)
        fixed = net.forward_physical(x, mask, *scales, query_records=[100])
        torch.testing.assert_close(fixed['queries'][:, 0], pred['anchor'])
        for alpha in (.5, 2.):
            scaled = x.copy()
            scaled[..., 1:] *= alpha
            net.forward_physical(scaled, mask, *scales)
            if arm in ('SR-111', 'NORM'):
                torch.testing.assert_close(net.selection_details['kernel'], kernel, rtol=0, atol=0)
        if arm == 'SR-111':
            r, n, _ = construct_views(x, mask, *scales)
            batch = (torch.from_numpy(r), torch.from_numpy(n), torch.from_numpy(mask),
                     torch.zeros(2, 5000), torch.ones(2, 5000, dtype=torch.bool))
            assert torch.isfinite(objective(net, batch, 0))
            p = dense_from_queries(pred['queries'].numpy())
            m = np.ones_like(p, dtype=bool)
            result, _ = score(p, p, m, ['a', 'b'])
            assert result['full']['MAPE'] == 0
    args = [torch.randn(*s, dtype=torch.float64) for s in
            [(2, 15, 4, 16), (2, 15, 4), (4,), (2, 15, 4), (2, 15, 4), (4,)]]
    args[1] = args[1].abs()
    args[2] = -args[2].abs()
    torch.testing.assert_close(dense_ssd(*args), serial_ssd_reference(*args))
    print("Passed CPU checks for scaling, masks, parameter counts, anchor, metrics and recurrence.")


if __name__ == '__main__':
    check()
