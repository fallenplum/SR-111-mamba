"""Minimal fit loop for already prepared, source-only folds. No automatic runs."""
import torch
from model import SelfReferenceFlow


def objective(model, batch, step):
    """R, N, point mask, 5000 encoded targets, 5000 supported-label flags."""
    r, n, mask, y, valid = batch
    ix = model.query_records - 1
    def mse(pred, ref, ok):
        return (pred[ok] - ref[ok]).square().sum() / ok.sum().clamp_min(1)

    def loss_at(k):
        pred = model(r, mask, reference=n, cutoff=k)
        return (mse(pred['queries'], y[:, ix], valid[:, ix]) +
                mse(pred['anchor'], y[:, k-1], valid[:, k-1]))
    return loss_at(100) + 0.25 * loss_at((40, 60, 80)[step % 3])


def fit_fold(batches, validation_mape, seed, arm="SR-111", device="cpu"):
    """Reference loop for an iterator of full effective batches, on the chosen device.

    validation_mape(model) returns native, point-weighted MAPE on source validation.
    Only callers with independently prepared splits should invoke this function.
    """
    torch.manual_seed(seed)
    net = SelfReferenceFlow(arm).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
    best, state, stale = float("inf"), None, 0
    batches = iter(batches)
    for step in range(4000):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss = objective(net, next(batches), step)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 100:
            continue
        net.eval()
        with torch.no_grad():
            score = float(validation_mape(net))
        if score < best:
            best, stale = score, 0
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif step + 1 > 1500:
            stale += 1
        if step + 1 >= 2500 and stale >= 10:
            break
    if state is None:
        raise ValueError("No finite validation checkpoint")
    net.load_state_dict(state)
    return net.eval()
