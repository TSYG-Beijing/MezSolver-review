"""Fast CPU check on synthetic fields. No user data, existing weights or fitting."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

if __package__:
    from .data_geo import read_json
    from .loss_geo import metrics, objective, sample, setup
    from .model_geo import (GRAPH_SHA, MESH_SHA, ROOT, VERSION, GeometryCorrector, digest,
                            load_best, predict)
    from .train_geo import check_replay, score, summarize, write_best
else:
    from data_geo import read_json
    from loss_geo import metrics, objective, sample, setup
    from model_geo import (GRAPH_SHA, MESH_SHA, ROOT, VERSION, GeometryCorrector, digest,
                           load_best, predict)
    from train_geo import check_replay, score, summarize, write_best


def main():
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    cfg = read_json(ROOT / "config_geo.json")
    cfg["samples"] = {k: 128 for k in cfg["samples"]}
    x = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [2., -2., 0.]]).repeat(4, 1)
    quad = torch.arange(16, dtype=torch.int32).view(4, 4)
    shared = torch.cat([quad, -torch.ones(4, 1, dtype=torch.int32)], dim=1)
    ix = torch.arange(4, dtype=torch.uint8)
    wall = torch.arange(16) == 15
    static = torch.zeros(16, 16)
    static[::4, 9] = 1.
    cols = torch.stack([quad.roll(i, 1).flatten() for i in [1, 2, 3]], 1)
    mesh = setup(dict(x=x, quad=quad, edges=quad[:, :2], shared=shared, static=static,
                      internal=torch.ones(4, dtype=torch.bool), eg=ix, fg=ix, sg=ix,
                      group=ix.repeat_interleave(4), wall=wall, live=~wall, cols=cols,
                      weight=torch.ones_like(cols, dtype=torch.float32) / 3.))
    # The protected vertex participates only in this toy graph's identity check.
    net = GeometryCorrector(cfg["width"])
    u = torch.randn(30, 16, 3)
    y = torch.randn_like(u) * .02
    valid = torch.ones(16, dtype=torch.bool)
    ids = sample(mesh, cfg, torch.Generator().manual_seed(111))
    assert torch.equal(predict(net, mesh, u, 50), u)
    zero, _ = objective(mesh, y[0], y[0], valid, ids, cfg)
    assert zero.item() == 0.
    noisy = y[0].clone()
    noisy[::4] += 1.
    noisy.requires_grad_()
    _, terms = objective(mesh, noisy, y[0], valid, ids, cfg)
    for term in terms:
        grad, = torch.autograd.grad(term, noisy, retain_graph=True)
        assert term.item() > 0 and grad.norm() > 0 and torch.isfinite(grad).all()
    masked, _ = objective(mesh, noisy, y[0], torch.arange(16) % 4 != 0, ids, cfg)
    assert masked.item() == 0.
    res = net(mesh, u[1], u[0], torch.tensor(2. / 30), torch.tensor(0.))
    loss, _ = objective(mesh, res, y[1], valid, ids, cfg)
    loss.backward()
    assert net.out.weight.grad.norm() > 0
    s = summarize(metrics(mesh, u[0], y[0], valid))
    assert abs(score(s, s) - 1.) < 1.e-12
    full = dict(s, by_case={"synthetic": s})
    assert check_replay(full, full) == 0.
    with torch.no_grad():
        net.out.weight.normal_(0., 1.)
        net.out.bias.fill_(3.)
    result = predict(net, mesh, u, 50)
    assert torch.equal(result[:, wall], u[:, wall])
    assert 0 < (result - u).norm(dim=-1).max() < 6.001
    info = dict(cfg=cfg, version=VERSION, mesh=MESH_SHA, graph=GRAPH_SHA, test_used=False,
                release="synthetic", observations=[0], sources={"model_geo.py": digest(ROOT / "model_geo.py")})
    with TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp) / "best.pt"
        write_best(path, net, info, full, 0, 0, 1.)
        reloaded = load_best(path, "cpu", release_sha="synthetic", checkpoint_sha=digest(path))
        assert torch.equal(predict(reloaded, mesh, u, 50), result)
        try:
            load_best(path, "cpu", release_sha="incorrect")
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted a mismatched release")
    print("OK: identity, five gradients, masks, scoring, clipping, protected nodes, reload and digest checks")


if __name__ == "__main__":
    main()
