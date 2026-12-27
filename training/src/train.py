from events import ROOT, VAL, FEATURES
import torch, random, numpy as np, pandas as pd, time, math, os, sys, json
from torch import nn
from torch.nn import functional as F
from models_atm_v2 import Enc_eeg_ATM, Proj_eeg, ColorEncoder_Attn

OUTPUT = ROOT
SEEDS = [42, 123, 2026]
CONDITIONS = [
    "Full",
    "Early",
    "NoMVNN",
    "Lonly",
    "abOnly",
    "Whole",
    "Object",
    "Surround",
    "Shuffled",
    "CLIPA",
    "CLIPB",
]
BATCH = 512


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def saved(obj, p):
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def save_model(model, path, **info):
    tmp = path.with_suffix(".partial")
    torch.save(dict(weights=model.state_dict(), **info), tmp)
    tmp.replace(path)


class Pair(nn.Module):
    def __init__(self, condition):
        super().__init__()
        self.eeg = Enc_eeg_ATM(emb_size=40, input_channels=63, input_time=250)
        self.proj = Proj_eeg(embedding_dim=1440, proj_dim=1024 if condition == "CLIPB" else 768)
        self.visual = (
            nn.Identity()
            if condition == "CLIPB"
            else ColorEncoder_Attn(input_dim=1024 if condition == "CLIPA" else 512, out_dim=768)
        )
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode(self, eeg):
        if eeg.shape[-1] == 50:
            eeg = F.pad(eeg, (0, 200))
        return F.normalize(self.proj(self.eeg(eeg)), dim=1)

    def forward(self, eeg, visual):
        return self.encode(eeg) @ F.normalize(self.visual(visual), dim=1).T

    def loss(self, sim):
        ix = torch.arange(len(sim), device=sim.device)
        logits = self.log_scale.exp() * sim
        return (F.cross_entropy(logits, ix) + F.cross_entropy(logits.T, ix)) / 2


def opt(model):
    return torch.optim.Adam(model.parameters(), lr=0.0002, betas=(0.5, 0.999))


def update(model, optim, x, y):
    optim.zero_grad(set_to_none=True)
    loss = model.loss(model(x, y))
    loss.backward()
    optim.step()
    with torch.no_grad():
        model.log_scale.clamp_(0.0, math.log(100))
    return loss.detach()


def targets(ids, condition, g, seed, s, where=None):
    p = "test" if g == "test" else "train"
    kind = (
        "CLIP"
        if condition.startswith("CLIP")
        else condition if condition in ("Lonly", "abOnly", "Whole") else "Full"
    )
    arr = np.load(FEATURES / f"{p}_{kind}.npy", mmap_mode="r")[ids - 1]
    if condition == "Object":
        arr[:, 256:] = 0
    if condition == "Surround":
        arr[:, :256] = 0
    if condition == "Shuffled":
        # The validation and official test permutations are common across participants for a given seed.
        code = ["fit", "val", "refit", "test"].index(g)
        rnd = np.random.default_rng([20261222, seed, code, s if g == "fit" else 0])
        perm = rnd.permutation(len(ids))
        assert set(ids[perm]) == set(ids)
        arr[:, 256:] = arr[perm, 256:]
        if where is not None:
            np.save(where / f"{g}_{seed}_surround_ids.npy", ids[perm])
    assert np.isfinite(arr).all()
    return torch.from_numpy(arr).to("cuda")


def data(s, condition, g):
    d = ROOT / f"data/s{s:02}"
    assert (d / "READY").exists()
    kind = condition if condition in ("Early", "NoMVNN") else "Full"
    ids = np.load(d / f"{g}_ids.npy")
    if g == "val":
        assert np.array_equal(ids, np.sort(VAL))
    if g == "fit":
        assert not np.isin((ids - 1) // 10, (VAL - 1) // 10).any()
    if g in ("refit", "test"):
        assert np.array_equal(ids, np.arange(1, 16541 if g == "refit" else 201))
    x = torch.from_numpy(np.load(d / f"{g}_{kind}.npy")).to("cuda")
    assert x.shape == (len(ids), 63, 50 if kind == "Early" else 250)
    return x, ids


def fit_one(s, c, seed, train, valid, epochs, md, rd):
    dev = valid is not None
    stage = "dev" if dev else "refit"
    path = md / f"{stage}_{seed}.pt"
    seed_all(seed)
    model = Pair(c).cuda()
    optimizer = opt(model)
    x, ids = train
    y = targets(ids, c, "fit" if dev else "refit", seed, s, rd)
    if dev:
        xv, vi = valid
        yv = targets(vi, c, "val", seed, s, rd)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.cuda.manual_seed(seed)
    best = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        ix = torch.randperm(len(x), generator=generator).to("cuda")
        blocks = list(ix.split(BATCH))
        if len(blocks[-1]) == 1:
            blocks[-1] = torch.cat([blocks[-2][-1:], blocks[-1]])
            blocks[-2] = blocks[-2][:-1]
        losses = []
        for ind in blocks:
            losses.append(update(model, optimizer, x[ind], y[ind]) * len(ind))
        tr = (torch.stack(losses).sum() / len(x)).item()
        assert math.isfinite(tr)
        row = dict(epoch=epoch, train=tr, scale=float(model.log_scale.detach().exp().item()))
        if dev:
            with torch.no_grad():
                model.eval()
                sim = model(xv, yv)
                vl = model.loss(sim).item()
            assert math.isfinite(vl)
            row["val"] = vl
            if vl < best:
                best = vl
                best_epoch = epoch
                save_model(model, path, epoch=epoch, seed=seed, condition=c, sub=s, stage=stage)
        row["seconds"] = round(time.time() - start, 2)
        history.append(row)
        print(time.strftime("%F %T"), s, c, stage, seed, row, flush=True)
        if dev and epoch - best_epoch >= 20:
            break
    if not dev:
        save_model(model, path, epoch=epochs, seed=seed, condition=c, sub=s, stage=stage)
    payload = dict(
        sub=s,
        condition=c,
        stage=stage,
        seed=seed,
        history=history,
        selected_epoch=best_epoch if dev else epochs,
    )
    saved(payload, rd / f"{stage}_{seed}.json")
    return payload


def reload_model(s, c, seed):
    obj = torch.load(
        OUTPUT / f"models/{c}/s{s:02}/refit_{seed}.pt", map_location="cpu", weights_only=True
    )
    assert (obj["sub"], obj["condition"], obj["seed"], obj["stage"]) == (s, c, seed, "refit")
    model = Pair(c)
    model.load_state_dict(obj["weights"], strict=True)
    return model.cuda().eval()


def metrics(sim):
    assert sim.shape == (200, 200) and np.isfinite(sim).all()
    rank = 1 + (sim > np.diag(sim)[:, None]).sum(1)
    ties = (sim == np.diag(sim)[:, None]).sum(1)

    def top(k):
        return float(np.clip((k - rank + 1) / ties, 0, 1).mean())

    return dict(top1=top(1), top5=top(5), tied_queries=int((ties > 1).sum()))


def run(s, c):
    assert c in CONDITIONS and 1 <= s <= 10
    rd = OUTPUT / f"results/{c}/s{s:02}"
    md = OUTPUT / f"models/{c}/s{s:02}"
    for d in (rd, md):
        d.mkdir(exist_ok=True, parents=True)
    if (rd / "done.json").exists():
        return
    print(
        time.ctime(),
        "BEGIN",
        s,
        c,
        torch.cuda.get_device_name(),
        os.getenv("CUDA_VISIBLE_DEVICES"),
        flush=True,
    )
    train = data(s, c, "fit")
    val = data(s, c, "val")
    best = []
    for seed in SEEDS:
        p = rd / f"dev_{seed}.json"
        payload = (
            json.loads(p.read_text())
            if p.is_file()
            else fit_one(s, c, seed, train, val, 60, md, rd)
        )
        best.append(payload["selected_epoch"])
    del train, val
    budget = int(np.median(best))
    assert 1 <= budget <= 60
    saved(dict(seeds=SEEDS, best=best, median=budget), rd / "budget.json")
    train = data(s, c, "refit")
    for seed in SEEDS:
        p = rd / f"refit_{seed}.json"
        payload = (
            json.loads(p.read_text())
            if p.is_file()
            else fit_one(s, c, seed, train, None, budget, md, rd)
        )
        assert payload["selected_epoch"] == budget
    del train
    # No test predictions before all three refits for this subject/condition finish.
    x, ids = data(s, c, "test")
    reports = []
    with torch.inference_mode():
        for seed in SEEDS:
            m = reload_model(s, c, seed)
            y = targets(ids, c, "test", seed, s, rd)
            sim = m(x, y).cpu().numpy()
            np.save(rd / f"sim_{seed}.npy", sim)
            reports.append(dict(seed=seed, **metrics(sim)))
    saved(dict(sub=s, condition=c, budget=budget, per_seed=reports), rd / "done.json")
    print(time.ctime(), "DONE", s, c, flush=True)
