"""Experiment for an image-classification gap. Written by ShodhMitra from the plan in SPEC."""
import io

import numpy as np

SPEC = __SPEC__
TASK = "classification"
METHODS = SPEC["methods"]
CONDITIONS = SPEC["conditions"]
TIMM = {"resnet50": "resnet50.a1_in1k", "efficientnet_b0": "efficientnet_b0.ra_in1k", "convnext_tiny": "convnext_tiny.fb_in1k",
        "vit_b16": "vit_base_patch16_224.augreg_in21k_ft_in1k", "deit_s": "deit_small_patch16_224.fb_in1k",
        "swin_t": "swin_tiny_patch4_window7_224.ms_in1k", "mobilenetv3": "mobilenetv3_large_100.ra_in1k"}


def _dataset():
    import datasets as hfd
    src = SPEC["dataset"]
    ds = hfd.load_from_disk(src["path"]) if src["source"] == "hf_disk" else hfd.load_dataset(src["id"], src.get("config"))
    if isinstance(ds, hfd.DatasetDict):
        ds = hfd.concatenate_datasets([ds[k] for k in ds])
    img = SPEC.get("image_column") or next(k for k, v in ds.features.items() if isinstance(v, hfd.Image))
    return ds.cast_column(img, hfd.Image(decode=False)), img


def _to_array(rec, size, cond=None, rng=None):
    from PIL import Image, ImageFilter
    im = Image.open(io.BytesIO(rec["bytes"]) if rec.get("bytes") else rec["path"]).convert("RGB")
    if cond:
        kind, _, v = cond.rpartition("_")
        v = float(v)
        if kind == "jpeg":
            b = io.BytesIO(); im.save(b, "JPEG", quality=int(v)); im = Image.open(b).convert("RGB")
        elif kind == "blur":
            im = im.filter(ImageFilter.GaussianBlur(v))
        elif kind == "noise":
            a = np.asarray(im, dtype=np.float32) + rng.normal(0, v, (im.height, im.width, 3))
            im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        elif kind == "downscale":
            w, h = im.size
            im = im.resize((max(1, int(w * v)), max(1, int(h * v)))).resize((w, h))
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    l, t = (im.width - size) // 2, (im.height - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def load_data(smoke: bool) -> dict:
    from sklearn.model_selection import train_test_split
    ds, img = _dataset()
    lab = SPEC["target"]
    names = ds.features[lab].names if hasattr(ds.features[lab], "names") else sorted(set(ds[lab]))
    y = np.asarray(ds[lab]) if hasattr(ds.features[lab], "names") else np.asarray([names.index(v) for v in ds[lab]])
    idx = np.arange(len(ds))
    cap = SPEC.get("max_samples")
    if cap and len(idx) > cap:
        idx, _, y_sel, _ = train_test_split(idx, y, train_size=cap, random_state=SPEC["split_seed"], stratify=y)
    else:
        y_sel = y
    tr, te, ytr, yte = train_test_split(idx, y_sel, test_size=0.2, random_state=SPEC["split_seed"], stratify=y_sel)
    tr, va, ytr, yva = train_test_split(tr, ytr, test_size=0.125, random_state=SPEC["split_seed"], stratify=ytr)
    if smoke:
        tr, ytr, va, yva, te, yte = tr[:64], ytr[:64], va[:32], yva[:32], te[:32], yte[:32]
    size = 64 if smoke else SPEC.get("input_size", 224)
    X = {k: np.stack([_to_array(ds[int(i)][img], size) for i in v]) for k, v in (("tr", tr), ("va", va), ("te", te))}
    data = {"train": (X["tr"], ytr), "val": (X["va"], yva), "test": (X["te"], yte), "classes": [str(n) for n in names],
            "info": {"n_images": int(len(idx)), "input_size": size, "split": "70/10/20 stratified"}}
    data["_raw"] = (ds, img, te, size)
    return data


def _model(name, k, size):
    import timm
    kw = {"img_size": size} if any(x in TIMM[name] for x in ("vit", "deit")) else {}
    return timm.create_model(TIMM[name], pretrained=True, num_classes=k, **kw)


def run_method(method: str, data: dict, seed: int, smoke: bool) -> dict:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    (Xtr, ytr), (Xte, yte) = data["train"], data["test"]
    ds, img, te_idx, size = data["_raw"]
    k = len(data["classes"])
    model = _model(method, k, size).to(dev)
    cfg = model.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=dev).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=dev).view(1, 3, 1, 1)
    prep = lambda a: ((torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float() / 255) - mean) / std
    epochs = 1 if smoke else SPEC.get("epochs", 5)
    bs = 32 if smoke else 64
    opt = torch.optim.AdamW(model.parameters(), lr=SPEC.get("lr", 1e-4), weight_decay=0.05)
    steps = epochs * int(np.ceil(len(ytr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=SPEC.get("lr", 1e-4), total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        for i in np.array_split(rng.permutation(len(ytr)), max(1, len(ytr) // bs)):
            x = prep(Xtr[i])
            x = torch.where(torch.rand(len(x), 1, 1, 1, device=dev) < 0.5, x.flip(3), x)
            with torch.autocast(dev, enabled=dev == "cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(x), torch.tensor(ytr[i], device=dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    model.eval()

    def proba(X):
        out = []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda", dtype=torch.float16):
            for s in range(0, len(X), 128):
                out.append(torch.softmax(model(prep(X[s:s + 128])).float(), 1).cpu().numpy())
        return np.concatenate(out)
    preds = {}
    rr = np.random.default_rng(1000 + seed)
    for cond in CONDITIONS:
        X = Xte if cond == "clean" else np.stack([_to_array(ds[int(i)][img], size, cond, rr) for i in te_idx])
        P = proba(X)
        preds[cond] = {"y_true": yte, "y_pred": P.argmax(1), "y_score": P}
    return {"predictions": preds, "n_params": sum(p.numel() for p in model.parameters()), "notes": TIMM[method]}
