import argparse
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from boxmot.reid.backbones.registry import build_backbone
from cafe import config

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def parse_args():
    parser = argparse.ArgumentParser(description="OSNet x1_0'ı Café kırpıntılarıyla ince ayarlar (ID kaybı + triplet)")
    parser.add_argument("--crops", default=str(config.REID_CROPS))
    parser.add_argument("--pretrained", default=str(config.MODELS / "osnet_x1_0_msmt17.pt"), help="MSMT17 üzerinde eğitilmiş OSNet x1_0")
    parser.add_argument("--out", default=str(config.ACTIVITY_REID_MODEL))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--clips", type=int, default=6, help="batch başına klip")
    parser.add_argument("--ids", type=int, default=4, help="klip başına kişi")
    parser.add_argument("--k", type=int, default=4, help="kişi başına kırpıntı")
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--val-clips", type=int, default=150)
    return parser.parse_args()


def triplet(f, y, margin=0.3):
    d = torch.cdist(f, f)
    same = y[:, None] == y[None]
    pos = (d * same).max(1).values
    neg = (d + same * 1e4).min(1).values
    return F.relu(pos - neg + margin).mean()


def main():
    args = parse_args()
    rng = random.Random(0)
    torch.manual_seed(0)
    ids = {d.name: sorted(d.glob("*.jpg")) for d in Path(args.crops).iterdir()}
    ids = {k: v for k, v in ids.items() if len(v) >= 2}
    clips = defaultdict(list)
    for k in ids:
        clips[k.rsplit("_", 1)[0]].append(k)
    names = sorted(clips)
    rng.shuffle(names)
    val_clips, train_clips = names[:args.val_clips], [c for c in names[args.val_clips:] if len(clips[c]) >= 2]
    labels = {k: i for i, k in enumerate(sorted(k for c in train_clips for k in clips[c]))}
    print(f"{len(labels)} kimlik, {len(train_clips)} eğitim klibi, {len(val_clips)} doğrulama klibi", flush=True)

    aug = T.Compose([T.Resize((256, 128)), T.RandomHorizontalFlip(), T.Pad(10), T.RandomCrop((256, 128)),
                     T.ColorJitter(0.2, 0.2, 0.1), T.ToTensor(), T.Normalize(MEAN, STD),
                     T.RandomErasing(p=0.5, scale=(0.02, 0.33))])
    plain = T.Compose([T.Resize((256, 128)), T.ToTensor(), T.Normalize(MEAN, STD)])

    def batch():
        """Aynı klipten birden fazla kişi: aynı sahne ve ışıkta, yan masadaki kişi gibi zor negatifler."""
        xs, ys = [], []
        for c in rng.sample(train_clips, args.clips):
            for k in rng.sample(clips[c], min(args.ids, len(clips[c]))):
                for p in rng.choices(ids[k], k=args.k):
                    with Image.open(p) as im:
                        xs.append(aug(im.convert("RGB")))
                    ys.append(labels[k])
        return torch.stack(xs), torch.tensor(ys)

    @torch.no_grad()
    def val_auc(model):
        """Doğrulama kliplerinde aynı kişinin farklı kareleri ile aynı klipteki farklı kişiler."""
        model.eval()
        feats = {}
        for c in val_clips:
            for k in clips[c]:
                imgs = []
                for p in ids[k]:
                    with Image.open(p) as im:
                        imgs.append(plain(im.convert("RGB")))
                x = torch.stack(imgs).cuda()
                with torch.autocast("cuda"):
                    feats[k] = F.normalize(model(x).float(), dim=1).cpu()
        same, diff = [], []
        for c in val_clips:
            for a in clips[c]:
                same += (feats[a][:1] @ feats[a][1:].T).flatten().tolist()
                diff += [float(feats[a][0] @ feats[b][0]) for b in clips[c] if b != a]
        model.train()
        return float((np.array(same)[:, None] > np.array(diff)[None]).mean())

    def save(model):
        torch.save({k: v for k, v in model.state_dict().items() if "classifier" not in k}, args.out)

    model = build_backbone("osnet_x1_0", num_classes=len(labels), pretrained=False, loss="triplet")
    state = torch.load(args.pretrained, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v for k, v in state.items() if "classifier" not in k}, strict=False)
    model = model.cuda()
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if "classifier" not in n], "lr": args.lr},
                             {"params": model.classifier.parameters(), "lr": args.lr * 10}], weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10], total_steps=args.epochs * args.iters,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best = val_auc(model)
    print(f"önce: doğrulama AUC {best:.3f}", flush=True)
    save(model)
    for ep in range(args.epochs):
        t0, total = time.time(), 0.0
        for _ in range(args.iters):
            x, y = batch()
            x, y = x.cuda(non_blocking=True), y.cuda()
            with torch.autocast("cuda"):
                logits, f = model(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1) + triplet(f.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        auc = val_auc(model)
        if auc > best:
            best = auc
            save(model)
        print(f"epoch {ep + 1}: loss {total / args.iters:.3f}  doğrulama AUC {auc:.3f}  (en iyi {best:.3f})  "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
