import argparse
import contextlib
import csv
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import models, transforms

# --- DEFAULT PATHS ---
ROOT_DIR = Path(__file__).resolve().parents[1]
CITYFLOW_REID_DIR = Path(r"D:\AICity21_Track2_ReID\AIC21_Track2_ReID")
VERI_DIR = Path(r"D:\VeRi776\VeRi\VeRi")
V2_CKPT_PATH = ROOT_DIR / "checkpoints" / "reid_resnet50_cityflow_v2.pth"
V3_CKPT_PATH = ROOT_DIR / "checkpoints" / "reid_resnet50_cityflow_veri_v3.pth"
LOG_CSV_PATH = ROOT_DIR / "results" / "reid_v3_training_log.csv"

IMG_SIZE = (224, 224)
P_IDS = 16
K_IMGS = 4
PASSES_PER_EPOCH = 3  # ~189 batches/epoch (~12,096 images/epoch across ~1,016 IDs)
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def parse_xml_samples(dataset_dir: Path, prefix: str, allow_filename_fallback: bool = False):
    """Parse AI City / VeRi train_label.xml cleanly without GB2312/XML encoding crashes."""
    img_dir = dataset_dir / "image_train"
    xml_path = dataset_dir / "train_label.xml"
    samples = []

    if xml_path.is_file():
        raw = xml_path.read_bytes().decode("gb18030", errors="ignore")
        item_re = re.compile(r"<Item\b([^>]+)/?>")
        name_re = re.compile(r'imageName="([^"]+)"')
        vid_re = re.compile(r'vehicleID="([^"]+)"')

        for m in item_re.finditer(raw):
            attrs = m.group(1)
            nm = name_re.search(attrs)
            vm = vid_re.search(attrs)
            if not nm or not vm:
                continue
            p = img_dir / nm.group(1)
            if p.is_file():
                samples.append((str(p), f"{prefix}_{vm.group(1)}"))

    if not samples and allow_filename_fallback and img_dir.is_dir():
        for p in sorted(img_dir.glob("*.jpg")):
            vid = p.name.split("_")[0]
            samples.append((str(p), f"{prefix}_{vid}"))

    n_ids = len({vid for _, vid in samples})
    print(f"[{prefix}] Loaded {len(samples)} training images across {n_ids} vehicle IDs from {dataset_dir}")
    return samples


def build_combined_samples(cityflow_dir: Path, veri_dir: Path):
    cf_samples = parse_xml_samples(cityflow_dir, prefix="cf", allow_filename_fallback=False)
    veri_samples = parse_xml_samples(veri_dir, prefix="veri", allow_filename_fallback=True)
    all_raw = cf_samples + veri_samples
    if not all_raw:
        raise RuntimeError("No training images found in either CityFlowV2-ReID or VeRi-776!")

    vid_list = sorted({vid for _, vid in all_raw})
    vid2label = {vid: idx for idx, vid in enumerate(vid_list)}
    labeled = [(path, vid2label[vid]) for path, vid in all_raw]
    print(f"[COMBINED] Total: {len(labeled)} images across {len(vid2label)} unique vehicle IDs.")
    return labeled, len(vid2label)


class DegradationAugment:
    """Stochastic night, motion-blur, and haze augmentation to prevent Re-ID hubness collapse."""

    def __init__(self, p_night: float = 0.20, p_blur: float = 0.15, p_haze: float = 0.10):
        self.p_night = p_night
        self.p_blur = p_blur
        self.p_haze = p_haze

    def _apply_night(self, img: np.ndarray) -> np.ndarray:
        arr = img.astype(np.float32) / 255.0
        gamma = random.uniform(1.5, 2.6)
        gain = random.uniform(0.30, 0.65)
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma) * gain
        noise_std = random.uniform(0.01, 0.035)
        arr = arr + np.random.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    def _apply_motion_blur(self, img: np.ndarray) -> np.ndarray:
        ksize = random.choice([5, 7, 9])
        angle = random.uniform(0.0, 180.0)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        mat = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, mat, (ksize, ksize))
        s = float(kernel.sum())
        if s > 1e-6:
            kernel /= s
        return cv2.filter2D(img, -1, kernel)

    def _apply_haze(self, img: np.ndarray) -> np.ndarray:
        alpha = random.uniform(0.15, 0.35)
        veil = random.uniform(180.0, 235.0)
        arr = img.astype(np.float32) * (1.0 - alpha) + veil * alpha
        return np.clip(arr, 0, 255).astype(np.uint8)

    def __call__(self, pil_img: Image.Image) -> Image.Image:
        u = random.random()
        if u >= (self.p_night + self.p_blur + self.p_haze):
            return pil_img
        arr = np.asarray(pil_img)
        if u < self.p_night:
            out = self._apply_night(arr)
        elif u < (self.p_night + self.p_blur):
            out = self._apply_motion_blur(arr)
        else:
            out = self._apply_haze(arr)
        return Image.fromarray(out)


class VehicleReIDDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.transform(img), label


class MultiPassIdentitySampler(Sampler):
    """PK sampler with multiple passes per epoch across combined vehicle IDs."""

    def __init__(self, samples, p: int = P_IDS, k: int = K_IMGS, passes: int = PASSES_PER_EPOCH):
        self.p = p
        self.k = k
        self.passes = passes
        self.index_dic = defaultdict(list)
        for idx, (_, label) in enumerate(samples):
            self.index_dic[label].append(idx)
        self.pids = list(self.index_dic.keys())

    def __iter__(self):
        final_idxs = []
        for _ in range(self.passes):
            pids = self.pids.copy()
            random.shuffle(pids)
            groups = []
            for pid in pids:
                idxs = self.index_dic[pid]
                chosen = random.choices(idxs, k=self.k) if len(idxs) < self.k else random.sample(idxs, k=self.k)
                groups.append(chosen)
            for i in range(0, len(groups) - self.p + 1, self.p):
                for g in groups[i : i + self.p]:
                    final_idxs.extend(g)
        return iter(final_idxs)

    def __len__(self):
        return self.passes * (len(self.pids) // self.p) * self.p * self.k


class ResNet50ReID(nn.Module):
    """Exact same inference architecture as v1/v2 so load_reid_v2() & CUDA wrappers work unchanged."""

    def __init__(self, num_classes: int, pretrained_imagenet: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained_imagenet else None
        backbone = models.resnet50(weights=weights)
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.bottleneck = nn.BatchNorm1d(2048)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(2048, num_classes, bias=False)

    def forward(self, x: torch.Tensor):
        feat = self.backbone(x).flatten(1)
        bn_feat = self.bottleneck(feat)
        if not self.training:
            return F.normalize(bn_feat, dim=1)
        logits = self.classifier(bn_feat)
        return logits, feat


def normalized_batch_hard_triplet_loss(feats: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """Unit-sphere batch-hard triplet loss in FP32 to prevent dark/blur norm collapse."""
    z = F.normalize(feats.float(), p=2, dim=1)
    dist = torch.cdist(z, z, p=2)
    mask_pos = labels.unsqueeze(0) == labels.unsqueeze(1)
    hardest_pos = (dist * mask_pos.float()).max(dim=1)[0]
    hardest_neg = (dist + mask_pos.float() * 1e5).min(dim=1)[0]
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def parse_args():
    p = argparse.ArgumentParser(description="Train ResNet50-ReID v3 on CityFlowV2-ReID + VeRi-776 with degradation aug.")
    p.add_argument("--cityflow-dir", type=Path, default=CITYFLOW_REID_DIR)
    p.add_argument("--veri-dir", type=Path, default=VERI_DIR)
    p.add_argument("--init-v2", type=Path, default=V2_CKPT_PATH, help="Warm-start backbone/BNNeck from v2 checkpoint")
    p.add_argument("--out-ckpt", type=Path, default=V3_CKPT_PATH)
    p.add_argument("--log-csv", type=Path, default=LOG_CSV_PATH)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--passes", type=int, default=PASSES_PER_EPOCH)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "xpu", "cpu"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--check-only", action="store_true", help="Verify datasets and warm-start weights without training")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)
    device = select_device(args.device)
    samples, num_classes = build_combined_samples(args.cityflow_dir, args.veri_dir)

    model = ResNet50ReID(num_classes, pretrained_imagenet=not args.init_v2.is_file())
    if args.init_v2.is_file():
        ckpt = torch.load(str(args.init_v2), map_location="cpu", weights_only=False)
        state = {k: v for k, v in ckpt["model"].items() if not k.startswith("classifier.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[WARM-START] Loaded v2 backbone/BNNeck from {args.init_v2} (re-init head: {missing}, unexpected: {unexpected})")
    else:
        print("[INIT] v2 checkpoint not found; starting from ImageNet ResNet50 weights.")

    sampler = MultiPassIdentitySampler(samples, p=P_IDS, k=K_IMGS, passes=args.passes)
    batches_per_epoch = len(sampler) // (P_IDS * K_IMGS)
    print(f"[PLAN] Device={device} | Epochs={args.epochs} | Batches/Epoch={batches_per_epoch} | BatchSize={P_IDS * K_IMGS}")

    if args.check_only:
        print("[CHECK-ONLY PASS] Datasets, sampler, and warm-start verified cleanly.")
        return

    train_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(0.5),
        transforms.Pad(10),
        transforms.RandomCrop(IMG_SIZE),
        DegradationAugment(p_night=0.20, p_blur=0.15, p_haze=0.10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.25)),
    ])

    dataset = VehicleReIDDataset(samples, train_tf)
    loader = DataLoader(
        dataset,
        batch_size=P_IDS * K_IMGS,
        sampler=sampler,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )

    model = model.to(device)
    criterion_id = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Slightly higher LR for freshly initialized classifier head, gentler LR for warm-started backbone
    head_params = list(model.classifier.parameters())
    body_params = list(model.backbone.parameters()) + list(model.bottleneck.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": body_params, "lr": args.lr},
            {"params": head_params, "lr": args.lr * 2.0},
        ],
        weight_decay=5e-4,
    )

    total_steps = args.epochs * len(loader)
    warmup_steps = max(1, len(loader))  # 1-epoch linear warmup

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.2 + 0.8 * (step / warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_bf16 = device in ("xpu", "cuda")

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    args.log_csv.parent.mkdir(parents=True, exist_ok=True)

    with args.log_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "total_loss", "id_loss", "tri_loss", "lr_body", "elapsed_sec"])

    print(f"Training ResNet50-ReID v3 (CityFlowV2-ReID + VeRi-776) on {device} (bf16={use_bf16})...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, total_id, total_tri = 0.0, 0.0, 0.0

        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            amp_ctx = (
                torch.amp.autocast(device_type=device, dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits, feats = model(imgs)
                loss_id = criterion_id(logits.float(), labels)
                loss_tri = normalized_batch_hard_triplet_loss(feats, labels, margin=0.3)
                loss = loss_id + loss_tri

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            total_loss += float(loss.item())
            total_id += float(loss_id.item())
            total_tri += float(loss_tri.item())

        n = max(len(loader), 1)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Loss: {total_loss/n:.4f} (ID: {total_id/n:.4f}, Tri: {total_tri/n:.4f}) | "
            f"LR: {cur_lr:.6f} | Time: {elapsed:.1f}s"
        )

        with args.log_csv.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, round(total_loss / n, 4), round(total_id / n, 4), round(total_tri / n, 4), round(cur_lr, 6), round(elapsed, 1)])

        torch.save(
            {
                "model": model.state_dict(),
                "num_classes": num_classes,
                "img_size": IMG_SIZE,
                "epoch": epoch,
                "datasets": ["CityFlowV2-ReID", "VeRi-776"],
                "degradation_aug": {"night": 0.20, "motion_blur": 0.15, "haze": 0.10},
            },
            args.out_ckpt,
        )

    print(f"\nSaved trained ResNet50-ReID v3 checkpoint -> {args.out_ckpt}")


if __name__ == "__main__":
    main()