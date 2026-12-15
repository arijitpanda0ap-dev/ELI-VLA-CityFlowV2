import time
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms, models
from PIL import Image

# --- CONFIGURATION ---
REID_DIR = Path(r"D:\AICity21_Track2_ReID\AIC21_Track2_ReID")
CKPT_DIR = Path(r"C:\Users\LENOVO\EVI-VLA\checkpoints")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
USE_BF16 = DEVICE == "xpu"
EPOCHS = 20
PASSES_PER_EPOCH = 5     # Visit each vehicle ID 5x per epoch (~135 batches/epoch)
P_IDS = 16
K_IMGS = 4               # Batch size = 64
BASE_LR = 3.5e-4
WARMUP_EPOCHS = 2
IMG_SIZE = (224, 224)
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)


def parse_train_xml(reid_dir: Path):
    xml_path = reid_dir / "train_label.xml"
    img_dir = reid_dir / "image_train"
    raw = xml_path.read_bytes().decode("utf-8", errors="ignore")
    root = ET.fromstring(raw)

    samples = []
    vid_set = set()
    for item in root.iter("Item"):
        fname = item.attrib["imageName"]
        vid = item.attrib["vehicleID"]
        path = img_dir / fname
        if path.exists():
            samples.append((str(path), vid))
            vid_set.add(vid)

    vid2label = {vid: idx for idx, vid in enumerate(sorted(vid_set))}
    labeled = [(p, vid2label[v]) for p, v in samples]
    print(f"Loaded {len(labeled)} training images across {len(vid2label)} vehicle IDs.")
    return labeled, len(vid2label)


class VehicleReIDDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


class MultiPassIdentitySampler(Sampler):
    """Visits every vehicle ID multiple times per epoch with distinct K-image groups."""
    def __init__(self, samples, p=P_IDS, k=K_IMGS, passes=PASSES_PER_EPOCH):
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
            batches = []
            for pid in pids:
                idxs = self.index_dic[pid]
                chosen = random.choices(idxs, k=self.k) if len(idxs) < self.k else random.sample(idxs, k=self.k)
                batches.append(chosen)
            for i in range(0, len(batches) - self.p + 1, self.p):
                for group in batches[i : i + self.p]:
                    final_idxs.extend(group)
        return iter(final_idxs)

    def __len__(self):
        return self.passes * (len(self.pids) // self.p) * self.p * self.k


class ResNet50ReID(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.bottleneck = nn.BatchNorm1d(2048)
        self.bottleneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(2048, num_classes, bias=False)

    def forward(self, x):
        feat = self.backbone(x).flatten(1)
        bn_feat = self.bottleneck(feat)
        if not self.training:
            return F.normalize(bn_feat, dim=1)
        logits = self.classifier(bn_feat)
        return logits, feat


def batch_hard_triplet_loss(feats, labels, margin=0.3):
    feats = feats.float()
    dist = torch.cdist(feats, feats, p=2)
    mask_pos = labels.unsqueeze(0) == labels.unsqueeze(1)
    hardest_pos = (dist * mask_pos.float()).max(dim=1)[0]
    hardest_neg = (dist + mask_pos.float() * 1e5).min(dim=1)[0]
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def main():
    set_seed()
    samples, num_classes = parse_train_xml(REID_DIR)

    train_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(0.5),
        transforms.Pad(10),
        transforms.RandomCrop(IMG_SIZE),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.30)),
    ])

    dataset = VehicleReIDDataset(samples, train_tf)
    sampler = MultiPassIdentitySampler(samples, p=P_IDS, k=K_IMGS, passes=PASSES_PER_EPOCH)
    loader = DataLoader(
        dataset,
        batch_size=P_IDS * K_IMGS,
        sampler=sampler,
        num_workers=4,
        persistent_workers=True,
        drop_last=True,
    )

    model = ResNet50ReID(num_classes).to(DEVICE)
    criterion_id = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=5e-4)

    def lr_lambda(ep):
        if ep < WARMUP_EPOCHS:
            return float(ep + 1) / float(WARMUP_EPOCHS)
        progress = (ep - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
        return 0.01 + 0.99 * 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265)).item())

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    save_path = CKPT_DIR / "reid_resnet50_cityflow_v2.pth"

    print(f"Training ResNet50-ReID v2 on {DEVICE} (bf16={USE_BF16}) for {EPOCHS} epochs ({len(loader)} batches/epoch)...")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        total_loss, total_id, total_tri = 0.0, 0.0, 0.0

        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            if USE_BF16:
                with torch.amp.autocast("xpu", dtype=torch.bfloat16):
                    logits, feats = model(imgs)
                    loss_id = criterion_id(logits.float(), labels)
                    loss_tri = batch_hard_triplet_loss(feats, labels)
                    loss = loss_id + loss_tri
            else:
                logits, feats = model(imgs)
                loss_id = criterion_id(logits, labels)
                loss_tri = batch_hard_triplet_loss(feats, labels)
                loss = loss_id + loss_tri

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_id += loss_id.item()
            total_tri += loss_tri.item()

        scheduler.step()
        n = max(len(loader), 1)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss: {total_loss/n:.4f} (ID: {total_id/n:.4f}, Tri: {total_tri/n:.4f}) | "
            f"LR: {scheduler.get_last_lr()[0]:.6f} | Time: {time.time()-t0:.1f}s"
        )
        torch.save({"model": model.state_dict(), "num_classes": num_classes, "img_size": IMG_SIZE}, save_path)

    print(f"\nSaved v2 Vehicle Re-ID checkpoint -> {save_path}")


if __name__ == "__main__":
    main()