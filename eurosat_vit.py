
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
import rasterio
from sklearn.metrics import (
    f1_score, accuracy_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
import timm  

warnings.filterwarnings("ignore")


CONFIG = {
    
    "data_dir": str(Path.home() / "EuroSAT_MS"),
    "checkpoint_dir": "./checkpoints",
    "log_dir": "./logs",

    
    "train_ratio": 0.70,
    "val_ratio":   0.15,
    "test_ratio":  0.15,
    "random_seed": 42,
    "use_class_weights": True,      
    "use_weighted_sampler": False,   

   
    "model_name": "vit_base_patch16_224",  
    "pretrained": True,                  
    "num_classes": 10,
    "in_channels": 13,                     
    "img_size": 224,                       
    "patch_size": 16,                      

    
    "epochs": 30,
    "batch_size": 16,
    "num_workers": 2,                      
    "pin_memory": False,                   

    
    "optimizer": "adamw",                  
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "momentum": 0.9,                       # SGD only

    # LR
    "scheduler": "cosine",                
    "lr_step_size": 10,                    # StepLR
    "lr_gamma": 0.1,                       # StepLR / ReduceLROnPlateau factor
    "lr_patience": 5,                      # ReduceLROnPlateau patience
    "warmup_epochs": 3,                    # linear warmup before scheduler
    "min_lr": 1e-6,

    # Regularization
    "dropout": 0.1,                        
    "label_smoothing": 0.1,              
    "mixup_alpha": 0.0,                    
    "cutmix_alpha": 0.0,                   

    # Augmentation 
    "aug_hflip": True,
    "aug_vflip": True,
    "aug_rotation": 30,                    
    "aug_color_jitter": False,             # not ideal for multispectral
    "aug_random_crop": True,
    "aug_random_erasing": 0.0,            

    
    "freeze_backbone": False,              # freezing all except head
    "unfreeze_epoch": 5,                   
    "layer_wise_lr_decay": 0.75,          

    
    "early_stopping_patience": 10,
    "early_stopping_metric": "val_f1",    # Metric

    
    "device": "auto",                      
    "amp": False,                          
    "log_interval": 20,                    # print every 20th batch
    "save_best_only": True,
    "resume_checkpoint": None,            
}

CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Paasture", "PermanentCrop", "Residential",
    "River", "SeaLake",
]


#  HELPERS


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device(cfg):
    if cfg["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg["device"])


#  DATASET


class EuroSATMultispectral(Dataset):

    # Approximate per-band statistics for EuroSAT MS (bands 1-13 in order)
    
    BAND_MEAN = [
        1354.40, 1118.24, 1042.92, 947.62, 1199.47,
        1999.79, 2369.22, 2296.82, 732.08, 12.09,
        1819.01, 1118.92, 2594.14,
    ]
    BAND_STD = [
        245.71, 333.00, 395.09, 593.75, 566.43,
        861.18, 1086.63, 1117.98, 404.91, 4.77,
        1002.58, 761.30, 1231.58,
    ]

    def __init__(self, file_list, labels, img_size=224, augment=False, cfg=None):
        self.file_list = file_list
        self.labels = labels
        self.img_size = img_size
        self.augment = augment
        self.cfg = cfg or {}

        self.mean = torch.tensor(self.BAND_MEAN, dtype=torch.float32)
        self.std  = torch.tensor(self.BAND_STD,  dtype=torch.float32)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        label = self.labels[idx]

        with rasterio.open(path) as src:
            img = src.read().astype(np.float32)  # (13, H, W)

        img = torch.from_numpy(img)  # (13, H, W)

        # Resize to target 
        img = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False
        ).squeeze(0)

        # Per-band normalise
        img = (img - self.mean[:, None, None]) / (self.std[:, None, None] + 1e-8)

        if self.augment:
            img = self._augment(img)

        return img, label

    def _augment(self, img):
        cfg = self.cfg
        
        if cfg.get("aug_hflip") and random.random() > 0.5:
            img = torch.flip(img, dims=[2])
        
        if cfg.get("aug_vflip") and random.random() > 0.5:
            img = torch.flip(img, dims=[1])
        
        rot_deg = cfg.get("aug_rotation", 0)
        if rot_deg > 0 and random.random() > 0.5:
            k = random.randint(1, 3)
            img = torch.rot90(img, k, dims=[1, 2])
        
        erase_prob = cfg.get("aug_random_erasing", 0.0)
        if erase_prob > 0 and random.random() < erase_prob:
            img = self._random_erase(img)
        return img

    def _random_erase(self, img, scale=(0.02, 0.1)):
        _, h, w = img.shape
        area = h * w
        erase_area = random.uniform(*scale) * area
        aspect = random.uniform(0.3, 3.3)
        eh = int(round((erase_area * aspect) ** 0.5))
        ew = int(round((erase_area / aspect) ** 0.5))
        if eh < h and ew < w:
            i = random.randint(0, h - eh)
            j = random.randint(0, w - ew)
            img[:, i:i+eh, j:j+ew] = 0.0
        return img


def compute_band_stats(file_list, max_samples=500):
    
    print(f"Computing band statistics over {max_samples} samples...")    # Computing stats over subsample
    sampled = random.sample(file_list, min(max_samples, len(file_list)))
    running_sum  = np.zeros(13)
    running_sq   = np.zeros(13)
    count = 0
    for f in sampled:
        with rasterio.open(f) as src:
            img = src.read().astype(np.float64)  # (13, H, W)
        pixels = img.reshape(13, -1)
        running_sum += pixels.mean(axis=1)
        running_sq  += (pixels ** 2).mean(axis=1)
        count += 1
    mean = running_sum / count
    std  = np.sqrt(running_sq / count - mean ** 2)
    print("Mean:", np.round(mean, 2).tolist())
    print("Std: ", np.round(std, 2).tolist())
    return mean.tolist(), std.tolist()



#  Data Loading

def build_datasets(cfg):
    data_dir = Path(cfg["data_dir"])
    all_files, all_labels = [], []

    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Class folder not found: {cls_dir}")
        tifs = sorted(cls_dir.glob("*.tif"))
        if not tifs:
            raise FileNotFoundError(f"No .tif files in {cls_dir}")
        all_files.extend([str(t) for t in tifs])
        all_labels.extend([cls_idx] * len(tifs))
        print(f"  {cls_name}: {len(tifs)} images")

    # Stratified split
    seed = cfg["random_seed"]
    val_test_ratio = cfg["val_ratio"] + cfg["test_ratio"]
    relative_test  = cfg["test_ratio"] / val_test_ratio

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        all_files, all_labels, test_size=val_test_ratio,
        stratify=all_labels, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=relative_test,
        stratify=y_tmp, random_state=seed
    )

    print(f"\nSplit — Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    img_size = cfg["img_size"]
    train_ds = EuroSATMultispectral(X_train, y_train, img_size, augment=True,  cfg=cfg)
    val_ds   = EuroSATMultispectral(X_val,   y_val,   img_size, augment=False, cfg=cfg)
    test_ds  = EuroSATMultispectral(X_test,  y_test,  img_size, augment=False, cfg=cfg)

    # Weighted sampler 
    sampler = None
    if cfg.get("use_weighted_sampler"):
        class_counts = np.bincount(y_train)
        weights = 1.0 / class_counts[y_train]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    loader_kwargs = dict(
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        pin_memory=cfg["pin_memory"],
    )
    train_loader = DataLoader(
        train_ds, shuffle=(sampler is None), sampler=sampler, **loader_kwargs
    )
    val_loader  = DataLoader(val_ds,  shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    # Class weights for loss
    class_weights = None
    if cfg.get("use_class_weights") and not cfg.get("use_weighted_sampler"):
        counts = np.bincount(all_labels)
        class_weights = torch.tensor(
            1.0 / counts, dtype=torch.float32
        )
        class_weights = class_weights / class_weights.sum() * len(CLASSES)

    return train_loader, val_loader, test_loader, class_weights



#  MODEL


class ViTMultispectral(nn.Module):
   

    def __init__(self, cfg):
        super().__init__()
        in_ch  = cfg["in_channels"]
        n_cls  = cfg["num_classes"]
        drop   = cfg["dropout"]

        # Building base ViT from timm (pretrained on ImageNet/RGB)
        self.backbone = timm.create_model(
            cfg["model_name"],
            pretrained=cfg["pretrained"],
            num_classes=n_cls,
            drop_rate=drop,
            img_size=cfg["img_size"],
        )

        # Replacing patch embedding conv to accept 13 channels
        old_embed = self.backbone.patch_embed.proj  
        new_embed = nn.Conv2d(
            in_ch, old_embed.out_channels,
            kernel_size=old_embed.kernel_size,
            stride=old_embed.stride,
            padding=old_embed.padding,
            bias=old_embed.bias is not None,
        )

        # Initialise new conv: copy pretrained RGB weights to first 3 channels
        # and average-initialise the remaining bands
        with torch.no_grad():
            new_embed.weight[:, :3, :, :] = old_embed.weight.clone()
            if in_ch > 3:
                avg = old_embed.weight.mean(dim=1, keepdim=True)
                new_embed.weight[:, 3:, :, :] = avg.repeat(1, in_ch - 3, 1, 1)
            if old_embed.bias is not None:
                new_embed.bias.copy_(old_embed.bias)

        self.backbone.patch_embed.proj = new_embed

      
        if cfg.get("freeze_backbone"):
            self._freeze_backbone()

    def _freeze_backbone(self):
        for name, param in self.backbone.named_parameters():
            if "head" not in name:
                param.requires_grad = False
        print("Backbone frozen. Only head will train.")

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone unfrozen.")

    def forward(self, x):
        return self.backbone(x)

    def get_layer_wise_params(self, base_lr, decay=0.75):
        """
        Returns param groups with decaying LR from head to patch embed.
        """
        if decay <= 0 or decay == 1.0:
            return [{"params": self.parameters(), "lr": base_lr}]

        param_groups = []
        # Head gets full LR
        head_params = list(self.backbone.head.parameters())
        param_groups.append({"params": head_params, "lr": base_lr})

        # Transformer blocks (deeper to lower LR)
        blocks = self.backbone.blocks
        n = len(blocks)
        for i, block in enumerate(reversed(blocks)):
            lr_i = base_lr * (decay ** (i + 1))
            param_groups.append({"params": list(block.parameters()), "lr": lr_i})

        # Patch embed & pos embed get smallest LR
        other_params = [
            p for n, p in self.backbone.named_parameters()
            if not any(p is hp for hp in head_params)
            and not any(p is bp for b in blocks for bp in b.parameters())
        ]
        if other_params:
            param_groups.append({"params": other_params, "lr": base_lr * (decay ** (n + 2))})

        return param_groups



#  Mixup / Cutmix


def mixup_data(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0))
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)



#  Optimizeer and scheduelr


def build_optimizer(model, cfg):
    lw_decay = cfg.get("layer_wise_lr_decay", 0)
    if lw_decay > 0 and lw_decay != 1.0:
        param_groups = model.get_layer_wise_params(cfg["learning_rate"], lw_decay)
    else:
        param_groups = [{"params": filter(lambda p: p.requires_grad, model.parameters()),
                         "lr": cfg["learning_rate"]}]

    name = cfg["optimizer"].lower()
    if name == "adamw":
        return optim.AdamW(param_groups, lr=cfg["learning_rate"],
                           weight_decay=cfg["weight_decay"])
    elif name == "adam":
        return optim.Adam(param_groups, lr=cfg["learning_rate"],
                          weight_decay=cfg["weight_decay"])
    elif name == "sgd":
        return optim.SGD(param_groups, lr=cfg["learning_rate"],
                         momentum=cfg["momentum"],
                         weight_decay=cfg["weight_decay"])
    else:
        raise ValueError(f"Unknown optimizer: {cfg['optimizer']}")


def build_scheduler(optimizer, cfg, steps_per_epoch):
    name = cfg.get("scheduler")
    if name is None:
        return None

    warmup_steps = cfg["warmup_epochs"] * steps_per_epoch

    def warmup_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return 1.0

    warmup_sched = optim.lr_scheduler.LambdaLR(optimizer, warmup_lambda)

    if name == "cosine":
        main_sched = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=(cfg["epochs"] - cfg["warmup_epochs"]) * steps_per_epoch,
            eta_min=cfg["min_lr"],
        )
    elif name == "step":
        main_sched = optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg["lr_step_size"] * steps_per_epoch,
            gamma=cfg["lr_gamma"]
        )
    elif name == "plateau":
        
        return None, optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=cfg["lr_gamma"],
            patience=cfg["lr_patience"], min_lr=cfg["min_lr"]
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")

    combined = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, main_sched],
        milestones=[warmup_steps]
    )
    return combined, None



#  Eval

def compute_metrics(all_labels, all_preds, all_probs=None, prefix=""):
    acc = accuracy_score(all_labels, all_preds)
    f1_macro  = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None,    zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(
        all_labels, all_preds, target_names=CLASSES, zero_division=0
    )
    return {
        f"{prefix}acc": acc,
        f"{prefix}f1_macro": f1_macro,
        f"{prefix}f1_weighted": f1_weighted,
        f"{prefix}f1_per_class": f1_per_class,
        f"{prefix}confusion_matrix": cm,
        f"{prefix}report": report,
    }



#  TRAINING LOOP


class EarlyStopping:
    def __init__(self, patience=10, metric="val_f1", mode="max"):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.best = -np.inf if mode == "max" else np.inf
        self.counter = 0
        self.stop = False

    def step(self, metrics):
        value = metrics.get(self.metric, 0)
        improved = (value > self.best) if self.mode == "max" else (value < self.best)
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return improved


def train_one_epoch(model, loader, criterion, optimizer,
                    scheduler, device, cfg, epoch):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds, all_labels = [], []

    use_mixup  = cfg.get("mixup_alpha",  0) > 0
    use_cutmix = cfg.get("cutmix_alpha", 0) > 0
    scaler = torch.cuda.amp.GradScaler() if cfg.get("amp") else None

    t0 = time.time()
    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs   = imgs.to(device)
        labels = labels.to(device)

        # Mixup
        labels_a, labels_b, lam = labels, labels, 1.0
        if use_mixup:
            imgs, labels_a, labels_b, lam = mixup_data(imgs, labels, cfg["mixup_alpha"])

        optimizer.zero_grad()

        if scaler:
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                if use_mixup or use_cutmix:
                    loss = mixup_criterion(criterion, logits, labels_a, labels_b, lam)
                else:
                    loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            if use_mixup or use_cutmix:
                loss = mixup_criterion(criterion, logits, labels_a, labels_b, lam)
            else:
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        # Step batch-level scheduler
        if scheduler is not None:
            scheduler.step()

        preds = logits.argmax(dim=1)
        correct = (preds == labels).sum().item()
        total_loss    += loss.item() * imgs.size(0)
        total_correct += correct
        total_samples += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        if (batch_idx + 1) % cfg["log_interval"] == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(loader)}] "
                  f"loss={loss.item():.4f} acc={correct/imgs.size(0):.3f} "
                  f"lr={lr:.2e} elapsed={time.time()-t0:.1f}s")

    avg_loss = total_loss / total_samples
    metrics = compute_metrics(all_labels, all_preds, prefix="train_")
    metrics["train_loss"] = avg_loss
    return metrics


@torch.no_grad()
def evaluate(model, loader, criterion, device, prefix="val"):
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_preds, all_labels, all_probs = [], [], []

    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.to(device)
        logits = model(imgs)
        loss   = criterion(logits, labels)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(dim=1)

        total_loss    += loss.item() * imgs.size(0)
        total_samples += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / total_samples
    metrics = compute_metrics(all_labels, all_preds, np.array(all_probs), prefix=f"{prefix}_")
    metrics[f"{prefix}_loss"] = avg_loss
    return metrics


def train(cfg):
    set_seed(cfg["random_seed"])
    device = get_device(cfg)
    print(f"\nDevice: {device}")

    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["log_dir"], exist_ok=True)

    
    print("\nLoading dataset...")                # Data
    train_loader, val_loader, test_loader, class_weights = build_datasets(cfg)

    
    print("\nBuilding model...")                   #Model
    model = ViTMultispectral(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,} | Trainable: {trainable:,}")

    
    if class_weights is not None:                  # Loss
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg.get("label_smoothing", 0.0),
    )

    
    optimizer = build_optimizer(model, cfg)                  # Optimizer/scheduler
    step_scheduler, plateau_scheduler = build_scheduler(
        optimizer, cfg, steps_per_epoch=len(train_loader)
    )

    
    start_epoch = 1                                    # Resume
    if cfg.get("resume_checkpoint"):
        ckpt = torch.load(cfg["resume_checkpoint"], map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {ckpt['epoch']}")

    
    metric_key = cfg["early_stopping_metric"]                   #Early stopping
    mode = "min" if "loss" in metric_key else "max"
    early_stopper = EarlyStopping(
        patience=cfg["early_stopping_patience"],
        metric=metric_key, mode=mode
    )

    
    history = {"train": [], "val": []}                         # History
    best_ckpt = os.path.join(cfg["checkpoint_dir"], "best_model.pth")

    print("\n" + "=" * 60)
    print("Training started")
    print("=" * 60)

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        print(f"\n── Epoch {epoch}/{cfg['epochs']} ──────────────────────")

        
        if cfg.get("freeze_backbone") and epoch == cfg.get("unfreeze_epoch", 999):   # Unfreezing after epochs
            model.unfreeze_backbone()
           
            optimizer = build_optimizer(model, cfg)                # Rebuild optimizer with all params
            step_scheduler, plateau_scheduler = build_scheduler(
                optimizer, cfg, steps_per_epoch=len(train_loader)
            )

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer,
            step_scheduler, device, cfg, epoch
        )
        val_metrics = evaluate(model, val_loader, criterion, device, prefix="val")

        
        if plateau_scheduler is not None:
            plateau_scheduler.step(val_metrics["val_loss"])

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        #  Print summary 
        print(f"\n  Train → loss={train_metrics['train_loss']:.4f} "
              f"acc={train_metrics['train_acc']:.4f} "
              f"f1={train_metrics['train_f1_macro']:.4f}")
        print(f"  Val   → loss={val_metrics['val_loss']:.4f} "
              f"acc={val_metrics['val_acc']:.4f} "
              f"f1={val_metrics['val_f1_macro']:.4f}")

        # Per class val F1 
        f1s = val_metrics["val_f1_per_class"]
        for cls_name, f1 in zip(CLASSES, f1s):
            print(f"    {cls_name:<25} F1={f1:.4f}")

        #  Checkpoint 
        val_key_value = val_metrics.get(metric_key.replace("val_f1", "val_f1_macro"), 0)
        val_metrics_for_stopper = {metric_key: val_key_value}
        is_best = early_stopper.step(val_metrics_for_stopper)

        if is_best or not cfg["save_best_only"]:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "cfg": cfg,
            }, best_ckpt if (is_best and cfg["save_best_only"]) else
               os.path.join(cfg["checkpoint_dir"], f"epoch_{epoch:03d}.pth"))
            if is_best:
                print(f"  ✓ New best checkpoint saved ({metric_key}={val_key_value:.4f})")

        if early_stopper.stop:
            print(f"\nEarly stopping triggered at epoch {epoch}.")
            break

    #  Test evaluation 
    print("\n" + "=" * 60)
    print("Loading best model for final test evaluation...")
    best = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(best["model"])

    test_metrics = evaluate(model, test_loader, criterion, device, prefix="test")
    print(f"\nTest → loss={test_metrics['test_loss']:.4f} "
          f"acc={test_metrics['test_acc']:.4f} "
          f"f1={test_metrics['test_f1_macro']:.4f}")
    print("\nClassification Report:")
    print(test_metrics["test_report"])
    print("\nConfusion Matrix:")
    print(test_metrics["test_confusion_matrix"])

    return model, history, test_metrics



#  ENTRY POINT


if __name__ == "__main__":
    # To recompute band statistics before training
     from pathlib import Path
     all_tifs = list(Path(CONFIG["data_dir"]).rglob("*.tif"))
     mean, std = compute_band_stats(all_tifs)
    

     model, history, test_metrics = train(CONFIG)


torch.save(model.state_dict(), "eurosat_vit_trained.pt")     #To save just weights

torch.save(model, "eurosat_vit_full.pt")               # To save the entire model object