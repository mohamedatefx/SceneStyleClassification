import os
import copy
import math
import random
from pathlib import Path


import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torchvision
from torchvision import datasets, transforms, models
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torch.utils.data import Dataset, DataLoader, random_split, TensorDataset, Subset
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score




SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)




if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))




# ==============================
# 1. SET DATA PATH
# ==============================
data_dir = r"D:\sem4\ai\cse-281-spring-26-scene-style-classification\StyleClassificationIndoors\StyleClassificationIndoors\train"
Class_Mapping_Path = r"D:\sem4\ai\cse-281-spring-26-scene-style-classification\StyleClassificationIndoors\StyleClassificationIndoors\class_mapping.txt"
test_data_path = r"D:\sem4\ai\cse-281-spring-26-scene-style-classification\StyleClassificationIndoors\StyleClassificationIndoors\test"




# ==============================
# 2. CHECK DATASET STRUCTURE
# ==============================
print("Folders in dataset:", os.listdir(data_dir))
class_to_id = {}




with open(Class_Mapping_Path, "r") as file:
    for line in file:
        line = line.strip()


        if line == "":
            continue


        class_name, class_id = line.split(":")
        class_name = class_name.strip()
        class_id   = int(class_id.strip())


        class_to_id[class_name] = class_id




id_to_class = {v: k for k, v in class_to_id.items()}




print("Class to ID mapping:")
for class_name, class_id in class_to_id.items():
    print(class_name, "->", class_id)




num_classes = len(class_to_id)
print("\nNumber of classes:", num_classes)




# ==============================
# 3. DEFINE TRANSFORMS
# ==============================
image_size = 224
batch_size = 16   # 16 is safer for ViT on Kaggle GPU




train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2),   # occlusion robustness
])




test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])




# ==============================
# 4. LOAD DATASET
# ==============================
stats = {"corrupted": 0, "grayscale_palette": 0, "valid": 0}




def check_and_count_invalid(path):
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            if img.mode in ['L', 'P']:
                stats["grayscale_palette"] += 1
                return False
            img.convert('RGB')
        stats["valid"] += 1
        return True
    except:
        stats["corrupted"] += 1
        return False




train_path   = data_dir
full_dataset = datasets.ImageFolder(
    root=train_path,
    transform=train_transforms,
    is_valid_file=check_and_count_invalid
)




print("Dataset stats:", stats)




# ==============================
# 5. CHECK CLASS DISTRIBUTION
# ==============================
labels_all = [label for _, label in full_dataset]
print("\nClass distribution:", Counter(labels_all))




# ==============================
# 6. SPLIT DATASET
# ==============================
train_full_dataset = datasets.ImageFolder(root=train_path, transform=train_transforms, is_valid_file=check_and_count_invalid)
val_full_dataset   = datasets.ImageFolder(root=train_path, transform=test_transforms,  is_valid_file=check_and_count_invalid)




indices = np.arange(len(train_full_dataset))
targets = train_full_dataset.targets




train_indices, val_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=SEED,
    stratify=targets
)




train_dataset = Subset(train_full_dataset, train_indices)  # augmented version
val_dataset   = Subset(val_full_dataset,   val_indices)    # clean version




# ==============================
# 7. CREATE DATALOADERS
# ==============================
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=0, drop_last=True)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)




print("Training images:",   len(train_dataset))
print("Validation images:", len(val_dataset))




# ==============================
# 8. ViT-BASE/16 MODEL FROM SCRATCH
# ==============================


# ── 8a. Patch Embedding ───────────────────────────────────────────────────────
class PatchEmbedding(nn.Module):
    """
    Splits image into 16x16 patches and projects each to embed_dim using Conv2d.
    Input : (B, 3, 224, 224)
    Output: (B, 196, 768)
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        assert img_size % patch_size == 0
        self.num_patches = (img_size // patch_size) ** 2          # 196
        self.projection  = nn.Conv2d(in_channels, embed_dim,
                                     kernel_size=patch_size, stride=patch_size)


    def forward(self, x):
        x = self.projection(x)   # (B, 768, 14, 14)
        x = x.flatten(2)         # (B, 768, 196)
        x = x.transpose(1, 2)    # (B, 196, 768)
        return x




# ── 8b. Multi-Head Self-Attention ─────────────────────────────────────────────
class MultiHeadSelfAttention(nn.Module):
    """
    Scaled dot-product multi-head attention with fused QKV projection.
    Input / Output: (B, seq_len, embed_dim)
    """
    def __init__(self, embed_dim=768, num_heads=12, attn_dropout=0.0, proj_dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = self.head_dim ** -0.5


        self.qkv       = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj      = nn.Linear(embed_dim, embed_dim,     bias=True)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)


    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)


        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)


        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x




# ── 8c. MLP Block ─────────────────────────────────────────────────────────────
class MLP(nn.Module):
    """Two-layer feed-forward network with GELU (hidden = 768 x 4 = 3072)."""
    def __init__(self, embed_dim=768, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.fc1  = nn.Linear(embed_dim, hidden)
        self.act  = nn.GELU()
        self.fc2  = nn.Linear(hidden, embed_dim)
        self.drop = nn.Dropout(dropout)


    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x




# ── 8d. Transformer Encoder Block ────────────────────────────────────────────
class TransformerBlock(nn.Module):
    """Pre-norm residual block: x += MHSA(LN(x)),  x += MLP(LN(x))"""
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0,
                 dropout=0.1, attn_dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn  = MultiHeadSelfAttention(embed_dim, num_heads, attn_dropout, dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp   = MLP(embed_dim, mlp_ratio, dropout)


    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x




# ── 8e. Full Vision Transformer ───────────────────────────────────────────────
class VisionTransformer(nn.Module):
    """
    ViT-Base/16 assembled from scratch.
    Token sequence: [CLS, patch_1, ..., patch_196]  -> length 197
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 num_classes=17, embed_dim=768, depth=12, num_heads=12,
                 mlp_ratio=4.0, dropout=0.1, attn_dropout=0.0):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches      = self.patch_embed.num_patches


        self.cls_token   = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed   = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop    = nn.Dropout(dropout)


        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout, attn_dropout)
            for _ in range(depth)
        ])


        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)


        self._init_weights()


    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


    def forward(self, x):
        B = x.size(0)
        x   = self.patch_embed(x)                        # (B, 196, 768)
        cls = self.cls_token.expand(B, -1, -1)           # (B,   1, 768)
        x   = torch.cat([cls, x], dim=1)                 # (B, 197, 768)
        x   = self.pos_drop(x + self.pos_embed)
        x   = self.blocks(x)                             # (B, 197, 768)
        x   = self.norm(x)
        return self.head(x[:, 0])                        # CLS token -> logits




# ── 8f. Weight Transplantation ────────────────────────────────────────────────
def load_pretrained_weights(custom_model):
    """
    Downloads ViT-B/16 (ImageNet-1k) from torchvision and transplants ALL
    backbone weights into custom_model. The 17-class head is left random.
    """
    print("[INFO] Downloading pretrained ViT-B/16 weights ...")
    tv_sd  = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).state_dict()
    our_sd = custom_model.state_dict()
    new_sd = copy.deepcopy(our_sd)


    def copy_param(src, dst):
        if src in tv_sd and dst in our_sd:
            assert tv_sd[src].shape == our_sd[dst].shape, \
                f"Shape mismatch {src}{tv_sd[src].shape} vs {dst}{our_sd[dst].shape}"
            new_sd[dst] = tv_sd[src].clone()
        else:
            print(f"  [WARN] Missing key: {src if src not in tv_sd else dst}")


    # Global tokens & patch projection
    copy_param("class_token",           "cls_token")
    copy_param("encoder.pos_embedding", "pos_embed")
    copy_param("conv_proj.weight",      "patch_embed.projection.weight")
    copy_param("conv_proj.bias",        "patch_embed.projection.bias")


    # 12 Transformer blocks
    for i in range(12):
        tv  = f"encoder.layers.encoder_layer_{i}"
        our = f"blocks.{i}"


        copy_param(f"{tv}.ln_1.weight",                   f"{our}.norm1.weight")
        copy_param(f"{tv}.ln_1.bias",                     f"{our}.norm1.bias")
        copy_param(f"{tv}.ln_2.weight",                   f"{our}.norm2.weight")
        copy_param(f"{tv}.ln_2.bias",                     f"{our}.norm2.bias")
        copy_param(f"{tv}.self_attention.in_proj_weight",  f"{our}.attn.qkv.weight")
        copy_param(f"{tv}.self_attention.in_proj_bias",    f"{our}.attn.qkv.bias")
        copy_param(f"{tv}.self_attention.out_proj.weight", f"{our}.attn.proj.weight")
        copy_param(f"{tv}.self_attention.out_proj.bias",   f"{our}.attn.proj.bias")


        # MLP — try both naming conventions (differs by torchvision version)
        if f"{tv}.mlp.0.weight" in tv_sd:
            copy_param(f"{tv}.mlp.0.weight", f"{our}.mlp.fc1.weight")
            copy_param(f"{tv}.mlp.0.bias",   f"{our}.mlp.fc1.bias")
            copy_param(f"{tv}.mlp.3.weight", f"{our}.mlp.fc2.weight")
            copy_param(f"{tv}.mlp.3.bias",   f"{our}.mlp.fc2.bias")
        else:
            copy_param(f"{tv}.mlp.linear_1.weight", f"{our}.mlp.fc1.weight")
            copy_param(f"{tv}.mlp.linear_1.bias",   f"{our}.mlp.fc1.bias")
            copy_param(f"{tv}.mlp.linear_2.weight", f"{our}.mlp.fc2.weight")
            copy_param(f"{tv}.mlp.linear_2.bias",   f"{our}.mlp.fc2.bias")


    # Final LayerNorm
    copy_param("encoder.ln.weight", "norm.weight")
    copy_param("encoder.ln.bias",   "norm.bias")


    print("[INFO] Head weights skipped (17-class head stays random).")
    custom_model.load_state_dict(new_sd)
    print("[INFO] Weight transplantation complete ✓")
    return custom_model




# ── Kaggle test dataset ───────────────────────────────────────────────────────
class KaggleTestDataset(Dataset):
    def __init__(self, main_dir, transform):
        self.main_dir  = main_dir
        self.transform = transform
        self.all_imgs  = sorted(os.listdir(main_dir))


        self.test_stats = {
            "total_files":       len(self.all_imgs),
            "corrupted":         0,
            "grayscale_palette": 0,
            "too_small":         0,
            "valid":             0
        }


    def __len__(self):
        return len(self.all_imgs)


    def __getitem__(self, idx):
        img_name = self.all_imgs[idx]
        img_loc  = os.path.join(self.main_dir, img_name)


        try:
            with Image.open(img_loc) as img:
                if img.mode in ['L', 'P']:
                    self.test_stats["grayscale_palette"] += 1
                    image = img.convert("RGB")
                else:
                    image = img.convert("RGB")


                w, h = img.size
                if w < 64 or h < 64:
                    self.test_stats["too_small"] += 1


                self.test_stats["valid"] += 1


        except Exception:
            self.test_stats["corrupted"] += 1
            image = Image.new('RGB', (224, 224), color=(0, 0, 0))


        return self.transform(image), img_name




# ==============================
# 9. BUILD MODEL
# ==============================
model = VisionTransformer(num_classes=17)
model = load_pretrained_weights(model)
model = model.to(device)


total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params: {total_params/1e6:.1f}M | Trainable: {trainable_params/1e6:.1f}M")




# ==============================
# 10. TRAINING FUNCTIONS
# ==============================
def train_one_epoch_classification(model, dataloader, criterion, optimizer, scheduler, device):
    model.train()


    total_loss          = 0.0
    correct_predictions = 0
    total_samples       = 0


    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)


        optimizer.zero_grad()


        outputs = model(images)
        loss    = criterion(outputs, labels)


        loss.backward()


        # Gradient clipping — important for ViT stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)


        optimizer.step()
        scheduler.step()   # cosine scheduler steps every batch


        total_loss          += loss.item() * images.size(0)
        predicted_labels     = outputs.argmax(dim=1)
        correct_predictions += (predicted_labels == labels).sum().item()
        total_samples       += labels.size(0)


    average_loss = total_loss / total_samples
    accuracy     = correct_predictions / total_samples


    return average_loss, accuracy




def validate_model(model, dataloader, criterion, device):
    model.eval()


    total_loss          = 0.0
    correct_predictions = 0
    total_samples       = 0


    all_preds  = []
    all_labels = []


    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)


            outputs = model(images)
            loss    = criterion(outputs, labels)


            total_loss          += loss.item() * images.size(0)
            predicted_labels     = outputs.argmax(dim=1)
            correct_predictions += (predicted_labels == labels).sum().item()
            total_samples       += labels.size(0)


            all_preds.extend(predicted_labels.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())


    average_loss = total_loss / total_samples
    accuracy     = correct_predictions / total_samples


    return average_loss, accuracy, all_preds, all_labels




# ==============================
# 11. INITIALIZE MODEL & TOOLS
# ==============================
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)


# Parameter Groups
head_params = list(model.head.parameters())
backbone_params = [p for p in model.parameters() if id(p) not in {id(param) for param in head_params}]


# Lowered backbone LR; ViT needs a gentle start
optimizer = optim.AdamW([
    {"params": backbone_params, "lr": 5e-5},  
    {"params": head_params,      "lr": 5e-4},
], weight_decay=0.05)


num_epochs = 20


# Use a Cosine Annealing with a Linear Warmup (Manual step logic)
# This prevents the "36% plateau" by letting the head stabilize before the backbone moves
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)


best_val_acc = 0.0
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}




# ==============================
# Early Stopping
# ==============================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        """
        patience  : epochs to wait after last improvement.
        min_delta : minimum change to count as improvement.
        """
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = None
        self.early_stop = False


    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter   = 0




# ==============================
# 12. THE MAIN LOOP
# ==============================


early_stopper = EarlyStopping(patience=7, min_delta=0.001)


for epoch in range(num_epochs):
    train_loss, train_acc = train_one_epoch_classification(
        model, train_loader, criterion, optimizer, scheduler, device
    )


    val_loss, val_acc, _, _ = validate_model(
        model, val_loader, criterion, device
    )


    # --- SAVE BEST MODEL VERSION ---
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        # Save to disk immediately
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, "vit_indoor_style_best.pt")
        print(f" New Best Val Acc: {val_acc*100:.2f}%! Model saved.")


    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)


    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")
    print("-" * 30)


    early_stopper(val_loss)
    if early_stopper.early_stop:
        print(f"Early stopping triggered at epoch {epoch+1}.")
        break




# ==============================
# 13. PLOT RESULTS
# ==============================
plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)
plt.plot(history['train_acc'], label='Train Accuracy')
plt.plot(history['val_acc'],   label='Val Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'],   label='Val Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.legend()


plt.show()




# ==============================
# 14. KAGGLE SUBMISSION
# ==============================
test_data          = KaggleTestDataset(test_data_path, transform=test_transforms)
test_loader_kaggle = DataLoader(test_data, batch_size=batch_size, shuffle=False)




model.eval()
submission_data = []




print("Generating predictions for Kaggle...")
with torch.no_grad():
    for imgs, filenames in test_loader_kaggle:
        imgs    = imgs.to(device)
        outputs = model(imgs)


        predictions = torch.argmax(outputs, dim=1)


        for i in range(len(filenames)):
            submission_data.append({
                "ImageName":  filenames[i],
                "ClassLabel": predictions[i].item()
            })




results = test_data.test_stats




print("\n" + "="*30)
print("TEST SET DIAGNOSTIC REPORT")
print("="*30)
print(f"Total files found:         {results['total_files']}")
print(f"Successfully processed:    {results['valid']}")
print(f"Corrupted (Unreadable):    {results['corrupted']}")
print(f"Non-RGB (L or P mode):     {results['grayscale_palette']}")
print(f"Low Resolution (<64px):    {results['too_small']}")
print("-" * 30)
print("Note: Corrupted images were replaced with black tensors for submission.")
print("="*30)


submission_df = pd.DataFrame(submission_data)
submission_df.to_csv("submission.csv", index=False)
print("Submission file saved as 'submission.csv'!")




# ==============================
# 15. FINAL EVALUATION (FIX)
# ==============================
# 1. Load the best saved checkpoint
print("Loading best model for final evaluation...")
checkpoint = torch.load("vit_indoor_style_best.pt")
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)


# 2. Run validation one last time to get the actual labels and predictions
_, _, val_predictions, val_labels = validate_model(model, val_loader, criterion, device)


# 3. Now run your Confusion Matrix code
cm = confusion_matrix(val_labels, val_predictions)
class_names = [id_to_class[i] for i in range(num_classes)]


plt.figure(figsize=(12, 10))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix (Best Model)")
plt.colorbar()


tick_marks = np.arange(num_classes)
plt.xticks(tick_marks, class_names, rotation=45, ha="right")
plt.yticks(tick_marks, class_names)


# Add text annotations
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                 color="white" if cm[i, j] > cm.max()/2. else "black")


plt.ylabel('True Style')
plt.xlabel('Predicted Style')
plt.tight_layout()
plt.show()
