# train.py

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from model import UNet
import lpips


class WatermarkDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.watermarked = sorted(os.listdir(os.path.join(root, "watermark")))
        self.clean = sorted(os.listdir(os.path.join(root, "no-watermark")))
        self.masks = sorted(os.listdir(os.path.join(root, "masks")))

        # Image transforms (with augmentation)
        self.img_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor()
        ])

        # Mask transforms (NO augmentation)
        self.mask_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.watermarked)

    def __getitem__(self, idx):
        w_img = Image.open(
            os.path.join(self.root, "watermark", self.watermarked[idx])
        ).convert("RGB")

        c_img = Image.open(
            os.path.join(self.root, "no-watermark", self.clean[idx])
        ).convert("RGB")

        m_img = Image.open(
            os.path.join(self.root, "masks", self.masks[idx])
        ).convert("L")

        w_img = self.img_transform(w_img)
        c_img = self.img_transform(c_img)
        m_img = self.mask_transform(m_img)

        # binarize mask
        m_img = (m_img > 0.5).float()

        input_img = torch.cat([w_img, m_img], dim=0)  # 4 channels
        return input_img, c_img, m_img


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    lpips_loss = lpips.LPIPS(net="vgg").to(device)

    dataset = WatermarkDataset("train")
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    num_epochs = 50
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0

        for input_img, clean_img, mask in tqdm(
            loader, desc=f"Epoch {epoch+1}/{num_epochs}"
        ):
            input_img = input_img.to(device)
            clean_img = clean_img.to(device)
            mask = mask.to(device)

            out = model(input_img)

            # --- MASKED LOSSES ---
            mse = ((out - clean_img) ** 2) * mask
            mse_loss = mse.sum() / (mask.sum() + 1e-8)

            lp = lpips_loss(out, clean_img)
            lp = lp * mask
            lp_loss = lp.sum() / (mask.sum() + 1e-8)

            loss = 0.3 * mse_loss + 0.7 * lp_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch+1} Avg Loss: {epoch_loss / len(loader):.4f}")

    torch.save(model.state_dict(), "watermark_remover.pth")


if __name__ == "__main__":
    train()
