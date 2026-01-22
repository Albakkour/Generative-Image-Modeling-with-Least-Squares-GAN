# LSGAN implementation with FID evaluation on custom emoji dataset

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np
import os
from tqdm import tqdm
from torchvision.utils import save_image
from fid import fid
from datasets import load_dataset

# Load dataset from HuggingFace
raw_dataset = load_dataset("Norod78/microsoft-fluentui-emoji-512-whitebg")

# Transformations (RGB, normaliserat till [-1, 1])
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def transform_dataset(dataset):
    class CustomDataset(torch.utils.data.Dataset):
        def __init__(self, data, transform):
            self.data = data
            self.transform = transform
        def __len__(self):
            return len(self.data)
        def __getitem__(self, idx):
            image = self.data[idx]['image']
            image = self.transform(image)
            return image, 0
    return CustomDataset(dataset, transform)

train_dataset = transform_dataset(raw_dataset['train'])
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, 4, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

# Generator
class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, 4, 1, 0),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)

# Weight initialization
def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.BatchNorm2d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)

# Training loop with FID evaluation and final image grid
def train_gan(epochs=41, latent_dim=100, save_interval=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = Generator(latent_dim).to(device)
    discriminator = Discriminator().to(device)
    generator.apply(weights_init)
    discriminator.apply(weights_init)

    optimizer_G = optim.Adam(generator.parameters(), lr=0.0002)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0001)
    criterion = nn.MSELoss()

    os.makedirs("images", exist_ok=True)
    os.makedirs("weights", exist_ok=True)

    for epoch in range(epochs):
        for i, (imgs, _) in enumerate(train_loader):
            real = imgs.to(device)
            valid = torch.ones((imgs.size(0), 1, 1, 1), device=device)
            fake = torch.zeros((imgs.size(0), 1, 1, 1), device=device)

            # Train Generator
            z = torch.randn(imgs.size(0), latent_dim, 1, 1, device=device)
            gen_imgs = generator(z)
            optimizer_G.zero_grad()
            loss_G = criterion(discriminator(gen_imgs), valid)
            loss_G.backward()
            optimizer_G.step()

            # Train Discriminator
            optimizer_D.zero_grad()
            real_loss = criterion(discriminator(real), valid)
            fake_loss = criterion(discriminator(gen_imgs.detach()), fake)
            loss_D = 0.5 * (real_loss + fake_loss)
            loss_D.backward()
            optimizer_D.step()

            if i % save_interval == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {i}, Loss D: {loss_D.item():.4f}, Loss G: {loss_G.item():.4f}")
                save_image(gen_imgs[:32], f"images/generated_{epoch}_{i}.png", nrow=8, normalize=True)

        torch.save(generator.state_dict(), f"weights/generator_epoch_{epoch}.pth")
        torch.save(discriminator.state_dict(), f"weights/discriminator_epoch_{epoch}.pth")

        # FID Evaluation
        real_data_iter = (b[0] for b in train_loader)
        def gen_fake():
            total = 0
            for imgs, _ in train_loader:
                if total + imgs.size(0) > len(train_dataset):
                    break
                z = torch.randn(imgs.size(0), latent_dim, 1, 1, device=device)
                total += imgs.size(0)
                yield generator(z).detach()
        score = fid(real_data_iter, gen_fake(), device)
        print(f"FID at epoch {epoch}: {score:.2f}")
        with open("fid_scores_customdata.txt", "a") as f:
            f.write(f"Epoch {epoch}: FID = {score:.2f}\n")

    # Generate and save final image grid
    z = torch.randn(32, latent_dim, 1, 1, device=device)
    final_imgs = generator(z)
    save_image(final_imgs, "images/sample_grid_part2-newdata.png", nrow=8, normalize=True)
    print("Generated sample grid saved as 'images/sample_grid_part2-newdata.png'")

train_gan()
