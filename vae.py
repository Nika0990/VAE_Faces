import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.nn import functional as F
import os
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torchvision.utils as vutils
import numpy as np
import random
import time


def set_seed(seed_value=42):
    torch.manual_seed(seed_value)
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class VAE256(nn.Module):
    def __init__(self, image_channels=3, latent_dim=20):
        super(VAE256, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(image_channels, 32, kernel_size=4, stride=2, padding=1),  # [batch, 32, 128, 128]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # [batch, 64, 64, 64]
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # [batch, 128, 32, 32]
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # [batch, 256, 16, 16]
            nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),  # [batch, 512, 8, 8]
            nn.ReLU(),
            nn.Flatten(),  # [batch, 32768]
        )

        self.fc_mu = nn.Linear(32768, latent_dim)
        self.fc_var = nn.Linear(32768, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, 32768)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),  # [batch, 256, 16, 16]
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # [batch, 128, 32, 32]
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # [batch, 64, 64, 64]
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # [batch, 32, 128, 128]
            nn.ReLU(),
            nn.ConvTranspose2d(32, image_channels, kernel_size=4, stride=2, padding=1),  # [batch, 3, 256, 256]
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_var(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        z = self.decoder_input(z)
        z = z.view(-1, 512, 8, 8)
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


class CustomImageDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.img_names = os.listdir(img_dir)

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image


def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD, BCE, KLD


def train(model, optimizer, epochs, dataloader, device):
    model.train()
    train_loss = 0
    total_BCE = 0
    total_KLD = 0
    start_time = time.time()

    for batch_idx, data in enumerate(dataloader):
        data = data.to(device)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data)
        loss, BCE, KLD = loss_function(recon_batch, data, mu, logvar)
        loss.backward()
        train_loss += loss.item()
        total_BCE += BCE.item()
        total_KLD += KLD.item()
        optimizer.step()
        if batch_idx % 10 == 0:
                 print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                     epochs, batch_idx * len(data), len(dataloader.dataset),
                            100. * batch_idx / len(dataloader), loss.item() / len(data)))

    epoch_duration = time.time() - start_time
    average_loss = train_loss / len(dataloader.dataset)
    average_BCE = total_BCE / len(dataloader.dataset)
    average_KLD = total_KLD / len(dataloader.dataset)

    print(f'====> Epoch: {epochs} Average loss: {average_loss:.4f}, Duration: {epoch_duration:.2f} seconds')
    return average_loss, average_BCE, average_KLD, epoch_duration


def save_generated_images(model, device, num_images=100, latent_dim=20, output_dir='output'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model.eval()
    with torch.no_grad():
        for i in range(num_images):
            z = torch.randn(1, latent_dim).to(device)
            generated_image = model.decode(z)
            generated_image = generated_image.detach().cpu()
            vutils.save_image(generated_image, os.path.join(output_dir, f'generated_image_{i + 1:03d}.png'))
    print(f"Generated {num_images} images and saved them to '{output_dir}'.")


def plot_losses(times, BCE_losses, KLD_losses, filename='training_losses.png'):
    plt.figure(figsize=(10, 5))
    epoch_timestamps = np.cumsum(times)
    plt.plot(epoch_timestamps, BCE_losses, label='Reconstruction Loss (BCE)')
    plt.plot(epoch_timestamps, KLD_losses, label='KL Divergence')
    plt.title('Training Convergence')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(filename)
    plt.show()
    print(f"Plot saved as {filename}")


def save_latent_grid(model, device, dim1, dim2, grid_size=10, latent_dim=20, z_range=2.0, output_dir='grids'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    model.eval()
    with torch.no_grad():
        grid_x = torch.linspace(-z_range, z_range, grid_size)
        grid_y = torch.linspace(-z_range, z_range, grid_size)
        grid_images = []

        for i, xi in enumerate(grid_x):
            for j, yi in enumerate(grid_y):
                z = torch.zeros(1, latent_dim).to(device)
                z[0, dim1] = xi
                z[0, dim2] = yi
                generated_image = model.decode(z)
                grid_images.append(generated_image)

        grid_images = torch.cat(grid_images, dim=0)
        grid = vutils.make_grid(grid_images, nrow=grid_size, padding=2, normalize=True)

        np_img = np.transpose(grid.cpu().numpy(), (1, 2, 0))

        plt.imsave(os.path.join(output_dir, f'grid_{dim1}_{dim2}.png'), np_img)

    print(f"Saved grid image for dimensions {dim1} and {dim2} in '{output_dir}' directory.")


def run_from_scratch():
    seed_value = 42
    set_seed(seed_value)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    batch_size = 64
    latent_dim = 10
    num_epochs = 2

    img_dir = 'img_align_celeba'
    train_dataset = CustomImageDataset(img_dir=img_dir, transform=transform)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelVAE = VAE256(latent_dim=latent_dim).to(device)
    optimizer = optim.Adam(modelVAE.parameters(), lr=1e-4)

    BCE_losses = []
    KLD_losses = []
    times = []

    for epoch in range(1, num_epochs + 1):
        avg_loss, avg_BCE, avg_KLD, epoch_duration = train(modelVAE, optimizer, epoch, train_dataloader, device)
        BCE_losses.append(avg_BCE)
        KLD_losses.append(avg_KLD)
        times.append(epoch_duration)

    model_path = 'vae_model_weights.pkl'
    torch.save(modelVAE.state_dict(), model_path)
    print(f"Model weights saved to {model_path}")

    plot_name = f"{num_epochs} epochs, {latent_dim} latent dimensions.png"
    plot_losses(times, BCE_losses, KLD_losses, filename=plot_name)

    out_dir = f"{num_epochs} epochs, {latent_dim} latent dimensions"
    save_generated_images(modelVAE, device, num_images=100, latent_dim=latent_dim, output_dir=out_dir)

    grid_dir = f'grid {num_epochs} epochs, {latent_dim} latent dim'
    for i in range(0, latent_dim, 2):
        save_latent_grid(modelVAE, device, i, i + 1,latent_dim=latent_dim, output_dir=grid_dir)


def generate_from_pretrained():
    seed_value = 42
    set_seed(seed_value)
    latent_dim = 12
    num_epochs = 5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelVAE = VAE256(latent_dim=latent_dim).to(device)

    model_path = 'vae_model_weights.pkl'
    modelVAE.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model weights loaded from {model_path}")

    out_dir = f"{num_epochs} epochs, {latent_dim} latent dimensions"

    save_generated_images(modelVAE, device, num_images=100, latent_dim=latent_dim, output_dir=out_dir)


def get_grids_from_pretrained():
    seed_value = 42
    set_seed(seed_value)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    batch_size = 64
    latent_dim = 10

    img_dir = 'img_align_celeba'
    train_dataset = CustomImageDataset(img_dir=img_dir, transform=transform)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelVAE = VAE256(latent_dim=latent_dim).to(device)

    model_path = 'vae_model_weights.pkl'
    modelVAE.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model weights loaded from {model_path}")

    grid_dir = f'grid {2} epochs, {latent_dim} latent dim'
    for i in range(0, latent_dim, 2):
        save_latent_grid(modelVAE, device, i, i + 1, latent_dim=latent_dim, output_dir=grid_dir)



#run_from_scratch()
#generate_from_pretrained()
#get_grids_from_pretrained()
