import warnings
warnings.filterwarnings("ignore",
    message="Failed to load image Python extension",
    module="torchvision.io.image")
import vae
import torch
import matplotlib.pyplot as plt
import torchvision.utils as vutils
import numpy as np



def reproduce():
    seed_value = 42
    vae.set_seed(seed_value)
    latent_dim = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelVAE = vae.VAE256(latent_dim=latent_dim).to(device)

    model_path = 'vae_model_weights.pkl'
    modelVAE.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model weights loaded from {model_path}")

    modelVAE.eval()
    with torch.no_grad():
        z = torch.randn(8, latent_dim).to(device)
        generated_images = modelVAE.decode(z)

        grid = vutils.make_grid(generated_images, nrow=4, padding=2, normalize=True)

        np_grid = grid.cpu().numpy()
        plt.figure(figsize=(8, 8))
        plt.axis('off')
        plt.imshow(np.transpose(np_grid, (1, 2, 0)))
        plt.show()

if __name__ == "__main__":
    reproduce()

