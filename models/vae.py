import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvVAE(nn.Module):
    """
    Convolutional Variational Autoencoder (Conv-VAE) for 64x64x3 RGB observations.
    Compresses visual inputs into a continuous latent space z in R^latent_dim.
    """
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 64x64x3 -> 4x4x256
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # -> 32x32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # -> 16x16x64
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # -> 8x8x128
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),# -> 4x4x256
            nn.ReLU(inplace=True),
        )

        self.fc_enc = nn.Linear(256 * 4 * 4, 256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # Decoder: z in R^latent_dim -> 64x64x3
        self.fc_dec1 = nn.Linear(latent_dim, 256)
        self.fc_dec2 = nn.Linear(256, 256 * 4 * 4)

        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # -> 8x8x128
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # -> 16x16x64
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # -> 32x32x32
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # -> 64x64x3
            nn.Sigmoid(),  # Pixel values in [0, 1]
        )

    def encode(self, x):
        """Encodes image tensor (B, 3, 64, 64) -> (mu, logvar)."""
        h = self.encoder_conv(x)
        h = h.flatten(start_dim=1)
        h = F.relu(self.fc_enc(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = mu + sigma * eps."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # Deterministic evaluation uses the mean

    def decode(self, z):
        """Decodes latent vector (B, latent_dim) -> (B, 3, 64, 64)."""
        h = F.relu(self.fc_dec1(z))
        h = F.relu(self.fc_dec2(h))
        h = h.view(-1, 256, 4, 4)
        return self.decoder_conv(h)

    def forward(self, x):
        """Forward pass: returns reconstructed_x, mu, logvar, z."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar, z

    def loss_function(self, recon_x, x, mu, logvar, beta=1e-4):
        """
        Computes VAE loss = Reconstruction Loss (MSE) + beta * KL Divergence.
        """
        recon_loss = F.mse_loss(recon_x, x, reduction="sum") / x.size(0)
        # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        total_loss = recon_loss + beta * kl_div
        return total_loss, recon_loss, kl_div
