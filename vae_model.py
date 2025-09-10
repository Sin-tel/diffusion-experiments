import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# generate diagonal gaussian random variables
class SampleGaussian(nn.Module):
    def __init__(self):
        super().__init__()
        self.unit_normal = torch.distributions.normal.Normal(0, 1)

    def forward(self, mu, logvar):
        sigma = torch.exp(0.5 * logvar)
        normal_samples = self.unit_normal.sample(mu.size()).to(mu.device)
        z = mu + sigma * normal_samples
        return z


class Block(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)

        self.norm1 = nn.GroupNorm(8, in_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)

        self.act = nn.SiLU()

        if in_ch == out_ch:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        skip = self.skip(x)

        x = self.conv1(self.act(self.norm1(x)))
        x = self.conv2(self.act(self.norm2(x)))

        return skip + x


class DownConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.pool1 = nn.AvgPool2d(kernel_size=2)
        self.conv_block = Block(in_ch, out_ch)

    def forward(self, x):
        x = self.conv_block(x)
        x = self.pool1(x)
        return x


class UpConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2)
        self.conv_block = Block(in_ch, out_ch)

    def forward(self, x):
        x = self.up(x)
        x = self.conv_block(x)
        return x


class Encoder(nn.Module):
    def __init__(self, ch, latent_dim, ch_in):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(ch_in, ch, kernel_size=3, stride=1, padding=1),
            DownConv(ch, ch * 2),
            Block(ch * 2, ch * 2),
            DownConv(ch * 2, ch * 4),
            Block(ch * 4, ch * 4),
        )
        self.l_mu = nn.Conv2d(ch * 4, latent_dim, kernel_size=1)
        self.l_logvar = nn.Conv2d(ch * 4, latent_dim, kernel_size=1)

    def forward(self, x):
        h = self.encoder(x)
        mu = self.l_mu(h)
        logvar = self.l_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, ch, latent_dim, ch_in):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Conv2d(latent_dim, ch * 4, kernel_size=1),
            Block(ch * 4, ch * 4),
            UpConv(ch * 4, ch * 2),
            Block(ch * 2, ch * 2),
            UpConv(ch * 2, ch),
            nn.Conv2d(ch, ch_in, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x):
        x = self.decoder(x)
        return x


class VAE(nn.Module):
    def __init__(self, ch=32, latent_dim=8, ch_in=3, data_mean=None, data_std=None):
        super().__init__()

        self.encoder = Encoder(ch, latent_dim, ch_in)
        self.decoder = Decoder(ch, latent_dim, ch_in)
        self.sampler = SampleGaussian()

        data_mean = torch.tensor(data_mean, dtype=torch.float32)
        data_std = torch.tensor(data_std, dtype=torch.float32)

        self.register_buffer("data_mean", data_mean)
        self.register_buffer("data_std", data_std)

    def encode(self, x, deterministic=False):
        x = (x - self.data_mean) / self.data_std
        mu, logvar = self.encoder(x)
        if deterministic:
            return mu
        else:
            z = self.sampler(mu, logvar)
            return z

    def decode(self, z):
        x_pred = self.decoder(z)
        x_pred = x_pred * self.data_std + self.data_mean
        return x_pred

    def forward(self, x):
        # Normalize
        x = (x - self.data_mean) / self.data_std

        mu, logvar = self.encoder(x)
        z = self.sampler(mu, logvar)
        x_pred = self.decoder(z)

        # Unnormalize
        x_pred = x_pred * self.data_std + self.data_mean
        return (mu, logvar, x_pred)


class LatentDataset(Dataset):
    def __init__(self, latents_file):
        data = torch.load(latents_file, weights_only=True)
        self.latents = data["latents"]
        self.labels = data["labels"]

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, idx):
        return self.latents[idx], self.labels[idx]
