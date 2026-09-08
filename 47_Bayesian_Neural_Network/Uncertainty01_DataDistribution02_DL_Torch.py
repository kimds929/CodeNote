import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from tqdm.auto import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

################################################################################################################
# 1차원 Dataset 생성1 ------------------------------------------------------------
sample_size=200
group_size = 3
mu_list = np.random.rand(group_size)*8 -4
sigma_list = np.random.rand(group_size)*0.5

data_sample = []
for mu, sigma in zip(mu_list, sigma_list):
    data_sample.append(np.random.normal(loc=mu, scale=sigma, size=sample_size))

plt.hist(data_sample, bins=30)
plt.show()

data_np_cat = np.stack(data_sample).reshape(-1,1)
samples_X = torch.FloatTensor(data_np_cat)

# visualize
plt.hist(samples_X.ravel(), bins=50, color='skyblue', edgecolor='gray', alpha=0.5)
plt.show()



# 1차원 Dataset 생성2 ------------------------------------------------------------
# 1. True Distribution (Mixture of Gaussians)
def get_true_samples(n):
    # -3과 3에 봉우리가 있는 혼합 분포
    m = torch.distributions.Categorical(torch.tensor([0.5, 0.5]))
    comps = torch.distributions.Normal(torch.tensor([-3.0, 3.0]), torch.tensor([1.0, 1.0]))
    data = torch.distributions.MixtureSameFamily(m, comps)
    return data.sample((n, 1))

# 실제 PDF 계산 (시각화용)
def true_pdf(x):
    return 0.5 * (1/np.sqrt(2*np.pi)) * (np.exp(-0.5*(x+3)**2) + np.exp(-0.5*(x-3)**2))

# dataset
datasize = 500
samples_X = get_true_samples(datasize)

samples_truepdf = true_pdf(samples_X)
idx = torch.argsort(samples_X, axis=0).ravel()


# visualize
plt.hist(samples_X.ravel(), bins=50, color='skyblue', edgecolor='gray', alpha=0.5)
ax = plt.twinx()
ax.plot(samples_X.ravel()[idx], samples_truepdf.ravel()[idx])
plt.show()


# Dataset & DataLoader #################################################################
from torch.utils.data import TensorDataset, DataLoader

data_torch = torch.FloatTensor(samples_X)
dataset = TensorDataset(data_torch)
train_loader = DataLoader(dataset, shuffle=True, batch_size=128)

for batch in train_loader:
    break



################################################################################################################
# 2. 모델 정의 (Energy-Based Model)
# log q(x) = -E(x) - log Z (여기서 E가 신경망)
class EnergyNet(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Softplus(), # 매끄러운 2차 미분을 위해 Tanh나 Softplus 사용
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.net(x)
# -------------------------------------------------------------------------------------------------------------- 

# 1D 수치 적분을 통한 Partition Function Z 계산 (MLE용)
def get_log_Z(model):
    x_range = torch.linspace(-10, 10, 500).view(-1, 1).to(next(model.parameters()).device)
    energy = model(x_range)
    Z = torch.trapz(torch.exp(-energy).flatten(), x_range.flatten())    # datapoint로 적분을 근사 torch.trapz(y, x)
    return torch.log(Z)

# KL Divergence (MLE) Loss
def kl_loss(model, x):
    energy = model(x)
    # return energy.mean()
    log_Z = get_log_Z(model)
    # minimize -log q(x) = E(x) + log Z
    return (energy + log_Z).mean()


def get_log_score_Z(model):
    x_range = torch.linspace(-10, 10, 500).view(-1, 1).to(next(model.parameters()).device).requires_grad_(True)
    range_energy = model(x_range)
    range_score = -torch.autograd.grad(range_energy.sum(), x_range, create_graph=True)[0]
    range_term1 = 0.5 * range_score**2
    
    range_term2 = torch.autograd.grad(range_score.sum(), x_range, create_graph=True)[0]
    return -range_term1 + range_term2

# Fisher Divergence (Score Matching) Loss
def fisher_loss(model, x):
    x.requires_grad_(True)
    energy = model(x)
    
    # Score s(x) = d/dx log q(x) = -d/dx E(x)
    score = -torch.autograd.grad(energy.sum(), x, create_graph=True)[0]
    
    # 1. 0.5 * ||score||^2
    term1 = 0.5 * score**2
    
    # 2. Laplacian (d/dx score)
    # 1차원에서는 스코어를 다시 x로 미분
    term2 = torch.autograd.grad(score.sum(), x, create_graph=True)[0]
    
    # range_term
    # range_term = get_log_score_Z(model)
    
    # log_Z = get_log_Z(model)
    return (term1 + term2).mean() #- (range_term.mean())
# -------------------------------------------------------------------------------------------------------------- 

model_kl = EnergyNet(hidden_dim=64).to(device)
model_fisher = EnergyNet(hidden_dim=64).to(device)

opt_kl = optim.Adam(model_kl.parameters(), lr=1e-4)
opt_fisher = optim.Adam(model_fisher.parameters(), lr=1e-4)

EPOCHS = 100

for i in tqdm(range(EPOCHS)):
    for batch in train_loader:
        batch_x = batch[0].to(device)
        # KL 학습
        opt_kl.zero_grad()
        l_kl = kl_loss(model_kl, batch_x)
        l_kl.backward()
        opt_kl.step()
        
        # Fisher 학습
        opt_fisher.zero_grad()
        l_f = fisher_loss(model_fisher, batch_x)
        l_f.backward()
        opt_fisher.step()

# --- 시각화 ---
x_test = torch.linspace(-8, 8, 200).view(-1, 1).to(device)
with torch.no_grad():
    # KL PDF 계산
    pdf_kl = torch.exp(-model_kl(x_test) - get_log_Z(model_kl)).cpu().numpy()
    # Fisher PDF 계산
    pdf_fisher = torch.exp(-model_fisher(x_test) - get_log_Z(model_fisher)).cpu().numpy()

plt.figure(figsize=(10, 5))
plt.title("Density Estimation: KL vs Fisher Divergence")
plt.hist(samples_X.ravel(), bins=50, color='skyblue', edgecolor='gray', alpha=0.5)
ax = plt.twinx()
# ax.plot(x_test.cpu(), true_pdf(x_test.cpu()), 'k--', label='True Distribution', alpha=0.5)
ax.plot(x_test.cpu(), pdf_kl, 'r-', label='Learned via KL (MLE)')
ax.plot(x_test.cpu(), pdf_fisher, 'b-', label='Learned via Fisher (Score Matching)')
# ax.fill_between(x_test.cpu().flatten(), 0, true_pdf(x_test.cpu()).flatten(), color='gray', alpha=0.1)
ax.legend()
plt.show()

























################################################################################################
################################################################################################
################################################################################################



################################################################################################
# KDE
import torch

def kde_sample(x, n_samples, bandwidth=None):
    """
    x: [N, D]
    return: [n_samples, D]
    """
    x = x.reshape(x.shape[0], -1).float()
    n, d = x.shape

    std = x.std(dim=0, unbiased=True).clamp_min(1e-6)

    # Silverman's rule에 가까운 bandwidth
    if bandwidth is None:
        bandwidth = 1.06 * std * n ** (-1 / (d + 4))

    idx = torch.randint(0, n, (n_samples,), device=x.device)
    base = x[idx]

    noise = torch.randn_like(base) * bandwidth
    return base + noise

x_gen = kde_sample(batch_X, n_samples=100000)


plt.hist(x_gen, bins=300)













################################################################################################


# 현재 예제처럼 약 N=1,200, D=1~3 데이터는 Normalizing Flow를 먼저 권장합니다.
# Flow는 epochs=300~1,000, Diffusion은 epochs=1,000 이상부터 확인하는 편이 좋습니다.
# Diffusion 결과가 한 개의 Gaussian처럼 뭉치면 epochs를 늘리고, timesteps=200, hidden_dim=512로 키울 수 있습니다.
# 생성 결과는 평균·표준편차뿐 아니라 2D/3D scatter에서 각 Gaussian cluster의 위치, 분산, 비율이 유지되는지 확인해야 합니다.


# | 차원 \(D\) | 권장 방식 |
# |---|---|
# | 1~10 | KDE, GMM, Flow, Diffusion 모두 가능 |
# | 10~50 | **Normalizing Flow 권장** |
# | 50~200 | Flow 또는 Diffusion 가능. 데이터가 충분하면 Diffusion 검토 |
# | 200 이상 | Diffusion 가능하지만 대규모 데이터·GPU 필요. 차원축소 또는 latent model 권장 |

# - **Normalizing Flow**: 일반적인 연속형 tabular 데이터에서 약 \(D=10\sim100\)까지 비교적 실용적이며, density 계산이 필요하면 우선 선택합니다.
# - **Diffusion**: 복잡한 다봉성(multimodal) 분포나 이미지·시계열처럼 차원은 높지만 구조가 있는 데이터에 강합니다. 단, 생성과 density 계산이 느립니다.
# - 데이터가 \(N\approx1{,}200\)개라면 고차원 모델은 과적합 위험이 큽니다. 대략 \(D\leq10\)에서는 Flow, \(D>10\)에서는 PCA/Autoencoder로 latent dimension을 줄인 뒤 생성모델을 적용하는 방법이 안정적입니다.
# - 현재처럼 \(D=1\sim3\), \(N=1{,}200\)인 Gaussian mixture 데이터에는 **Normalizing Flow가 더 적합**합니다.
################################################################################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

# ------------------------------------------------------------
# data_np_cat: [N, D]
# 예: 사용자가 위에서 생성한 data_np_cat 사용
# ------------------------------------------------------------
data_torch = torch.tensor(data_np_cat, dtype=torch.float32)
N, D = data_torch.shape

print(f"N={N}, D={D}, device={device}")

# 표준화: 생성모델은 평균 0, 표준편차 1 근처 데이터에서 더 안정적
x_mean = data_torch.mean(dim=0, keepdim=True)
x_std = data_torch.std(dim=0, keepdim=True).clamp_min(1e-6)

data_scaled = (data_torch - x_mean) / x_std

dataset = TensorDataset(data_scaled)
train_loader = DataLoader(
    dataset,
    batch_size=min(128, N),
    shuffle=True
)

def inverse_scale(x):
    """표준화된 생성 결과를 원래 데이터 scale로 복원"""
    return x * x_std.to(x.device) + x_mean.to(x.device)


def plot_distribution(real_x, generated_x, title="Generated Distribution"):
    """
    real_x, generated_x: numpy array, shape [N, D]
    D=1,2,3 지원
    """
    D = real_x.shape[1]

    if D == 1:
        plt.figure(figsize=(8, 4))
        plt.hist(
            real_x[:, 0], bins=40, density=True,
            alpha=0.55, label="Real", color="steelblue"
        )
        plt.hist(
            generated_x[:, 0], bins=40, density=True,
            alpha=0.55, label="Generated", color="tomato"
        )
        plt.title(title)
        plt.xlabel("x")
        plt.ylabel("Density")
        plt.legend()
        plt.grid(alpha=0.2)
        plt.show()

    elif D == 2:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

        axes[0].scatter(
            real_x[:, 0], real_x[:, 1],
            s=10, alpha=0.55, color="steelblue"
        )
        axes[0].set_title("Real Data")

        axes[1].scatter(
            generated_x[:, 0], generated_x[:, 1],
            s=10, alpha=0.55, color="tomato"
        )
        axes[1].set_title("Generated Data")

        for ax in axes:
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            ax.grid(alpha=0.2)

        fig.suptitle(title)
        plt.tight_layout()
        plt.show()

    elif D == 3:
        fig = plt.figure(figsize=(12, 5))

        ax1 = fig.add_subplot(121, projection="3d")
        ax1.scatter(
            real_x[:, 0], real_x[:, 1], real_x[:, 2],
            s=10, alpha=0.5, color="steelblue"
        )
        ax1.set_title("Real Data")

        ax2 = fig.add_subplot(122, projection="3d")
        ax2.scatter(
            generated_x[:, 0], generated_x[:, 1], generated_x[:, 2],
            s=10, alpha=0.5, color="tomato"
        )
        ax2.set_title("Generated Data")

        for ax in [ax1, ax2]:
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            ax.set_zlabel("x3")

        fig.suptitle(title)
        plt.tight_layout()
        plt.show()

    else:
        # 3차원 초과 시 앞의 두 feature projection 비교
        plt.figure(figsize=(6, 6))
        plt.scatter(real_x[:, 0], real_x[:, 1], s=8, alpha=0.4, label="Real")
        plt.scatter(generated_x[:, 0], generated_x[:, 1], s=8, alpha=0.4, label="Generated")
        plt.legend()
        plt.title(title + " (x1-x2 projection)")
        plt.show()


def print_statistics(real_x, generated_x):
    print("Real mean     :", np.round(real_x.mean(axis=0), 3))
    print("Generated mean:", np.round(generated_x.mean(axis=0), 3))
    print("Real std      :", np.round(real_x.std(axis=0), 3))
    print("Generated std :", np.round(generated_x.std(axis=0), 3))





from nflows.flows.base import Flow
from nflows.distributions.normal import StandardNormal
from nflows.transforms.base import CompositeTransform
from nflows.transforms.permutations import ReversePermutation
from nflows.transforms.autoregressive import (
    MaskedPiecewiseRationalQuadraticAutoregressiveTransform
)


def build_spline_flow(
    data_dim,
    hidden_features=128,
    num_layers=5,
    num_bins=8,
    tail_bound=4.0
):
    transforms = []

    for _ in range(num_layers):
        transforms.append(
            MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
                features=data_dim,
                hidden_features=hidden_features,
                num_bins=num_bins,
                tails="linear",
                tail_bound=tail_bound,
                num_blocks=2,
                use_residual_blocks=True,
                random_mask=False
            )
        )

        # Feature 순서를 바꾸어 모든 차원의 의존성을 학습
        if data_dim > 1:
            transforms.append(ReversePermutation(features=data_dim))

    transform = CompositeTransform(transforms)
    base_distribution = StandardNormal(shape=[data_dim])

    return Flow(
        transform=transform,
        distribution=base_distribution
    )


# construct flow 
flow = build_spline_flow(
    data_dim=D,
    hidden_features=128,
    num_layers=5,
    num_bins=8
).to(device)

# train flow
epochs=300
lr=1e-3
optimizer = torch.optim.Adam(flow.parameters(), lr=lr, weight_decay=1e-6)

history = []

flow.train()

for epoch in range(1, epochs + 1):
    total_loss = 0.0
    total_n = 0

    for (x_batch,) in train_loader:
        x_batch = x_batch.to(device)

        # Negative Log Likelihood
        loss = -flow.log_prob(x_batch).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * len(x_batch)
        total_n += len(x_batch)

    avg_loss = total_loss / total_n
    history.append(avg_loss)

    if epoch == 1 or epoch % 50 == 0:
        print(f"[Flow] Epoch {epoch:4d}/{epochs} | NLL: {avg_loss:.4f}")




# 학습 손실 확인
plt.figure(figsize=(7, 4))
plt.plot(history)
plt.title("Normalizing Flow Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Negative Log Likelihood")
plt.grid(alpha=0.3)
plt.show()


# ------------------------------------------------------------
# 새로운 sample 생성
# ------------------------------------------------------------
flow.eval()

with torch.no_grad():
    generated_scaled = flow.sample(num_samples=N)
    generated_data = inverse_scale(generated_scaled).cpu().numpy()

real_data = data_torch.cpu().numpy()

plot_distribution(
    real_x=real_data,
    generated_x=generated_data,
    title="Normalizing Flow: Real vs Generated"
)

print_statistics(real_data, generated_data)




# ------------------------------------------------------------
# 확률계산
# ------------------------------------------------------------

# # x_query: [N, D] 형태의 원본 scale 입력값
# x_query = torch.tensor(
#     [[0.0], [1.0], [-2.0]],
#     dtype=torch.float32,
#     device=device
# )
data_inf = torch.FloatTensor(np.linspace(-5,5, num=1000).reshape(-1,1))

flow.eval()

with torch.no_grad():
    # 학습 시 표준화했으므로 동일하게 변환
    x_query_scaled = (data_inf - x_mean.to(device)) / x_std.to(device)

    # log p(x_scaled)
    log_density_scaled = flow.log_prob(x_query_scaled)

    # 원래 데이터 공간의 log p(x)로 보정
    log_det_scaling = torch.log(x_std.to(device)).sum(dim=1)
    log_density = log_density_scaled - log_det_scaling

    density = torch.exp(log_density)

print("log density:", log_density.cpu().numpy())
print("density    :", density.cpu().numpy())





# 시각화
fig, ax1 = plt.subplots()
# ax1.scatter(data_inf, -pred_data_inf, alpha=0.5, color='orange')
ax1.scatter(data_inf, density, alpha=0.5, color='orange')

ax1.set_ylim(0, 1)
ax2 = ax1.twinx()
ax2.hist(data_np_cat.ravel(), bins=30, alpha=0.5,density=True)

ax3 = ax1.twinx()
ax3.scatter(data_inf, 1/density)
ax3.set_yscale('symlog')
plt.show()


# plt.scatter(data_inf, 1/density)
# plt.yscale('symlog')



################################################################################################
import math

# Diffusion Model : Tabular DDPM
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, emb_dim=64):
        super().__init__()
        self.emb_dim = emb_dim

    def forward(self, t):
        """
        t: [B], timestep
        return: [B, emb_dim]
        """
        half_dim = self.emb_dim // 2

        scale = math.log(10000) / max(half_dim - 1, 1)
        freq = torch.exp(
            -scale * torch.arange(half_dim, device=t.device)
        )

        emb = t.float().unsqueeze(1) * freq.unsqueeze(0)

        return torch.cat(
            [torch.sin(emb), torch.cos(emb)],
            dim=1
        )

class NoisePredictor(nn.Module):
    """
    입력 xt와 timestep t를 받아,
    xt에 포함된 noise epsilon을 예측하는 네트워크
    """
    def __init__(self, data_dim, time_dim=64, hidden_dim=256):
        super().__init__()

        self.time_embedding = SinusoidalTimeEmbedding(time_dim)

        self.net = nn.Sequential(
            nn.Linear(data_dim + time_dim, hidden_dim),
            nn.SiLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),

            nn.Linear(hidden_dim, data_dim)
        )

    def forward(self, x_t, t):
        t_emb = self.time_embedding(t)
        h = torch.cat([x_t, t_emb], dim=1)
        return self.net(h)

class TabularDDPM(nn.Module):
    def __init__(
        self,
        data_dim,
        timesteps=100,
        beta_start=1e-4,
        beta_end=0.02
    ):
        super().__init__()

        self.data_dim = data_dim
        self.timesteps = timesteps

        # Noise schedule
        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        alpha_bars_prev = torch.cat([
            torch.ones(1),
            alpha_bars[:-1]
        ])

        # q(x_t | x_{t-1}) 관련 값
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alpha_bars_prev", alpha_bars_prev)

        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer(
            "sqrt_one_minus_alpha_bars",
            torch.sqrt(1.0 - alpha_bars)
        )

        # Reverse process posterior variance
        posterior_variance = (
            betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)
        )
        self.register_buffer(
            "posterior_variance",
            posterior_variance.clamp_min(1e-20)
        )

        self.noise_predictor = NoisePredictor(
            data_dim=data_dim,
            time_dim=64,
            hidden_dim=256
        )

    def extract(self, values, t, x_shape):
        """
        values: [T]
        t: [B]
        return: [B, 1]
        """
        out = values.gather(0, t)
        return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))

    def q_sample(self, x0, t, noise=None):
        """
        Forward diffusion:
        x0 -> xt
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha_bar_t = self.extract(
            self.sqrt_alpha_bars, t, x0.shape
        )
        sqrt_one_minus_alpha_bar_t = self.extract(
            self.sqrt_one_minus_alpha_bars, t, x0.shape
        )

        x_t = (
            sqrt_alpha_bar_t * x0
            + sqrt_one_minus_alpha_bar_t * noise
        )

        return x_t, noise

    def loss(self, x0):
        """
        random timestep의 noise prediction loss
        """
        batch_size = x0.shape[0]

        t = torch.randint(
            low=0,
            high=self.timesteps,
            size=(batch_size,),
            device=x0.device
        ).long()

        x_t, true_noise = self.q_sample(x0, t)
        pred_noise = self.noise_predictor(x_t, t)

        return F.mse_loss(pred_noise, true_noise)

    @torch.no_grad()
    def sample(self, n_samples):
        """
        x_T ~ N(0, I)에서 시작하여 x_0 생성
        """
        x = torch.randn(
            n_samples,
            self.data_dim,
            device=self.betas.device
        )

        for step in reversed(range(self.timesteps)):
            t = torch.full(
                (n_samples,),
                step,
                device=x.device,
                dtype=torch.long
            )

            beta_t = self.extract(self.betas, t, x.shape)
            alpha_t = self.extract(self.alphas, t, x.shape)
            alpha_bar_t = self.extract(self.alpha_bars, t, x.shape)

            pred_noise = self.noise_predictor(x, t)

            # p_theta(x_{t-1} | x_t)의 평균
            mean = (
                1.0 / torch.sqrt(alpha_t)
            ) * (
                x
                - (beta_t / torch.sqrt(1.0 - alpha_bar_t))
                * pred_noise
            )

            if step > 0:
                variance_t = self.extract(
                    self.posterior_variance, t, x.shape
                )
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(variance_t) * noise
            else:
                x = mean

        return x


model = TabularDDPM(
    data_dim=D,
    timesteps=100,   # toy data에서는 100 정도로 시작
    beta_start=1e-4,
    beta_end=0.02
).to(device)

epochs=1000
lr=2e-4


optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

history = []
model.train()

for epoch in range(1, epochs + 1):
    total_loss = 0.0
    total_n = 0

    for (x_batch,) in train_loader:
        x_batch = x_batch.to(device)

        loss = model.loss(x_batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * len(x_batch)
        total_n += len(x_batch)

    avg_loss = total_loss / total_n
    history.append(avg_loss)

    if epoch == 1 or epoch % 100 == 0:
        print(
            f"[Diffusion] Epoch {epoch:4d}/{epochs} | "
            f"Noise MSE: {avg_loss:.4f}"
        )





# 학습 손실 확인
plt.figure(figsize=(7, 4))
plt.plot(history)
plt.title("Diffusion Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Noise Prediction MSE")
plt.grid(alpha=0.3)
plt.show()


# ------------------------------------------------------------
# 새로운 sample 생성
# ------------------------------------------------------------
model.eval()

with torch.no_grad():
    generated_scaled = model.sample(n_samples=N)
    generated_data = inverse_scale(generated_scaled).cpu().numpy()

real_data = data_torch.cpu().numpy()

plot_distribution(
    real_x=real_data,
    generated_x=generated_data,
    title="Diffusion: Real vs Generated"
)

print_statistics(real_data, generated_data)



# ------------------------------------------------------------
# 확률계산
# ------------------------------------------------------------

def gaussian_kl(mean_q, var_q, mean_p, var_p):
    """
    KL[N(mean_q, var_q) || N(mean_p, var_p)]
    feature dimension에 대해 합산
    """
    return 0.5 * (
        torch.log(var_p) - torch.log(var_q)
        + (var_q + (mean_q - mean_p) ** 2) / var_p
        - 1.0
    ).sum(dim=1)


@torch.no_grad()
def diffusion_log_prob_scaled(
    diffusion,
    x0,
    n_mc=1
):
    """
    표준화된 공간의 approximate log p(x0)

    x0: [N, D]
    return: [N]
    """
    diffusion.eval()

    x0 = x0.to(device)
    batch_size = x0.shape[0]
    total_elbo = torch.zeros(batch_size, device=device)

    T = diffusion.timesteps

    for _ in range(n_mc):
        elbo = torch.zeros(batch_size, device=device)

        # ----------------------------------------------------
        # L_T:
        # q(x_T | x_0) 와 N(0, I)의 KL divergence
        # ----------------------------------------------------
        t_final = torch.full(
            (batch_size,),
            T - 1,
            dtype=torch.long,
            device=device
        )

        alpha_bar_final = diffusion.extract(
            diffusion.alpha_bars,
            t_final,
            x0.shape
        )

        mean_qT = torch.sqrt(alpha_bar_final) * x0
        var_qT = 1.0 - alpha_bar_final

        mean_pT = torch.zeros_like(mean_qT)
        var_pT = torch.ones_like(var_qT)

        elbo += gaussian_kl(
            mean_qT,
            var_qT,
            mean_pT,
            var_pT
        )

        # ----------------------------------------------------
        # x_1 생성
        # L_0 = -log p_theta(x_0 | x_1)
        # ----------------------------------------------------
        t_one = torch.ones(
            batch_size,
            dtype=torch.long,
            device=device
        )

        x1, _ = diffusion.q_sample(x0, t_one)

        pred_noise_1 = diffusion.noise_predictor(x1, t_one)

        beta_1 = diffusion.extract(
            diffusion.betas,
            t_one,
            x0.shape
        )

        alpha_1 = diffusion.extract(
            diffusion.alphas,
            t_one,
            x0.shape
        )

        alpha_bar_1 = diffusion.extract(
            diffusion.alpha_bars,
            t_one,
            x0.shape
        )

        # p_theta(x0 | x1)의 평균
        mean_p0 = (
            1.0 / torch.sqrt(alpha_1)
        ) * (
            x1
            - beta_1 / torch.sqrt(1.0 - alpha_bar_1)
            * pred_noise_1
        )

        # t=0의 posterior variance는 0이므로 작은 beta 사용
        var_p0 = torch.full_like(
            mean_p0,
            diffusion.betas[0].item()
        ).clamp_min(1e-8)

        # -log p_theta(x0 | x1)
        reconstruction_loss = 0.5 * (
            math.log(2.0 * math.pi)
            + torch.log(var_p0)
            + (x0 - mean_p0) ** 2 / var_p0
        ).sum(dim=1)

        elbo += reconstruction_loss

        # ----------------------------------------------------
        # 중간 KL 항
        # t = 2, ..., T-1
        # ----------------------------------------------------
        for t_value in range(2, T):
            t = torch.full(
                (batch_size,),
                t_value,
                dtype=torch.long,
                device=device
            )

            # q(x_t | x_0)
            x_t, _ = diffusion.q_sample(x0, t)

            beta_t = diffusion.extract(
                diffusion.betas,
                t,
                x0.shape
            )

            alpha_t = diffusion.extract(
                diffusion.alphas,
                t,
                x0.shape
            )

            alpha_bar_t = diffusion.extract(
                diffusion.alpha_bars,
                t,
                x0.shape
            )

            alpha_bar_prev = diffusion.extract(
                diffusion.alpha_bars_prev,
                t,
                x0.shape
            )

            # q(x_{t-1} | x_t, x_0)의 평균
            coef_x0 = (
                beta_t * torch.sqrt(alpha_bar_prev)
                / (1.0 - alpha_bar_t)
            )

            coef_xt = (
                torch.sqrt(alpha_t)
                * (1.0 - alpha_bar_prev)
                / (1.0 - alpha_bar_t)
            )

            mean_q = coef_x0 * x0 + coef_xt * x_t

            var_q = diffusion.extract(
                diffusion.posterior_variance,
                t,
                x0.shape
            ).clamp_min(1e-8)

            # p_theta(x_{t-1} | x_t)의 평균
            pred_noise = diffusion.noise_predictor(x_t, t)

            mean_p = (
                1.0 / torch.sqrt(alpha_t)
            ) * (
                x_t
                - beta_t / torch.sqrt(1.0 - alpha_bar_t)
                * pred_noise
            )

            # 현재 DDPM sampler와 동일한 variance 사용
            var_p = var_q.clamp_min(1e-8)

            elbo += gaussian_kl(
                mean_q,
                var_q,
                mean_p,
                var_p
            )

        total_elbo += elbo

    # Monte Carlo 평균
    total_elbo /= n_mc

    # log p(x) ≈ -ELBO
    return -total_elbo




# ------------------------------------------------------------
# Diffusion 확률 계산
# diffusion_log_prob_scaled() 함수는 앞서 정의한 코드 사용
# ------------------------------------------------------------

# D=1인 경우, 원본 scale의 입력값 생성
# x_query = torch.tensor(
#     [
#         [0.0, 0.0],
#         [1.0, -1.0],
#         [-2.0, 2.0]
#     ],
#     dtype=torch.float32
# )
data_inf = torch.FloatTensor(np.linspace(-5,5, num=1000).reshape(-1,1))

model.eval()
with torch.no_grad():
    # 학습 시 사용한 standardization 적용
    x_query_scaled = (
        data_inf - x_mean.to(device)
    ) / x_std.to(device)

    # Diffusion의 근사 log p(x_scaled)
    log_density_scaled = diffusion_log_prob_scaled(
        diffusion=model,
        x0=x_query_scaled,
        n_mc=100
    )

    # 표준화 변환에 대한 Jacobian 보정
    log_det_scaling = torch.log(
        x_std.to(device)
    ).sum(dim=1)

    # 원래 데이터 공간의 log p(x)
    log_density = (
        log_density_scaled - log_det_scaling
    )

    # density 계산
    density = torch.exp(log_density)

# CPU 및 NumPy 변환
data_inf_np = data_inf.cpu().numpy().ravel()
log_density_np = log_density.cpu().numpy()
density_np = density.cpu().numpy()

print("log density:", log_density_np[:10])
print("density:", density_np[:10])



# 시각화
fig, ax1 = plt.subplots()
# ax1.scatter(data_inf, -pred_data_inf, alpha=0.5, color='orange')
ax1.scatter(data_inf, density, alpha=0.5, color='orange')

ax1.set_ylim(0, 1)
ax2 = ax1.twinx()
ax2.hist(data_np_cat.ravel(), bins=30, alpha=0.5, density=True)

ax3 = ax1.twinx()
ax3.scatter(data_inf, 1/density)
ax3.set_yscale('symlog')
plt.show()



