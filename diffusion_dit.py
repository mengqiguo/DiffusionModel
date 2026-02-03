import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_s_curve
import os
import math

# ================= 1. 数据准备 =================
def make_curve(n, noise=0.1):
    s_curve, _ = make_s_curve(n, noise=noise)
    s_curve = s_curve[:, [0, 2]] / 10.0  
    print("shape of s:", np.shape(s_curve))
    dataset = torch.Tensor(s_curve).float()
    return dataset, s_curve

# ================= 2. 扩散常数配置 =================
def set_config(num_steps):
    betas = torch.linspace(-6, 6, num_steps)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    alphas = 1 - betas
    alphas_prod = torch.cumprod(alphas, 0)
    alphas_prod_p = torch.cat([torch.tensor([1]).float(), alphas_prod[:-1]], 0)
    alphas_bar_sqrt = torch.sqrt(alphas_prod)
    one_minus_alphas_bar_log = torch.log(1 - alphas_prod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_prod)
    return betas, alphas, alphas_prod, alphas_prod_p, alphas_bar_sqrt, one_minus_alphas_bar_log, one_minus_alphas_bar_sqrt

# ================= 3. DiT 核心组件 =================

def modulate(x, shift, scale):
    # adaLN 调制函数：x * (1 + scale) + shift
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    """
    将标量时间步映射为隐向量 (借鉴 DiT 官方实现)
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.frequency_embedding_size % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return self.mlp(embedding)

class DiTBlock(nn.Module):
    """
    DiT 核心 Block：adaLN-Zero 调制
    """
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        # 修改这里：去掉 approximate 参数以兼容旧版 PyTorch
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(), 
            nn.Linear(hidden_size * 4, hidden_size)
        )
        
        # adaLN 调制层
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Attention 部分
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        # MLP 部分
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)
        return x
class DiTSCurve(nn.Module):
    """
    基于 DiT 架构的 S 曲线扩散模型
    """
    def __init__(self, hidden_size=128, depth=4, num_heads=4):
        super().__init__()
        self.input_projection = nn.Linear(2, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        
        # DiT Blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads) for _ in range(depth)
        ])
        
        # Final Layer (adaLN-Zero 同样应用于输出层)
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size)
        )
        self.final_proj = nn.Linear(hidden_size, 2)
        
        self.initialize_weights()

    def initialize_weights(self):
        # 依照 DiT 官方建议，将最后调制层的 gate 和输出投影设为 0，以稳定初始化
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_adaLN[-1].weight, 0)
        nn.init.constant_(self.final_adaLN[-1].bias, 0)
        nn.init.constant_(self.final_proj.weight, 0)
        nn.init.constant_(self.final_proj.bias, 0)

    def forward(self, x, t):
        # 1. 投影并将点视为长度为 1 的序列 [Batch, 1, Hidden]
        x = self.input_projection(x).unsqueeze(1)
        
        # 2. 时间步嵌入
        c = self.t_embedder(t)
        
        # 3. 通过 DiT Blocks
        for block in self.blocks:
            x = block(x, c)
            
        # 4. 最终层调制与投影
        shift, scale = self.final_adaLN(c).chunk(2, dim=1)
        x = modulate(self.final_norm(x), shift, scale)
        x = self.final_proj(x)
        
        return x.squeeze(1) # 回到 [Batch, 2]

# ================= 4. 核心逻辑 (与之前代码保持一致) =================

def diffusion_loss_fn(model, x_0, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, n_steps):
    batch_size = x_0.shape[0]
    t = torch.randint(0, n_steps, size=(batch_size // 2,), device=x_0.device)
    t = torch.cat([t, n_steps - 1 - t], dim=0).unsqueeze(-1)
    a = alphas_bar_sqrt[t]
    aml = one_minus_alphas_bar_sqrt[t]
    e = torch.randn_like(x_0)
    x = x_0 * a + e * aml
    output = model(x, t.squeeze(-1))
    return (e - output).square().mean()

def p_sample_loop(model, shape, n_steps, betas, one_minus_alphas_bar_sqrt):
    device = next(model.parameters()).device
    cur_x = torch.randn(shape, device=device)
    x_seq = [cur_x]
    for i in reversed(range(n_steps)):
        cur_x = p_sample(model, cur_x, i, betas, one_minus_alphas_bar_sqrt)
        x_seq.append(cur_x)
    return x_seq

def p_sample(model, x, t, betas, one_minus_alphas_bar_sqrt):
    device = x.device
    t_tensor = torch.tensor([t], device=device)
    coeff = betas[t_tensor] / one_minus_alphas_bar_sqrt[t_tensor]
    eps_theta = model(x, t_tensor)
    mean = (1 / (1 - betas[t_tensor]).sqrt()) * (x - (coeff * eps_theta))
    z = torch.randn_like(x) if t > 0 else 0
    sigma_t = betas[t_tensor].sqrt()
    sample = mean + sigma_t * z
    return sample

def train(n, noise, seed, batch_size, num_epoch, save_dir="dit_s_results"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    global betas, alphas_bar_sqrt, one_minus_alphas_bar_sqrt
    betas, alphas_bar_sqrt, one_minus_alphas_bar_sqrt = [i.to(device) for i in [betas, alphas_bar_sqrt, one_minus_alphas_bar_sqrt]]

    dataset, _ = make_curve(n, noise)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    if not os.path.exists(save_dir): os.makedirs(save_dir)

    model = DiTSCurve().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    for t in range(num_epoch):
        model.train()
        for batch_x in dataloader:
            batch_x = batch_x.to(device)
            loss = diffusion_loss_fn(model, batch_x, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, num_steps)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if t % 100 == 0:
            print(f"Epoch {t}, Loss: {loss.item():.4f}")
            model.eval()
            with torch.no_grad():
                x_seq = p_sample_loop(model, dataset.shape, num_steps, betas, one_minus_alphas_bar_sqrt)
            
            fig, axs = plt.subplots(1, 10, figsize=(28, 3))
            for i in range(1, 11):
                cur_x = x_seq[i * 10].detach().cpu()
                axs[i - 1].scatter(cur_x[:, 0], cur_x[:, 1], color="red", edgecolor="white", s=5)
                axs[i - 1].set_axis_off()
                axs[i - 1].set_title(f"T={i*10}")
            
            plt.savefig(os.path.join(save_dir, f"epoch_{t:04d}.png"), dpi=150, bbox_inches='tight')
            plt.close(fig)

if __name__ == "__main__":
    num_steps = 100
    betas, _, _, _, alphas_bar_sqrt, _, one_minus_alphas_bar_sqrt = set_config(num_steps)
    train(n=10000, noise=0.1, seed=1234, batch_size=128, num_epoch=4001)