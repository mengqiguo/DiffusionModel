import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_s_curve
import torch
import torch.nn as nn
import io
import os
from PIL import Image

# ================= 1. 数据准备 =================
def make_curve(n, noise=0.1):
    s_curve, _ = make_s_curve(n, noise=noise)
    s_curve = s_curve[:, [0, 2]] / 10.0  
    print("Dataset shape:", np.shape(s_curve))
    dataset = torch.Tensor(s_curve).float()
    return dataset, s_curve

# ================= 2. 配置扩散参数 =================
def set_config(num_steps, device):
    betas = torch.linspace(-6, 6, num_steps)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    
    alphas = 1 - betas
    alphas_prod = torch.cumprod(alphas, 0)
    alphas_prod_p = torch.cat([torch.tensor([1.0]), alphas_prod[:-1]], 0)
    alphas_bar_sqrt = torch.sqrt(alphas_prod)
    
    one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_prod)
    
    # 全部移动到指定的 device (GPU)
    return (betas.to(device), 
            alphas.to(device), 
            alphas_prod.to(device), 
            alphas_prod_p.to(device), 
            alphas_bar_sqrt.to(device), 
            one_minus_alphas_bar_sqrt.to(device))

# ================= 3. Transformer 模型 =================
class TransformerDiffusion(nn.Module):
    def __init__(self, n_steps, d_model=128, nhead=4, num_layers=3):
        super(TransformerDiffusion, self).__init__()
        self.input_projection = nn.Linear(2, d_model)
        self.time_embedding = nn.Embedding(n_steps, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model*4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_projection = nn.Linear(d_model, 2)

    def forward(self, x, t):
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        x = self.input_projection(x)
        t_emb = self.time_embedding(t).unsqueeze(1)
        x = x + t_emb
        
        x = self.transformer(x)
        x = self.output_projection(x)
        return x.squeeze(1)

# ================= 4. 损失函数 =================
def diffusion_loss_fn(model, x_0, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, n_steps):
    batch_size = x_0.shape[0]
    # 随机采样时间步
    t = torch.randint(0, n_steps, size=(batch_size // 2,), device=x_0.device)
    t = torch.cat([t, n_steps - 1 - t], dim=0).unsqueeze(-1)

    a = alphas_bar_sqrt[t]
    aml = one_minus_alphas_bar_sqrt[t]
    e = torch.randn_like(x_0)
    
    # 前向加噪
    x = x_0 * a + e * aml
    # 预测噪声
    output = model(x, t.squeeze(-1))
    return (e - output).square().mean()

# ================= 5. 采样逻辑 =================
def p_sample_loop(model, shape, n_steps, betas, one_minus_alphas_bar_sqrt):
    device = next(model.parameters()).device
    cur_x = torch.randn(shape, device=device)
    x_seq = [cur_x.cpu()]
    
    for i in reversed(range(n_steps)):
        cur_x = p_sample(model, cur_x, i, betas, one_minus_alphas_bar_sqrt)
        x_seq.append(cur_x.cpu())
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

# ================= 6. 训练主循环 =================
def train(n, noise, batch_size, num_epoch, num_steps, save_dir="diffusion_results"):
    # 设备检测
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 初始化配置和模型
    (betas, alphas, alphas_prod, alphas_prod_p, 
     alphas_bar_sqrt, one_minus_alphas_bar_sqrt) = set_config(num_steps, device)
    
    dataset, _ = make_curve(n, noise)
    dataset = dataset.to(device)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    model = TransformerDiffusion(num_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    print("Start training...")
    for epoch in range(num_epoch):
        model.train()
        total_loss = 0
        for batch_x in dataloader:
            loss = diffusion_loss_fn(
                model, batch_x, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, num_steps
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if epoch % 100 == 0:
            model.eval()
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
            
            with torch.no_grad():
                # 关键优化：只采样 1000 个点用于可视化，避免内存爆炸
                x_seq = p_sample_loop(
                    model, (1000, 2), num_steps, betas, one_minus_alphas_bar_sqrt
                )
            
            # 绘制采样过程图
            fig, axs = plt.subplots(1, 10, figsize=(25, 3))
            for i in range(1, 11):
                idx = i * (num_steps // 10)
                if idx >= len(x_seq): idx = len(x_seq) - 1
                cur_x = x_seq[idx].detach().numpy()
                axs[i - 1].scatter(cur_x[:, 0], cur_x[:, 1], color="red", s=2, alpha=0.6)
                axs[i - 1].set_axis_off()
                axs[i - 1].set_title(f"T={idx}")
            
            filename = os.path.join(save_dir, f"epoch_{epoch:04d}.png")
            plt.savefig(filename, dpi=100)
            plt.close(fig) 
    
    print(f"Done! Results saved in ./{save_dir}/")

if __name__ == "__main__":
    # 参数设置
    num_steps = 100
    num_epoch = 4001
    batch_size = 512 # 4090 可以适当调大 batch_size 加速训练
    
    train(n=10000, noise=0.1, batch_size=batch_size, num_epoch=num_epoch, num_steps=num_steps)