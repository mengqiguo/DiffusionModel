import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_s_curve
import torch
import torch
import torch.nn as nn
import io
import os
from PIL import Image


def make_curve(n, noise=0.1):
    s_curve, _ = make_s_curve(n, noise=noise)# array(10000,3)
    s_curve = s_curve[:, [0, 2]] / 10.0  # array(10000,2)
    print("shape of s:", np.shape(s_curve))
    # 构建成张量
    dataset = torch.Tensor(s_curve).float()

    # # 绘图展示
    # data = s_curve.T
    # fig, ax = plt.subplots()    
    # ax.scatter(*data, color="blue", edgecolor="white")
    # ax.axis("off")
    # plt.show()
    return dataset, s_curve

def set_config(num_steps):
    # 制定每一步的beta，beta按照时间从小到大变化
    betas = torch.linspace(-6, 6, num_steps)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5# 范围是0.0001-0.005 [100]
    # 计算alpha、alpha_prod、alpha_prod_previous、alpha_bar_sqrt等变量的值
    alphas = 1 - betas# a_t
    alphas_prod = torch.cumprod(alphas, 0) # a^-_t
    alphas_prod_p = torch.cat([torch.tensor([1]).float(), alphas_prod[:-1]], 0) # a^-_(t-1)
    alphas_bar_sqrt = torch.sqrt(alphas_prod) # a^-_t的平方根
    
    one_minus_alphas_bar_log = torch.log(1 - alphas_prod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_prod)
    assert (
        alphas.shape
        == alphas_prod.shape
        == alphas_prod_p.shape
        == alphas_bar_sqrt.shape
        == one_minus_alphas_bar_log.shape
        == one_minus_alphas_bar_sqrt.shape
    )
    print("all the same shape", betas.shape)
    return betas, alphas, alphas_prod, alphas_prod_p, alphas_bar_sqrt, one_minus_alphas_bar_log, one_minus_alphas_bar_sqrt

# 正向扩散
# 给定初始，算出任意时刻采样值
def q_x(x_0, t):
    '''
    :param x_0: 初始值
    :param t: 时间步
    ''' 
    noise = torch.randn_like(x_0)

    alphas_t = alphas_bar_sqrt[t]
    alphas_1_m_t = one_minus_alphas_bar_sqrt[t]
    # 根据x0求xt（重整化技巧）
    return alphas_t * x_0 + alphas_1_m_t * noise

# 加噪过程演示
def plt_add_noise(dataset):
    num_shows = 20
    fig, axs = plt.subplots(2, 10, figsize=(28, 3))
    plt.rc("text", color="black")
    for i in range(num_shows):
        j = i // 10
        k = i % 10
        q_i = q_x(dataset, torch.tensor([i * num_steps // num_shows]))  # 生成t时刻的采样数据
        axs[j, k].scatter(q_i[:, 0], q_i[:, 1], color="red", edgecolor="white")
        axs[j, k].set_axis_off()
        axs[j, k].set_title("$q(\mathbf{x}_{" + str(i * num_steps // num_shows) + "})$")
    plt.show()


# 逆向扩散
# 自定义神经网络
class MLPDiffusion(nn.Module):
    def __init__(self, n_steps, num_units=128):
        super(MLPDiffusion, self).__init__()

        self.linears = nn.ModuleList(
            [
                nn.Linear(2, num_units),
                nn.ReLU(),
                nn.Linear(num_units, num_units),
                nn.ReLU(),
                nn.Linear(num_units, num_units),
                nn.ReLU(),
                nn.Linear(num_units, 2),
            ]
        )
        self.step_embeddings = nn.ModuleList(
            [
                nn.Embedding(n_steps, num_units),
                nn.Embedding(n_steps, num_units),
                nn.Embedding(n_steps, num_units),
            ]
        )

    def forward(self, x, t):
        for idx, embedding_layer in enumerate(self.step_embeddings):
            t_embedding = embedding_layer(t)
            x = self.linears[2 * idx](x)
            x += t_embedding
            x = self.linears[2 * idx + 1](x)

        x = self.linears[-1](x)

        return x


# 编写训练误差函数   TODO  传参修改！！
def diffusion_loss_fn(model, x_0, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, n_steps):
    batch_size = x_0.shape[0]

    t = torch.randint(0, n_steps, size=(batch_size // 2,))# [batch_size // 2]
    t = torch.cat([t, n_steps - 1 - t], dim=0)  # [batch_size]
    t = t.unsqueeze(-1)  #[batch_size,1]


    a = alphas_bar_sqrt[t]
    aml = one_minus_alphas_bar_sqrt[t]

    e = torch.randn_like(x_0)# 随机噪声[128,2]
    x = x_0 * a + e * aml
    # TODO 待与前向合并

    output = model(x, t.squeeze(-1))# [128,2]
    return (e - output).square().mean()

# 逆扩散采样函数
def p_sample_loop(model, shape, n_steps, betas, one_minus_alphas_bar_sqrt):
    cur_x = torch.randn(shape)
    x_seq = [cur_x]
    for i in reversed(range(n_steps)):
        cur_x = p_sample(model, cur_x, i, betas, one_minus_alphas_bar_sqrt)
        x_seq.append(cur_x)
    return x_seq

# 单步采样
def p_sample(model, x, t, betas, one_minus_alphas_bar_sqrt):
    t = torch.tensor([t])
    coeff = betas[t] / one_minus_alphas_bar_sqrt[t]
    eps_theta = model(x, t)  # 经过模型
    mean = (1 / (1 - betas[t]).sqrt()) * (x - (coeff * eps_theta))
    z = torch.randn_like(x)
    sigma_t = betas[t].sqrt()
    sample = mean + sigma_t * z
    return sample

# 前向后向过程gif   动画演示
def gifts(dataset, x_seq):
    imgs = []
    for i in range(100):
        plt.clf()
        q_i = q_x(dataset, torch.tensor([i]))
        plt.scatter(q_i[:, 0], q_i[:, 1], color="red", edgecolor="white", s=5)
        plt.axis("off")

        img_buf = io.BytesIO()
        plt.savefig(img_buf, format="png")
        img = Image.open(img_buf)
        imgs.append(img)
    plt.show()
    reverse = []
    for i in range(100):
        plt.clf()
        cur_x = x_seq[i].detach()
        plt.scatter(cur_x[:, 0], cur_x[:, 1], color="red", edgecolor="white", s=5)
        plt.axis("off")

        img_buf = io.BytesIO()
        plt.savefig(img_buf, format="png")
        img = Image.open(img_buf)
        reverse.append(img)
    plt.show()
    imgs = imgs + reverse
    imgs[0].save(
        "diffusion.gif",
        format="GIF",
        append_images=imgs,
        save_all=True,
        duration=100,
        loop=0,
    )

# def train(n, noise,seed,batch_size,num_epoch):
#     dataset,_= make_curve(n, noise)# dataset[n, 2] 
#     print("Training model...")
#     dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
#     plt.rc("text", color="blue")

#     model = MLPDiffusion(num_steps) 
#     optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
#     for t in range(num_epoch):
#         for idx, batch_x in enumerate(dataloader):
#             loss = diffusion_loss_fn(
#                 model, batch_x, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, num_steps
#             )
#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)# 梯度裁剪保持稳定性
#             optimizer.step()

#         if t % 100 == 0:
#             print(loss)
#             x_seq = p_sample_loop(
#                 model, dataset.shape, num_steps, betas, one_minus_alphas_bar_sqrt
#             )
#             fig, axs = plt.subplots(1, 10, figsize=(28, 3))
#             for i in range(1, 11):
#                 cur_x = x_seq[i * 10].detach()
#                 axs[i - 1].scatter(cur_x[:, 0], cur_x[:, 1], color="red", edgecolor="white")
#                 axs[i - 1].set_axis_off()
#                 axs[i - 1].set_title("$q(\mathbf{x}_{" + str(i * 10) + "})$")
#     plt.show()

def train(n, noise, seed, batch_size, num_epoch, save_dir="diffusion_results"):
    dataset, _ = make_curve(n, noise)
    print("Training model...")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    plt.rc("text", color="blue")

    # 创建保存目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    model = MLPDiffusion(num_steps)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    for t in range(num_epoch):
        for idx, batch_x in enumerate(dataloader):
            loss = diffusion_loss_fn(
                model, batch_x, alphas_bar_sqrt, one_minus_alphas_bar_sqrt, num_steps
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if t % 100 == 0:
            print(f"Epoch {t}, Loss: {loss.item():.4f}")
            
            # 生成采样序列
            x_seq = p_sample_loop(
                model, dataset.shape, num_steps, betas, one_minus_alphas_bar_sqrt
            )
            
            # 画图
            fig, axs = plt.subplots(1, 10, figsize=(28, 3))
            for i in range(1, 11):
                cur_x = x_seq[i * 10].detach()
                axs[i - 1].scatter(cur_x[:, 0], cur_x[:, 1], color="red", edgecolor="white")
                axs[i - 1].set_axis_off()
                axs[i - 1].set_title("$q(\\mathbf{x}_{" + str(i * 10) + "})$")
            
            # 保存图片（替代 plt.show）
            filename = os.path.join(save_dir, f"epoch_{t:04d}.png")
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close(fig)  # 关闭图形释放内存，避免累积
    
    print(f"训练完成，图片已保存至 ./{save_dir}/")
    

if __name__ == "__main__":
    seed = 1234
    batch_size = 128
    num_epoch = 4000

    # 生成数据参数
    n=10000
    noise=0.1
    num_steps = 100  # 可由beta值估算
    betas, alphas, alphas_prod, alphas_prod_p, alphas_bar_sqrt, one_minus_alphas_bar_log, one_minus_alphas_bar_sqrt = set_config(num_steps)

    train(n, noise,seed,batch_size,num_epoch)



