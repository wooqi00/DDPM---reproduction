# Denoising Diffusion Probabilistic Models (DDPM)

A PyTorch implementation of [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020).



## 1. Overview

This project aims to understand DDPM from both mathematical and implementation perspectives.

The initial implementation is organized into Jupyter notebooks, covering the forward diffusion process, noise schedule analysis, U-Net architecture, training, and reverse diffusion process.

MNIST is used as a baseline dataset to investigate the fundamental behavior of diffusion models before extending the implementation to more complex datasets.

![Reverse Diffusion Process](assets/reverse_process.png)



## 2. Project Structure

```text
├── assets/
├── notebooks/
│   ├── 00_setup.ipynb
│   ├── 01_forward_process.ipynb
│   ├── 02_unet.ipynb
│   ├── 03_training.ipynb
│   └── 04_sampling.ipynb
├── .gitignore
└── README.md
```

### Notebook Guide
| Notebook | Description |
|---|---|
| [00_setup](notebooks/00_setup.ipynb) | Environment setup and verification |
| [01_forward_process](notebooks/01_forward_process.ipynb) | Noise schedules, forward diffusion, and SNR analysis |
| [02_unet](notebooks/02_unet.ipynb) | Time-conditioned U-Net architecture and model verification |
| [03_training](notebooks/03_training.ipynb) | Noise prediction objective, training loop, and loss analysis |
| [04_sampling](notebooks/04_sampling.ipynb) | Reverse diffusion, image generation, and sampling trajectory visualization |



## 3. Implementation


### 3.1. Forward Process

The forward diffusion process gradually transforms clean images into Gaussian noise over a fixed number of timesteps.

Using the cumulative product of alpha, a noisy image at an arbitrary timestep can be obtained directly:

$$x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$$

#### Noise Schedule

Multiple noise schedules are implemented and visualized to understand how the noise variance changes over time.

![Noise Schedule Comparison](assets/noise_schedule.png)

#### Signal-to-Noise Ratio (SNR)

Linear, JSD, and Cosine schedules are compared in terms of cumulative signal retention and SNR.

![SNR Comparison](assets/snr_comparison.png)

#### Forward Diffusion Visualization

![Forward Process](assets/forward_process.png)


### 3.2. U-Net Architecture

A time-conditioned U-Net is implemented to predict the Gaussian noise added to an image at a given timestep.

The architecture consists of:

- Sinusoidal timestep embedding
- Residual blocks with timestep conditioning
- Spatial self-attention blocks
- Encoder and decoder with skip connections
- Downsampling and upsampling layers
- Bottleneck with residual and attention blocks

| Configuration | Value |
|---|---|
| Input / Output Channels | 1 / 1 |
| Image Resolution | 32 × 32 |
| Base Channels | 64 |
| Channel Multipliers | (1, 2, 2, 2) |
| Residual Blocks per Encoder Level | 2 |
| Attention Resolution | 16 × 16 |
| Trainable Parameters | 8.95M |


### 3.3. Training
The training process follows Algorithm 1 of the original paper.

For each training sample, a random timestep and Gaussian noise are sampled. The U-Net learns to predict the sampled noise using the simplified training objective:

$$L_{\text{simple}} = \mathbb{E}_{x_0,t,\epsilon}\left[\left\|\epsilon - \epsilon_\theta(x_t,t)\right\|^2\right]$$

The model is optimized using the mean squared error (MSE) between the actual and predicted noise.


### 3.4. Reverse Process

The reverse diffusion process follows Algorithm 2 of the original paper.

Starting from standard Gaussian noise, the model iteratively predicts noise and estimates the mean of the reverse transition distribution.

$$\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha_t}}}\epsilon_\theta(x_t,t)\right)$$

The previous sample is generated as:

$$x_{t-1} = \mu_\theta(x_t,t) + \sigma_t z$$

The current implementation uses a fixed reverse variance of $\sigma_t^2=\beta_t$ and records intermediate samples to visualize the denoising trajectory.



## 4. Experimental Results


### 4.1. Experimental Setup

| Configuration | Value |
|---|---|
| Framework | PyTorch |
| Environment | Google Colab |
| Dataset | MNIST |
| Image Resolution | 32 × 32 |
| Batch Size | 32 |
| Epochs | 1 |
| Training Steps | 1,875 |
| Optimizer | Adam |
| Learning Rate | 2e-4 |
| Diffusion Timesteps | 1,000 |
| Noise Schedule | Linear |
| Beta Start | 1e-4 |
| Beta End | 0.02 |
| Loss Function | MSE |


### 4.2. Training Loss

The training loss starts near 1, decreases rapidly during the early stages, and then decreases more gradually.

![Training Loss](assets/training_loss.png)


### 4.3. Generated Samples

The following images are generated from Gaussian noise using the U-Net trained for one epoch.

![Generated MNIST Samples](assets/generated_samples.png)

Although several recognizable digits are generated, some samples still contain irregular shapes and incomplete strokes.



## 5. Observations

- A linear increase in beta does not result in a linear decrease in signal strength. The cumulative product of alpha determines how quickly the original signal disappears.
- Different noise schedules produce different SNR curves, suggesting that the noise schedule plays an important role in the diffusion process.
- During reverse sampling, recognizable digit structures begin to emerge around timesteps 500-400 in the observed samples. The remaining steps gradually refine their shapes and remove noise.
- Even after only one epoch, the model generates several recognizable MNIST digits. However, some samples remain incomplete or distorted.
- A low noise prediction loss does not necessarily guarantee high-quality image generation. Further evaluation is required to understand the relationship between training loss and sample quality.



## 6. Future Work

- [ ] Refactor the notebook-based implementation into a modular Python codebase.
- [ ] Visualize the U-Net architecture and tensor transformations.
- [ ] Extend the implementation from MNIST to CIFAR-10.
- [ ] Compare linear, cosine, and JSD noise schedules under consistent training conditions.
- [ ] Track and compare experiments using Weights & Biases.
- [ ] Evaluate generation quality using quantitative metrics such as FID.
- [ ] Explore more efficient sampling methods.


### Research Interest

I am interested in investigating when meaningful image structures emerge during the reverse diffusion process.

If sufficient structural information can be obtained at an intermediate timestep, switching to a more efficient sampling method may help reduce computational cost while preserving generation quality.

I would like to explore this possibility in future experiments.


## 7. References

- Ho, J., Jain, A., & Abbeel, P. (2020).
  [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
  NeurIPS 2020.

- [Official DDPM Implementation](https://github.com/hojonathanho/diffusion)
