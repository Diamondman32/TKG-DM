import os
import torch
from diffusers import AutoPipelineForText2Image, DDIMScheduler

from config import *
from utils import set_random_seed, tkg_noise

class StableDiffusionGenerator:
    def __init__(self, method: str, device: str, seed: int):
        """
        Initialization:
        - method: "gbp" or "tkg"
        - device: the device to use (e.g., "cuda:0")
        - seed: random seed for reproducibility
        """
        self.method = method
        self.use_tkg = self.method in ("tkg", "tkg_sa")
        self.device = device
        self.seed = seed
        self.pipe = self.initialize_pipeline()

    def initialize_pipeline(self):
        """Initialize the Stable Diffusion pipeline including its scheduler."""
        scheduler = DDIMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
        pipe = AutoPipelineForText2Image.from_pretrained(
            MODEL_ID,
            scheduler=scheduler,
            safety_checker=None,
            torch_dtype=torch.float16,
            variant="fp16",
        ).to(self.device)
        return pipe

    def generate_images(
        self,
        base_prompts: list,
        active_prompts: str,
        negative_prompts: str,
        guidance_scale: float = 7.5,
        latent_size: int = 128,
        steps: int = 50
    ):
        """
        Generate images based on the specified prompts.
        - base_prompts: list of base prompts
        - active_prompts: additional detailed prompts
        - negative_prompts: prompts for elements to exclude
        """
        # Adjust prompts based on the chosen method
        if self.use_tkg:
            prompts = base_prompts
        else:
            gbp = "isolated on a solid green background"
            prompts = [f"{prompt} {gbp}" for prompt in base_prompts]

        generated_images = []
        for prompt in prompts:
            # Reset the random seed each time to ensure reproducibility
            _ = set_random_seed(self.seed)
            latents = torch.randn((1, 4, latent_size, latent_size), device=self.device, dtype=torch.float16)
            if self.use_tkg:
                latents = tkg_noise(latents, shift="auto") if self.method == "tkg_sa" else tkg_noise(latents)
            with torch.no_grad():
                image = self.pipe(
                    prompt=prompt + active_prompts,
                    negative_prompt=negative_prompts,
                    latents=latents,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                ).images[0]
            generated_images.append(image)
        return prompts, generated_images
    
    def run_trials(self):
        """
        Runs trials that generate images for each seed, prompt, sigma, and shift in config.py
        """
        os.makedirs(OUT_DIR, exist_ok=True)

        for seed in SEEDS:
            for ki, (key, prompts) in enumerate(PROMPTS.items()):
                if key in {'backpack', 'bottle'}: # YOLO struggles to detect these so we are avoiding them
                    continue
                for pi, prompt in enumerate(prompts):
                    g = set_random_seed(10000 * seed + 100 * ki + pi)
                    latent_size = 128
                    latents = torch.randn((1, 4, latent_size, latent_size), dtype=torch.float16, generator=g)
                    for sigma in SIGMAS:
                        for shift in SHIFTS:
                            # Ex: outputs/trials/cat_1_s0.25_k0.07_seed1234.png
                            path = f"{OUT_DIR}/{key}_{pi}_s{sigma:.2f}_k{shift:.2f}_seed{seed}.png"
                            if os.path.exists(path):
                                continue
                            new_latents = tkg_noise(latents, sigma, shift)
                            with torch.no_grad():
                                image = self.pipe(
                                    prompt=prompt + ACTIVE_PROMPTS,
                                    negative_prompt=NEGATIVE_PROMPTS,
                                    latents=new_latents,
                                    num_inference_steps=STEPS,
                                    guidance_scale=7.5,
                                ).images[0]
                            image.save(path)
                            print(path, flush=True)

    def run_comparison(self, fixed_shift: float = 0.07):
        """
        Compares the paper's fixed shift against our size-aware shift.
        """
        from utils import size_aware_shift
        for seed in SEEDS:
            for ki, (key, prompts) in enumerate(PROMPTS.items()):
                if key in {'backpack', 'bottle'}: # YOLO struggles to detect these so we are avoiding them
                    continue
                for pi, prompt in enumerate(prompts):
                    g = set_random_seed(10000 * seed + 100 * ki + pi)
                    latents = torch.randn((1, 4, 128, 128), dtype=torch.float16, generator=g)
                    for sigma in SIGMAS:
                        for tag, shift in (("fixed", fixed_shift), ("auto", size_aware_shift(sigma))):
                            d = f"{OUT_DIR}_compare/{tag}"
                            os.makedirs(d, exist_ok=True)
                            path = f"{d}/{key}_{pi}_s{sigma:.2f}_k{shift:.2f}_seed{seed}.png"
                            if os.path.exists(path):
                                continue
                            with torch.no_grad():
                                image = self.pipe(
                                    prompt=prompt + ACTIVE_PROMPTS,
                                    negative_prompt=NEGATIVE_PROMPTS,
                                    latents=tkg_noise(latents, sigma, shift),
                                    num_inference_steps=STEPS,
                                    guidance_scale=7.5,
                                ).images[0]
                            image.save(path)
                            print(path, flush=True)
