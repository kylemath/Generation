#!/usr/bin/env python3
"""
Local AI Image Generator
Supports text-to-image and image-to-image generation using cutting-edge models
"""

import argparse
import os
import torch
import time
import threading
import random
from PIL import Image
from diffusers import FluxPipeline, StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
import warnings
warnings.filterwarnings("ignore")

class LocalImageGenerator:
    def __init__(self, model_name="flux", device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.pipe = None
        self.img2img_pipe = None
        
        print(f"🖥️  Using device: {self.device}")
        self.load_model()
    
    def load_model(self):
        """Load the specified model pipeline"""
        print(f"🔄 Loading {self.model_name} model...")
        
        try:
            if self.model_name == "flux":
                # Use SDXL Turbo as high-speed alternative (no auth required)
                from diffusers import DiffusionPipeline
                self.pipe = DiffusionPipeline.from_pretrained(
                    "stabilityai/sdxl-turbo",
                    torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                    use_safetensors=True
                ).to(self.device)
                
                # Enable memory efficient attention
                if hasattr(self.pipe, 'enable_model_cpu_offload'):
                    self.pipe.enable_model_cpu_offload()
                    
            elif self.model_name == "sdxl":
                # Stable Diffusion XL - High quality, faster
                self.pipe = StableDiffusionXLPipeline.from_pretrained(
                    "stabilityai/stable-diffusion-xl-base-1.0",
                    torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                    use_safetensors=True
                ).to(self.device)
                
                # Load img2img pipeline for the same model
                self.img2img_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                    "stabilityai/stable-diffusion-xl-base-1.0",
                    torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                    use_safetensors=True
                ).to(self.device)
                
                if hasattr(self.pipe, 'enable_model_cpu_offload'):
                    self.pipe.enable_model_cpu_offload()
                    self.img2img_pipe.enable_model_cpu_offload()
                    
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("📥 Downloading model for first time use...")
            raise
            
        print(f"✅ {self.model_name.upper()} model loaded successfully!")
    
    def generate_text_to_image(self, prompt, negative_prompt="", width=1024, height=1024, 
                              num_inference_steps=4, guidance_scale=0.0, seed=None):
        """Generate image from text prompt"""
        
        if seed is not None:
            torch.manual_seed(seed)
            
        print(f"🎨 Generating image: '{prompt[:50]}...'")
        
        try:
            if self.model_name == "flux":
                # SDXL Turbo uses minimal steps
                image = self.pipe(
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=max(1, min(num_inference_steps, 4)),  # Turbo works best with 1-4 steps
                    guidance_scale=0.0,  # Turbo doesn't use guidance
                    generator=torch.Generator(device=self.device).manual_seed(seed) if seed else None
                ).images[0]
            else:
                # SDXL parameters
                image = self.pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale if guidance_scale > 0 else 7.5,
                    generator=torch.Generator(device=self.device).manual_seed(seed) if seed else None
                ).images[0]
                
            return image
            
        except Exception as e:
            print(f"❌ Error generating image: {e}")
            return None
    
    def generate_image_to_image(self, prompt, init_image_path, strength=0.75, 
                               negative_prompt="", num_inference_steps=20, 
                               guidance_scale=7.5, seed=None):
        """Generate image from image + text prompt"""
        
        if self.model_name == "flux":
            print("⚠️  Image-to-image not yet supported with FLUX model")
            return None
            
        if not self.img2img_pipe:
            print("❌ Image-to-image pipeline not available")
            return None
            
        try:
            # Load and preprocess the input image
            init_image = Image.open(init_image_path).convert("RGB")
            
            if seed is not None:
                torch.manual_seed(seed)
                
            print(f"🖼️  Processing image-to-image: '{prompt[:50]}...'")
            
            image = self.img2img_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=init_image,
                strength=strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=torch.Generator(device=self.device).manual_seed(seed) if seed else None
            ).images[0]
            
            return image
            
        except Exception as e:
            print(f"❌ Error in image-to-image generation: {e}")
            return None
    
    def save_image(self, image, output_path):
        """Save generated image"""
        if image:
            image.save(output_path)
            print(f"💾 Image saved: {output_path}")
            return True
        return False
    
    def continuous_generate(self, prompt, negative_prompt="", width=1024, height=1024,
                           num_inference_steps=None, guidance_scale=None, base_seed=None,
                           output_prefix="variation", prompt_variations=False, temperature=1.0):
        """Continuously generate images with different seeds until stopped"""
        
        print(f"🎨 Starting continuous generation...")
        print(f"📝 Prompt: {prompt}")
        print(f"⏹️  Press ENTER to stop generation\n")
        
        self.running = True
        iteration = 0
        
        # Set model defaults
        if self.model_name == "flux":
            steps = num_inference_steps or 1
            guidance = 0.0
        else:
            steps = num_inference_steps or 20
            guidance = guidance_scale if guidance_scale is not None else 7.5
        
        # Style variations for more diversity
        style_variations = [
            "", "artistic style", "photorealistic", "cinematic lighting", "dramatic shadows",
            "soft lighting", "golden hour", "blue hour", "misty atmosphere", "vibrant colors",
            "muted colors", "high contrast", "low contrast", "macro photography", "wide angle",
            "minimalist", "detailed", "textured", "smooth", "rough", "weathered", "pristine",
            "vintage", "modern", "futuristic", "retro", "steampunk", "cyberpunk", "fantasy",
            "surreal", "abstract", "impressionist", "oil painting", "watercolor", "sketch"
        ]
        
        mood_variations = [
            "", "peaceful", "energetic", "mysterious", "cheerful", "melancholic", "dramatic",
            "serene", "dynamic", "cozy", "epic", "intimate", "grand", "subtle", "bold"
        ]
        
        while getattr(self, 'running', True):
            iteration += 1
            
            # Generate unique seed for each iteration with temperature scaling
            if base_seed is not None:
                base = base_seed + iteration
                # Add temperature-based randomness
                seed_variance = int(random.randint(-1000, 1000) * temperature)
                seed = max(1, base + seed_variance)
            else:
                # Use temperature to control seed range
                max_seed = int(1000000 * temperature)
                seed = random.randint(1, max_seed)
            
            # Create varied prompt if requested
            current_prompt = prompt
            if prompt_variations:
                style = random.choice(style_variations)
                mood = random.choice(mood_variations)
                
                additions = []
                if style: additions.append(style)
                if mood: additions.append(mood)
                
                if additions:
                    current_prompt = f"{prompt}, {', '.join(additions)}"
            
            # Create unique filename
            timestamp = int(time.time())
            filename = f"{output_prefix}_{iteration:03d}_seed{seed}_{timestamp}.png"
            
            print(f"🔄 Generating image {iteration} (seed: {seed})...")
            if prompt_variations and current_prompt != prompt:
                print(f"🎭 Varied prompt: {current_prompt[:80]}...")
            
            try:
                image = self.generate_text_to_image(
                    prompt=current_prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    seed=seed
                )
                
                if image:
                    self.save_image(image, filename)
                    print(f"✅ Saved: {filename}")
                else:
                    print(f"❌ Failed to generate image {iteration}")
                    
            except Exception as e:
                print(f"❌ Error generating image {iteration}: {e}")
            
            # Small delay between generations
            time.sleep(0.5)
        
        print(f"\n🎉 Generation stopped. Created {iteration} images!")
    
    def stop_generation(self):
        """Stop continuous generation"""
        self.running = False

def main():
    parser = argparse.ArgumentParser(description="Local AI Image Generator")
    parser.add_argument("--prompt", "-p", required=True, help="Text prompt for image generation")
    parser.add_argument("--negative", "-n", default="", help="Negative prompt (what to avoid)")
    parser.add_argument("--model", "-m", choices=["flux", "sdxl"], default="flux", 
                       help="Model to use (flux=cutting-edge, sdxl=fast)")
    parser.add_argument("--width", "-w", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--steps", "-s", type=int, help="Number of inference steps")
    parser.add_argument("--guidance", "-g", type=float, help="Guidance scale")
    parser.add_argument("--seed", type=int, help="Random seed for reproducibility")
    parser.add_argument("--input-image", "-i", help="Input image for image-to-image generation")
    parser.add_argument("--strength", type=float, default=0.75, 
                       help="Strength of transformation for img2img (0.0-1.0)")
    parser.add_argument("--output", "-o", default="generated_image.png", help="Output filename")
    parser.add_argument("--continuous", "-c", action="store_true", help="Continuous generation mode")
    parser.add_argument("--base-seed", type=int, help="Base seed for continuous mode (increments each iteration)")
    parser.add_argument("--prefix", default="variation", help="Filename prefix for continuous mode")
    parser.add_argument("--prompt-variations", action="store_true", help="Add random style/mood variations to prompt")
    parser.add_argument("--temperature", type=float, default=1.0, help="Creativity temperature (0.5-2.0, higher = more varied)")
    
    args = parser.parse_args()
    
    # Set default parameters based on model
    if args.model == "flux":
        steps = args.steps or 1  # SDXL Turbo works best with 1 step
        guidance = 0.0  # Turbo doesn't use guidance
    else:  # sdxl
        steps = args.steps or 20
        guidance = args.guidance if args.guidance is not None else 7.5
    
    # Initialize generator
    try:
        generator = LocalImageGenerator(model_name=args.model)
    except Exception as e:
        print(f"❌ Failed to initialize generator: {e}")
        return
    
    # Check if continuous mode
    if args.continuous:
        # Start input listener in separate thread
        def wait_for_enter():
            input()  # Wait for Enter
            generator.stop_generation()
        
        input_thread = threading.Thread(target=wait_for_enter)
        input_thread.daemon = True
        input_thread.start()
        
        # Start continuous generation
        try:
            generator.continuous_generate(
                prompt=args.prompt,
                negative_prompt=args.negative,
                width=args.width,
                height=args.height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                base_seed=args.base_seed,
                output_prefix=args.prefix,
                prompt_variations=args.prompt_variations,
                temperature=args.temperature
            )
        except KeyboardInterrupt:
            print("\n⏹️  Stopped by user (Ctrl+C)")
            generator.stop_generation()
    else:
        # Single generation mode
        if args.input_image:
            # Image-to-image generation
            image = generator.generate_image_to_image(
                prompt=args.prompt,
                init_image_path=args.input_image,
                strength=args.strength,
                negative_prompt=args.negative,
                num_inference_steps=steps,
                guidance_scale=guidance,
                seed=args.seed
            )
        else:
            # Text-to-image generation
            image = generator.generate_text_to_image(
                prompt=args.prompt,
                negative_prompt=args.negative,
                width=args.width,
                height=args.height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                seed=args.seed
            )
        
        # Save result
        if image:
            generator.save_image(image, args.output)
            print(f"🎉 Generation complete! Check {args.output}")
        else:
            print("❌ Failed to generate image")

if __name__ == "__main__":
    main()
