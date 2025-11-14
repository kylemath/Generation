#!/usr/bin/env python3
"""
Continuous Image Generator - Generates variations until user stops
"""

import argparse
import os
import torch
import time
import threading
from PIL import Image
from image_generator import LocalImageGenerator
import random

class ContinuousGenerator:
    def __init__(self, model_name="flux"):
        self.generator = LocalImageGenerator(model_name=model_name)
        self.running = False
        self.iteration = 0
        
    def generate_loop(self, prompt, negative_prompt="", width=1024, height=1024, 
                     num_inference_steps=None, guidance_scale=None, base_seed=None,
                     output_prefix="generated"):
        """Continuously generate images with different seeds"""
        
        print(f"🎨 Starting continuous generation...")
        print(f"📝 Prompt: {prompt}")
        print(f"⏹️  Press ENTER to stop generation\n")
        
        self.running = True
        self.iteration = 0
        
        # Set model defaults
        model_name = self.generator.model_name
        if model_name == "flux":
            steps = num_inference_steps or 1
            guidance = 0.0
        else:
            steps = num_inference_steps or 20
            guidance = guidance_scale if guidance_scale is not None else 7.5
        
        while self.running:
            self.iteration += 1
            
            # Generate unique seed for each iteration
            if base_seed is not None:
                seed = base_seed + self.iteration
            else:
                seed = random.randint(1, 1000000)
            
            # Create unique filename
            timestamp = int(time.time())
            filename = f"{output_prefix}_{self.iteration:03d}_seed{seed}_{timestamp}.png"
            
            print(f"🔄 Generating image {self.iteration} (seed: {seed})...")
            
            try:
                image = self.generator.generate_text_to_image(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    seed=seed
                )
                
                if image:
                    self.generator.save_image(image, filename)
                    print(f"✅ Saved: {filename}")
                else:
                    print(f"❌ Failed to generate image {self.iteration}")
                    
            except Exception as e:
                print(f"❌ Error generating image {self.iteration}: {e}")
            
            # Small delay between generations
            time.sleep(0.5)
        
        print(f"\n🎉 Generation stopped. Created {self.iteration} images!")
    
    def stop(self):
        """Stop the generation loop"""
        self.running = False

def wait_for_enter(generator):
    """Wait for user to press Enter and stop generation"""
    input()  # Wait for Enter
    generator.stop()

def main():
    parser = argparse.ArgumentParser(description="Continuous AI Image Generator")
    parser.add_argument("--prompt", "-p", required=True, help="Text prompt for image generation")
    parser.add_argument("--negative", "-n", default="", help="Negative prompt (what to avoid)")
    parser.add_argument("--model", "-m", choices=["flux", "sdxl"], default="flux", 
                       help="Model to use (flux=fast, sdxl=quality)")
    parser.add_argument("--width", "-w", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--steps", "-s", type=int, help="Number of inference steps")
    parser.add_argument("--guidance", "-g", type=float, help="Guidance scale")
    parser.add_argument("--base-seed", type=int, help="Base seed (will increment for each image)")
    parser.add_argument("--prefix", default="variation", help="Output filename prefix")
    
    args = parser.parse_args()
    
    print("🚀 Continuous AI Image Generator")
    print("=" * 50)
    
    # Initialize generator
    try:
        generator = ContinuousGenerator(model_name=args.model)
    except Exception as e:
        print(f"❌ Failed to initialize generator: {e}")
        return
    
    # Start input listener in separate thread
    input_thread = threading.Thread(target=wait_for_enter, args=(generator,))
    input_thread.daemon = True
    input_thread.start()
    
    # Start generation loop
    try:
        generator.generate_loop(
            prompt=args.prompt,
            negative_prompt=args.negative,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            base_seed=args.base_seed,
            output_prefix=args.prefix
        )
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user (Ctrl+C)")
        generator.stop()

if __name__ == "__main__":
    main()
