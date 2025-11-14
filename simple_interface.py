#!/usr/bin/env python3
"""
Simple Gradio Interface for Local AI Image Generator
Compatible with Gradio 3.50.2 - Fixed version that works!
"""

import gradio as gr
import torch
from PIL import Image
import os
import warnings
warnings.filterwarnings("ignore")

# Import our image generator
from image_generator import LocalImageGenerator

# Global generator instances
flux_gen = None
sdxl_gen = None

def get_generator(model_name):
    """Get or create generator instance"""
    global flux_gen, sdxl_gen
    
    if model_name == "flux":
        if flux_gen is None:
            flux_gen = LocalImageGenerator(model_name="flux")
        return flux_gen
    else:
        if sdxl_gen is None:
            sdxl_gen = LocalImageGenerator(model_name="sdxl")
        return sdxl_gen

def generate_image(prompt, model, width, height, steps, guidance, seed):
    """Simple image generation function"""
    
    if not prompt or not prompt.strip():
        return None, "Please enter a prompt"
    
    try:
        print(f"🎨 Generating: {prompt[:50]}...")
        
        generator = get_generator(model)
        
        # Set defaults based on model
        if model == "flux":
            steps = max(1, min(steps or 1, 4))  # SDXL Turbo: 1-4 steps
            guidance = 0.0  # Turbo doesn't use guidance
        else:
            steps = steps or 20
            guidance = guidance if guidance is not None else 7.5
        
        image = generator.generate_text_to_image(
            prompt=prompt,
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            seed=int(seed) if seed else None
        )
        
        if image:
            return image, f"✅ Generated with {model.upper()}"
        else:
            return None, "❌ Generation failed"
            
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

def create_simple_interface():
    """Create a simple, working Gradio interface using gr.Interface"""
    
    # Use simple Interface instead of Blocks to avoid schema issues
    interface = gr.Interface(
        fn=generate_image,
        inputs=[
            gr.Textbox(
                label="Prompt",
                placeholder="A beautiful landscape...",
                lines=3
            ),
            gr.Radio(
                choices=["flux", "sdxl"],
                value="flux",
                label="Model"
            ),
            gr.Slider(512, 1024, 1024, step=64, label="Width"),
            gr.Slider(512, 1024, 1024, step=64, label="Height"),
            gr.Slider(1, 50, 1, step=1, label="Steps"),
            gr.Slider(0, 20, 0, step=0.5, label="Guidance"),
            gr.Number(label="Seed (optional)", precision=0, value=None)
        ],
        outputs=[
            gr.Image(label="Generated Image"),
            gr.Textbox(label="Status")
        ],
        title="🎨 Local AI Image Generator",
        description="Generate images locally using FLUX.1 or Stable Diffusion XL",
        examples=[
            ["A serene mountain lake at sunset", "flux", 1024, 1024, 1, 0, None],
            ["A futuristic city skyline", "sdxl", 1024, 1024, 20, 7.5, 42]
        ]
    )
    
    return interface

def main():
    """Launch the simple interface"""
    
    print("🚀 Starting Simple Local AI Image Generator...")
    
    interface = create_simple_interface()
    
    try:
        interface.launch(
            server_name="127.0.0.1",
            server_port=7860,
            inbrowser=True,
            share=False
        )
    except Exception as e:
        print(f"❌ Error launching interface: {e}")
        print("💡 Try running the CLI instead:")
        print("python image_generator.py -p 'your prompt here'")

if __name__ == "__main__":
    main()
