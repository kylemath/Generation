#!/usr/bin/env python3
"""
Gradio Web Interface for Local AI Image Generator
Provides an easy-to-use web interface for image generation
"""

import gradio as gr
import torch
from PIL import Image
import os
import time
from image_generator import LocalImageGenerator

class WebImageGenerator:
    def __init__(self):
        self.flux_generator = None
        self.sdxl_generator = None
        self.current_model = None
    
    def get_generator(self, model_name):
        """Get or create generator for specified model"""
        if model_name == "flux":
            if self.flux_generator is None:
                self.flux_generator = LocalImageGenerator(model_name="flux")
            return self.flux_generator
        else:  # sdxl
            if self.sdxl_generator is None:
                self.sdxl_generator = LocalImageGenerator(model_name="sdxl")
            return self.sdxl_generator
    
    def generate_text_to_image(self, prompt, negative_prompt, model, width, height, 
                              steps, guidance, seed, progress=gr.Progress()):
        """Generate image from text with progress tracking"""
        
        if not prompt.strip():
            return None, "Please enter a prompt"
        
        try:
            progress(0.1, desc="Loading model...")
            generator = self.get_generator(model)
            
            progress(0.3, desc="Generating image...")
            
            # Set model-specific defaults
            if model == "flux":
                steps = steps or 4
                guidance = guidance if guidance is not None else 0.0
            else:
                steps = steps or 20
                guidance = guidance if guidance is not None else 7.5
            
            image = generator.generate_text_to_image(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=int(width),
                height=int(height),
                num_inference_steps=int(steps),
                guidance_scale=float(guidance),
                seed=int(seed) if seed else None
            )
            
            progress(1.0, desc="Complete!")
            
            if image:
                return image, f"✅ Generated successfully with {model.upper()}"
            else:
                return None, "❌ Generation failed"
                
        except Exception as e:
            return None, f"❌ Error: {str(e)}"
    
    def generate_image_to_image(self, prompt, negative_prompt, input_image, strength,
                               model, steps, guidance, seed, progress=gr.Progress()):
        """Generate image from image + text with progress tracking"""
        
        if not prompt.strip():
            return None, "Please enter a prompt"
        
        if input_image is None:
            return None, "Please upload an input image"
        
        if model == "flux":
            return None, "⚠️ Image-to-image not yet supported with FLUX model"
        
        try:
            progress(0.1, desc="Loading model...")
            generator = self.get_generator(model)
            
            progress(0.3, desc="Processing image...")
            
            # Save uploaded image temporarily
            temp_path = "temp_input.png"
            input_image.save(temp_path)
            
            image = generator.generate_image_to_image(
                prompt=prompt,
                init_image_path=temp_path,
                strength=float(strength),
                negative_prompt=negative_prompt,
                num_inference_steps=int(steps or 20),
                guidance_scale=float(guidance if guidance is not None else 7.5),
                seed=int(seed) if seed else None
            )
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            progress(1.0, desc="Complete!")
            
            if image:
                return image, f"✅ Generated successfully with {model.upper()}"
            else:
                return None, "❌ Generation failed"
                
        except Exception as e:
            return None, f"❌ Error: {str(e)}"

def create_interface():
    """Create and configure the Gradio interface"""
    
    web_generator = WebImageGenerator()
    
    with gr.Blocks(title="🎨 Local AI Image Generator", theme=gr.themes.Soft()) as interface:
        
        gr.Markdown("""
        # 🎨 Local AI Image Generator
        Generate cutting-edge images locally using FLUX.1 or Stable Diffusion XL
        """)
        
        with gr.Tabs():
            # Text-to-Image Tab
            with gr.TabItem("✨ Text-to-Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        txt_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="A beautiful landscape with mountains and a lake at sunset...",
                            lines=3
                        )
                        txt_negative = gr.Textbox(
                            label="Negative Prompt (Optional)",
                            placeholder="blurry, low quality, distorted...",
                            lines=2
                        )
                        
                        with gr.Row():
                            txt_model = gr.Radio(
                                choices=["flux", "sdxl"],
                                value="flux",
                                label="Model",
                                info="FLUX = cutting-edge quality, SDXL = faster"
                            )
                        
                        with gr.Row():
                            txt_width = gr.Slider(512, 2048, 1024, step=64, label="Width")
                            txt_height = gr.Slider(512, 2048, 1024, step=64, label="Height")
                        
                        with gr.Row():
                            txt_steps = gr.Slider(1, 50, None, step=1, label="Steps (auto if empty)")
                            txt_guidance = gr.Slider(0, 20, None, step=0.5, label="Guidance (auto if empty)")
                        
                        txt_seed = gr.Number(label="Seed (Optional)", precision=0)
                        txt_generate = gr.Button("🎨 Generate Image", variant="primary")
                    
                    with gr.Column(scale=1):
                        txt_output = gr.Image(label="Generated Image", type="pil")
                        txt_status = gr.Textbox(label="Status", interactive=False)
                
                txt_generate.click(
                    fn=web_generator.generate_text_to_image,
                    inputs=[txt_prompt, txt_negative, txt_model, txt_width, txt_height, 
                           txt_steps, txt_guidance, txt_seed],
                    outputs=[txt_output, txt_status]
                )
            
            # Image-to-Image Tab
            with gr.TabItem("🖼️ Image-to-Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="Transform this image into...",
                            lines=3
                        )
                        img_negative = gr.Textbox(
                            label="Negative Prompt (Optional)",
                            placeholder="blurry, low quality, distorted...",
                            lines=2
                        )
                        img_input = gr.Image(label="Input Image", type="pil")
                        
                        img_strength = gr.Slider(
                            0.0, 1.0, 0.75, step=0.05,
                            label="Strength",
                            info="How much to change the input image"
                        )
                        
                        img_model = gr.Radio(
                            choices=["sdxl"],
                            value="sdxl",
                            label="Model",
                            info="FLUX img2img coming soon"
                        )
                        
                        with gr.Row():
                            img_steps = gr.Slider(1, 50, 20, step=1, label="Steps")
                            img_guidance = gr.Slider(0, 20, 7.5, step=0.5, label="Guidance")
                        
                        img_seed = gr.Number(label="Seed (Optional)", precision=0)
                        img_generate = gr.Button("🎨 Transform Image", variant="primary")
                    
                    with gr.Column(scale=1):
                        img_output = gr.Image(label="Generated Image", type="pil")
                        img_status = gr.Textbox(label="Status", interactive=False)
                
                img_generate.click(
                    fn=web_generator.generate_image_to_image,
                    inputs=[img_prompt, img_negative, img_input, img_strength,
                           img_model, img_steps, img_guidance, img_seed],
                    outputs=[img_output, img_status]
                )
        
        # Examples
        gr.Markdown("""
        ## 💡 Example Prompts
        - **Photorealistic**: "A professional headshot of a person with natural lighting, high detail, 8k"
        - **Artistic**: "An oil painting of a serene forest path, impressionist style, warm colors"
        - **Fantasy**: "A magical crystal cave with glowing crystals, ethereal light, fantasy art"
        - **Architecture**: "Modern minimalist house with large windows, concrete and glass, sunset lighting"
        """)
    
    return interface

def main():
    """Launch the web interface"""
    interface = create_interface()
    
    print("🚀 Starting Local AI Image Generator Web Interface...")
    print("📱 The interface will open in your browser automatically")
    
    interface.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True
    )

if __name__ == "__main__":
    main()
