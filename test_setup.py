#!/usr/bin/env python3
"""
Test script to verify the image generation setup works correctly
"""

import torch
import sys
import os

def test_dependencies():
    """Test if all required dependencies are available"""
    print("🔍 Testing dependencies...")
    
    try:
        import torch
        import torchvision
        import diffusers
        import transformers
        import PIL
        import gradio
        print("✅ All core dependencies available")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        return False

def test_device():
    """Test device availability"""
    print("🖥️  Testing device availability...")
    
    if torch.backends.mps.is_available():
        device = "mps"
        print("✅ MPS (Apple Silicon) acceleration available")
    elif torch.cuda.is_available():
        device = "cuda"
        print("✅ CUDA acceleration available")
    else:
        device = "cpu"
        print("⚠️  Using CPU (slower but functional)")
    
    print(f"🎯 Selected device: {device}")
    return device

def test_model_loading():
    """Test if we can load model information (without downloading)"""
    print("📦 Testing model availability...")
    
    try:
        from diffusers import FluxPipeline, StableDiffusionXLPipeline
        
        # Just test if we can access model info
        print("✅ FLUX model class available")
        print("✅ SDXL model class available")
        
        return True
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Local AI Image Generator Setup")
    print("=" * 50)
    
    # Test dependencies
    deps_ok = test_dependencies()
    if not deps_ok:
        print("\n❌ Setup incomplete - missing dependencies")
        return False
    
    # Test device
    device = test_device()
    
    # Test models
    models_ok = test_model_loading()
    if not models_ok:
        print("\n❌ Model setup issues detected")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 Setup test completed successfully!")
    print("\n📋 Next steps:")
    print("1. Launch web interface: python gradio_interface.py")
    print("2. Or use CLI: python image_generator.py -p 'your prompt here'")
    print("\n💡 Note: Models will download (~6GB each) on first use")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
