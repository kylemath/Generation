#!/bin/bash

# Local AI Image Generator Launcher
echo "🎨 Local AI Image Generator"
echo "=========================="

cd /Users/kylemathewson/Generation

# Activate virtual environment
source venv/bin/activate

echo "🔧 Environment activated"

# Check if user wants web interface or CLI
if [ "$1" = "cli" ]; then
    echo "🖥️  Starting CLI mode..."
    echo "Usage: python image_generator.py -p 'your prompt here' --model flux"
    echo ""
    exec bash
elif [ "$1" = "test" ]; then
    echo "🧪 Running setup test..."
    python test_setup.py
else
    echo "🌐 Starting web interface..."
    echo "📱 Opening browser at http://localhost:7860"
    echo "✅ Using Gradio 3.50.2 for compatibility"
    python simple_interface.py
fi
