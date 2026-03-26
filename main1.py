# main.py - Unified Entry Point for the HNRS Web Application
import os
import sys

# Ensure the root directory is in the path so we can import 'src'
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Import the Flask application from your web module
try:
    from src.gui.web_app import app
except ImportError as e:
    print(f"CRITICAL ERROR: Could not import web_app. {e}")
    sys.exit(1)

def check_system_integrity():
    """Verify that models and directories are correctly set up before launch."""
    print("--- HNRS Project Framework 2026 ---")
    print("Initializing System Integrity Check...")
    
    cnn_path = 'models/best_cnn.pth'
    mlp_path = 'models/best_mlp.pth'
    upload_dir = 'data/raw'
    
    status = True
    
    # 1. Check for CNN (Primary Model)
    if os.path.exists(cnn_path):
        print(f"✅ CNN Model: FOUND at {cnn_path}")
    else:
        print(f"❌ CNN Model: MISSING! (Required for Task 3 & 4)")
        status = False
        
    # 2. Check for MLP (Comparison Model)
    if os.path.exists(mlp_path):
        print(f"✅ MLP Model: FOUND at {mlp_path}")
    else:
        print(f"⚠️  MLP Model: MISSING! (Model comparison feature will not work)")
    
    # 3. Ensure upload directory exists
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
        print(f"📁 Directory Created: {upload_dir}")
        
    return status

if __name__ == "__main__":
    # Perform pre-flight checks
    if check_system_integrity():
        print("\n🚀 All systems green! Launching Web Interface...")
        print("🔗 Server URL: http://127.0.0.1:5000")
        print("💡 Action: Press 'Ctrl+C' to terminate the session.")
        
        # Start the Flask development server
        app.run(debug=True, port=5000)
    else:
        print("\n🚫 Startup Aborted: Please train your models before running the UI.")
        print("💡 Fix: Run 'python -m src.train' to generate model weights.")
        sys.exit(1)