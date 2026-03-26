import os
import sys
from flask import Flask, render_template, request, jsonify

# Đảm bảo Python tìm thấy các module trong thư mục 'src'
# Tính toán đường dẫn gốc của dự án
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(root_path)

from src.evaluate import test_full_pipeline

# Khởi tạo Flask với đường dẫn cụ thể cho templates và static
app = Flask(__name__, 
            template_folder='templates', 
            static_folder='static')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    # Lưu ảnh vào thư mục raw hiện tại của bạn
    upload_path = os.path.join(root_path, 'data', 'raw', 'web_upload.png')
    file.save(upload_path)

    try:
        # Gọi hàm tích hợp từ Task 4
        # Hàm này sẽ tự gọi Preprocessing, Segmentation và CNN Model
        result = test_full_pipeline(upload_path)
        return jsonify({'result': result})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=5000)