from flask import Flask, render_template, request
import joblib
import os
import numpy as np
import cv2

app = Flask(__name__)

# Path update: Ab hum image_data folder se models uthayenge
model_path = "image_data"

try:
    # Models load ho rahe hain
    models = {
        "knn": joblib.load(os.path.join(model_path, 'knn_model.pkl')),
        "dt": joblib.load(os.path.join(model_path, 'dt_model.pkl')),
        "nb": joblib.load(os.path.join(model_path, 'nb_model.pkl'))
    }
    print("✅ Heart Disease Models Loaded!")
except Exception as e:
    print(f"⚠️ Error: Models nahi mile! Pehle train_models.py run karein. Details: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return render_template('index.html', prediction_text="Error: Koi file select nahi ki!")
        
    file = request.files['image']
    model_type = request.form.get('model_type')
    
    if file.filename == '':
        return render_template('index.html', prediction_text="Error: Image select karein!")

    if file:
        # Image processing
        img_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(img_bytes, cv2.IMREAD_GRAYSCALE)
        
        # Resize to 28x28 kyunke Fashion MNIST ka size yahi hota hai
        img_resized = cv2.resize(img, (28, 28)).flatten().reshape(1, -1) / 255.0
        
        # Prediction logic
        prediction = models[model_type].predict(img_resized)
        
        # Results mapping as per your request
        # 0 = Normal, 1 = Heart Disease
        result = "Heart Condition: NORMAL ❤️" if prediction[0] == 0 else "Heart Condition: DISEASE DETECTED ⚠️"
        
        return render_template('index.html', prediction_text=f"Model: {model_type.upper()} | Result: {result}")

if __name__ == "__main__":
    app.run(debug=True)