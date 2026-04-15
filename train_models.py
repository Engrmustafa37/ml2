import os
import cv2
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

# --- 1. Folders Setup ---
# Ab folder ka naam 'heart_disease_dataset' hi banega
base_path = os.path.join("image_data", "heart_disease_dataset")
model_save_path = "image_data"
categories = {"normal": 0, "disease": 7} 

for cat in categories:
    os.makedirs(os.path.join(base_path, cat), exist_ok=True)

# --- 2. Data Download ---
print("Downloading data samples... Please wait.")
(train_images, train_labels), (_, _) = tf.keras.datasets.fashion_mnist.load_data()

# --- 3. Samples Save Karna ---
num_images_to_save = 100 
for cat_name, cat_id in categories.items():
    mask = (train_labels == cat_id)
    images_to_save = train_images[mask][:num_images_to_save] 
    for i, img in enumerate(images_to_save):
        img_path = os.path.join(base_path, cat_name, f"sample_{i}.png")
        cv2.imwrite(img_path, img)
    print(f"✅ {cat_name.upper()} scans saved in folder.")

# --- 4. Training Data Loading ---
data, labels = [], []
for cat_name, _ in categories.items():
    path = os.path.join(base_path, cat_name)
    label = 0 if cat_name == "normal" else 1 
    for img_name in os.listdir(path):
        img_full_path = os.path.join(path, img_name)
        image = cv2.imread(img_full_path, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            data.append(image.flatten())
            labels.append(label)

X = np.array(data) / 255.0
y = np.array(labels)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. Tuning & Training ---
print("\n🔍 Tuning Models...")
param_grid = {'n_neighbors': [3, 5, 7], 'weights': ['uniform', 'distance']}
grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=3)
grid_search.fit(X_train, y_train)

knn = grid_search.best_estimator_
dt = DecisionTreeClassifier(max_depth=10).fit(X_train, y_train)
nb = GaussianNB().fit(X_train, y_train)

# --- 6. Save Models directly inside 'image_data' ---
joblib.dump(knn, os.path.join(model_save_path, 'knn_model.pkl'))
joblib.dump(dt, os.path.join(model_save_path, 'dt_model.pkl'))
joblib.dump(nb, os.path.join(model_save_path, 'nb_model.pkl'))

print("-" * 40)
print(f"✅ SUCCESS: Dataset saved in 'image_data/heart_disease_dataset'")
print(f"✅ SUCCESS: Models saved in 'image_data/'")
print("-" * 40)