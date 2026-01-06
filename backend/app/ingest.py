import os
import kagglehub
import pandas as pd
import numpy as np
import json
import shutil
import pickle
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import xgboost as xgb
from tqdm import tqdm

# --- Configuration ---
SAMPLE_SIZE = 50000 
BATCH_SIZE = 64
UPLOAD_CHUNK = 1000
MAX_WORKERS = 20

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = 6333
COLLECTION_NAME = "fashion_items"
MODEL_PATH = "data/valuation_model.json"
ENCODER_PATH = "data/brand_map.json"
METRICS_PATH = "data/model_metrics.json"
IMAGE_STORE = "data/images"

print("Initializing data ingestion pipeline...")

# 1. Dataset Acquisition
print("Downloading Myntra dataset via KaggleHub...")
path = kagglehub.dataset_download("ronakbokaria/myntra-products-dataset")
csv_file = None
for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith(".csv"):
            csv_file = os.path.join(root, file)
            break

if not csv_file:
    raise FileNotFoundError("Dataset CSV not found.")

df = pd.read_csv(csv_file, on_bad_lines='skip')
# Standardize column names
df.columns = [c.lower().strip() for c in df.columns]
# Drop rows missing critical data (image, price, brand)
df = df.dropna(subset=['img', 'price', 'seller']) 
df['img'] = df['img'].astype(str)

if len(df) > SAMPLE_SIZE: 
    df = df.sample(SAMPLE_SIZE, random_state=42)

# 2. Image Loading (Resume Capability)
print("Loading validated images from local store...")
vectors = []
prices = []
brands = []
metadata_final = []
encoder = SentenceTransformer('clip-ViT-B-32')

valid_paths = []
for idx, row in df.iterrows():
    path = os.path.join(IMAGE_STORE, f"{idx}.jpg")
    # Verify file existence and size integrity
    if os.path.exists(path) and os.path.getsize(path) > 0:
        valid_paths.append({
            'path': path, 
            'price': row['price'], 
            'name': row.get('name'), 
            'id': idx, 
            'brand': str(row.get('seller', 'Unknown')).lower()
        })

print(f"Validated {len(valid_paths)} images for processing.")

# 3. Vectorization (CLIP)
print("Generating visual embeddings (ViT-B-32)...")
for i in tqdm(range(0, len(valid_paths), BATCH_SIZE)):
    batch = valid_paths[i:i+BATCH_SIZE]
    try:
        imgs = [Image.open(b['path']) for b in batch]
        embs = encoder.encode(imgs)
        
        for j, emb in enumerate(embs):
            vectors.append(emb.tolist())
            prices.append(batch[j]['price'])
            brands.append(batch[j]['brand'])
            metadata_final.append(batch[j])
    except Exception as e:
        continue

# 4. Feature Engineering: Target Encoding & Log Transformation
print("Applying Target Encoding and Log-Transformation...")
brand_series = pd.Series(brands)
price_series = pd.Series(prices)

# Log-transform prices to handle skewness in luxury vs budget items
log_prices = np.log1p(prices) 
log_brand_df = pd.DataFrame({'brand': brand_series, 'price': log_prices})

# Calculate mean log-price per brand
brand_stats = log_brand_df.groupby('brand')['price'].mean()
global_log_mean = log_prices.mean()
brand_map = brand_stats.to_dict()

# Serialize the brand map for API inference
with open(ENCODER_PATH, 'w') as f:
    json.dump({"map": brand_map, "global_mean": global_log_mean, "is_log": True}, f)

# Map brands to their average log-value
X_brand_encoded = brand_series.map(brand_map).fillna(global_log_mean).values.reshape(-1, 1)

# Combine Embeddings + Brand Feature
X_image = np.array(vectors)
X_combined = np.hstack((X_image, X_brand_encoded)) 
y = log_prices

# 5. Model Training (XGBoost)
print("Training XGBoost Regressor (Log Space)...")
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.1, random_state=42)

regressor = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=2000,
    learning_rate=0.01,
    max_depth=10,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1
)
regressor.fit(X_train, y_train)

# Evaluation
preds_log = regressor.predict(X_test)
# Inverse transform to get real currency metrics
preds_real = np.expm1(preds_log) 
y_test_real = np.expm1(y_test)   

metrics = {
    "MAE": round(float(mean_absolute_error(y_test_real, preds_real)), 2),
    "R2_Score": round(float(r2_score(y_test_real, preds_real)), 4),
    "Dataset_Size": len(vectors),
    "Note": "Log-Transformed Training"
}
print(f"Training Metrics: {json.dumps(metrics, indent=2)}")

# Save artifacts
regressor.save_model(MODEL_PATH)
with open(METRICS_PATH, "w") as f: json.dump(metrics, f)

# 6. Vector Database Upsert
print("Indexing vectors in Qdrant...")
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=512, distance=Distance.COSINE),
)

for i in tqdm(range(0, len(metadata_final), UPLOAD_CHUNK)):
    chunk = metadata_final[i : i + UPLOAD_CHUNK]
    vecs = vectors[i : i + UPLOAD_CHUNK]
    points = [
        PointStruct(
            id=item['id'], 
            vector=vecs[j], 
            payload={
                "product_display_name": item['name'], 
                "price": item['price'], 
                "brand": item['brand'], 
                "image_path": item['path']
            }
        ) for j, item in enumerate(chunk)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)

print("Pipeline execution complete.")
