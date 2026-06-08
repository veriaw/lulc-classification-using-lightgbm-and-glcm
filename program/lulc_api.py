#!/usr/bin/env python3
"""
Simple LULC Classification API untuk Composite TIFF
Jalankan dengan: python lulc_api.py
"""

from flask import Flask, request, jsonify, send_file
import joblib
import numpy as np
import os
import tempfile
import uuid
from datetime import datetime
import logging
import rasterio
import ee
import geemap
import io

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import libraries untuk geospatial (install jika belum ada)
try:
    import rasterio
    from rasterio.windows import Window
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    GEOSPATIAL_AVAILABLE = True
except ImportError:
    GEOSPATIAL_AVAILABLE = False
    print("⚠️  Warning: rasterio atau matplotlib tidak tersedia")
    print("   Install dengan: pip install rasterio matplotlib")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 2GB

# Global variables
model = None

# Kelas ESA WorldCover yang digunakan (5 kelas)
# Model menggunakan 0-based index (0-4) yang di-map ke class ID ESA
class_names = {
    0: 'Tree cover',           # ESA class 10
    1: 'Cropland',             # ESA class 40
    2: 'Built-up',             # ESA class 50
    3: 'Permanent water bodies',  # ESA class 80
    4: 'Herbaceous wetland'    # ESA class 90
}

# Mapping dari index model (0-4) ke ESA class ID (10,40,50,80,90)
model_to_esa_mapping = {
    0: 10,  # Tree cover
    1: 40,  # Cropland
    2: 50,  # Built-up
    3: 80,  # Permanent water bodies
    4: 90   # Herbaceous wetland
}

# Reverse mapping dari ESA class ID ke model index
esa_to_model_mapping = {v: k for k, v in model_to_esa_mapping.items()}

# Band mapping - sesuaikan dengan composite TIFF Anda
band_indices = {
    'B2': 0,
    'B3': 1,
    'B4': 2,
    'B5': 3,
    'B6': 4,
    'B7': 5,
    'B8': 6,
    'B11': 7,
    'B12': 8,
    'GLCM_contrast': 13,
    'GLCM_diss': 14,
    'GLCM_homogeneity': 15,
    'GLCM_asm': 16,
    'GLCM_energy': 17,
    'GLCM_correlation': 18
}

def load_model(model_path):
    """Load model dari file joblib"""
    global model
    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file tidak ditemukan: {model_path}")
        
        model = joblib.load(model_path)
        logger.info(f"✅ Model berhasil dimuat dari {model_path}")
        return True
    except Exception as e:
        logger.error(f"❌ Error loading model: {str(e)}")
        return False

def calculate_features(bands_data):
    try:
        # Ambil semua band sesuai urutan training (DENGAN GLCM)
        B2 = bands_data.get('B2', 0)
        B3 = bands_data.get('B3', 0)
        B4 = bands_data.get('B4', 0)
        B5 = bands_data.get('B5', 0)
        B6 = bands_data.get('B6', 0)
        B7 = bands_data.get('B7', 0)
        B8 = bands_data.get('B8', 0)
        B11 = bands_data.get('B11', 0)
        B12 = bands_data.get('B12', 0)
        
        # GLCM features
        GLCM_contrast = bands_data.get('GLCM_contrast', 0)
        GLCM_diss = bands_data.get('GLCM_diss', 0)
        GLCM_homogeneity = bands_data.get('GLCM_homogeneity', 0)
        GLCM_asm = bands_data.get('GLCM_asm', 0)
        GLCM_energy = bands_data.get('GLCM_energy', 0)
        GLCM_correlation = bands_data.get('GLCM_correlation', 0)

        features = np.stack([
            B2, B3, B4, B5, B6, B7, B8, B11, B12, 
            GLCM_contrast, GLCM_diss, GLCM_homogeneity,
            GLCM_asm, GLCM_energy, GLCM_correlation
        ], axis=-1)
        return features
    except Exception as e:
        logger.error(f"Error menghitung fitur: {str(e)}")
        raise

def read_tiff(tiff_path):
    """Baca file TIFF dan ekstrak data band"""
    if not GEOSPATIAL_AVAILABLE:
        raise ImportError("rasterio tidak tersedia")
    
    try:
        with rasterio.open(tiff_path) as src:
            # Baca semua band
            data = src.read()
            
            # Organize data berdasarkan band mapping
            bands_data = {}
            for band_name, band_idx in band_indices.items():
                if band_idx < data.shape[0]:
                    bands_data[band_name] = data[band_idx]
            
            metadata = {
                'width': src.width,
                'height': src.height,
                'count': src.count,
                'crs': str(src.crs) if src.crs else None,
                'transform': src.transform
            }
            
            return {
                'bands': bands_data,
                'metadata': metadata,
                'shape': data.shape
            }
            
    except Exception as e:
        logger.error(f"Error membaca TIFF: {str(e)}")
        raise

@app.route('/create_composite', methods=['POST'])
def create_composite():
    """
    Membuat composite TIFF dari bounding box (min_lon, min_lat, max_lon, max_lat)
    dan mengembalikan link download file hasil.
    """
    try:
        # Ambil parameter dari request
        data = request.get_json()
        min_lon = float(data['min_lon'])
        min_lat = float(data['min_lat'])
        max_lon = float(data['max_lon'])
        max_lat = float(data['max_lat'])
        start_date = data.get('start_date', '2023-01-01')
        end_date = data.get('end_date', '2023-12-31')
        scale = int(data.get('scale', 30))

        # Inisialisasi GEE (hanya perlu sekali)
        try:
            ee.Initialize(project='lulc-skripsi')
            logger.info("GEE sudah terinisialisasi")
        except Exception:
            try:
                ee.Authenticate()
                ee.Initialize(project='lulc-skripsi')
                logger.info("GEE berhasil diinisialisasi")
            except Exception as e:
                logger.error(f"GEE auth error: {str(e)}")
                return jsonify({"error": f"GEE auth error: {str(e)}"}), 500

        # Definisikan area studi
        study_area = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

        # Ambil Sentinel-2 dan preprocessing
        def mask_clouds_s2(image):
            scl = image.select('SCL')
            mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
            return image.updateMask(mask)

        def add_indices_s2(image):
            ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
            ndwi = image.normalizedDifference(['B3', 'B8']).rename('NDWI')
            ndbi = image.normalizedDifference(['B11', 'B8']).rename('NDBI')
            evi = image.expression(
                '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
                {'NIR': image.select('B8'), 'RED': image.select('B4'), 'BLUE': image.select('B2')}
            ).rename('EVI')
            return image.addBands([ndvi, ndwi, ndbi, evi]) \
                        .select(['B2','B3','B4','B5','B6','B7','B8','B11','B12'])
        
        def add_glcm_texture(image):
            """
            Fungsi untuk menambahkan fitur tekstur GLCM pada citra Sentinel-2
            Menggunakan band NIR (B8) sebagai input untuk GLCM
            """
            nir = image.select('B8')
            glcm = nir.glcmTexture(size=3)
            
            contrast = glcm.select('B8_contrast').reduce(ee.Reducer.mean()).rename('GLCM_contrast')
            dissimilarity = glcm.select('B8_diss').reduce(ee.Reducer.mean()).rename('GLCM_diss')
            homogeneity = glcm.select('B8_idm').reduce(ee.Reducer.mean()).rename('GLCM_homogeneity')
            asm = glcm.select('B8_asm').reduce(ee.Reducer.mean()).rename('GLCM_asm')
            energy = glcm.select('B8_ent').reduce(ee.Reducer.mean()).rename('GLCM_energy')
            correlation = glcm.select('B8_corr').reduce(ee.Reducer.mean()).rename('GLCM_correlation')
            
            return image.addBands([contrast, dissimilarity, homogeneity, asm, energy, correlation])

        sentinel2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                    .filterBounds(study_area)
                    .filterDate(start_date, end_date)
                    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
                    .map(mask_clouds_s2)
                    .map(add_indices_s2)
                    .map(add_glcm_texture))
        
        count = sentinel2.size().getInfo()
        logger.info(f"Jumlah citra Sentinel-2 setelah filter: {count}")
        if count == 0:
            return jsonify({"error": "Tidak ada citra Sentinel-2 pada area/tanggal tersebut"}), 400

        composite = sentinel2.median().clip(study_area)
        bands = ['B2','B3','B4','B5','B6','B7','B8','B11','B12',
                'GLCM_contrast', 'GLCM_diss', 'GLCM_homogeneity', 
                'GLCM_asm', 'GLCM_energy', 'GLCM_correlation']

        # Export composite ke file sementara
        out_dir = tempfile.gettempdir()
        file_id = str(uuid.uuid4())
        out_path = os.path.join(out_dir, f"{file_id}_composite.tif")
        
        logger.info(f"Mencoba export ke: {out_path}")
        logger.info(f"Direktori temp: {out_dir}")
        
        try:
            geemap.ee_export_image(
                composite.select(bands),
                filename=out_path,
                scale=scale,
                region=study_area,
                file_per_band=False,
                timeout=1200  # 20 menit
            )
            
            if os.path.exists(out_path):
                logger.info(f"✅ File berhasil dibuat: {out_path}")
                logger.info(f"File size: {os.path.getsize(out_path)} bytes")
            else:
                logger.error(f"❌ Export selesai tapi file tidak ada: {out_path}")
                return jsonify({"error": "Export GEE gagal: File tidak dibuat"}), 500
                
        except Exception as export_error:
            logger.error(f"❌ Export error: {str(export_error)}")
            return jsonify({"error": f"Export GEE gagal: {str(export_error)}"}), 500

        return jsonify({
            "status": "success",
            "file_id": file_id,
            "download_url": f"/download_composite/{file_id}",
            "path": out_path
        })

    except Exception as e:
        logger.error(f"Error membuat composite: {str(e)}")
        return jsonify({"error": f"Error membuat composite: {str(e)}"}), 500

@app.route('/download_composite/<file_id>', methods=['GET'])
def download_composite(file_id):
    out_dir = tempfile.gettempdir()
    out_path = os.path.join(out_dir, f"{file_id}_composite.tif")
    
    logger.info(f"Mencoba download dari: {out_path}")
    logger.info(f"File exists: {os.path.exists(out_path)}")
    
    if os.path.exists(out_path):
        try:
            return send_file(out_path, as_attachment=True, mimetype="image/tiff")
        except Exception as e:
            logger.error(f"Error saat send_file: {str(e)}")
            return jsonify({'error': f'Error saat download: {str(e)}'}), 500
    else:
        logger.error(f"File tidak ditemukan: {out_path}")
        return jsonify({'error': 'File tidak ditemukan'}), 404

def classify_image(tiff_data, chunk_size=512):
    """Klasifikasi seluruh image TIFF"""
    try:
        bands_data = tiff_data['bands']
        height, width = list(bands_data.values())[0].shape
        
        # Hitung fitur
        features = calculate_features(bands_data)
        
        # Initialize result
        result = np.zeros((height, width), dtype=np.uint8)
        probabilities = np.zeros((height, width, len(class_names)))
        
        # Process dalam chunks untuk menghemat memori
        total_chunks = ((height + chunk_size - 1) // chunk_size) * ((width + chunk_size - 1) // chunk_size)
        processed_chunks = 0
        
        for i in range(0, height, chunk_size):
            for j in range(0, width, chunk_size):
                # Tentukan batas chunk
                i_end = min(i + chunk_size, height)
                j_end = min(j + chunk_size, width)
                
                # Extract chunk features
                chunk_features = features[i:i_end, j:j_end]
                chunk_shape = chunk_features.shape[:2]
                
                # Reshape untuk prediksi
                chunk_flat = chunk_features.reshape(-1, chunk_features.shape[-1])
                
                # Filter pixel yang valid
                valid_mask = np.isfinite(chunk_flat).all(axis=1)
                
                if valid_mask.sum() > 0:
                    # Untuk Booster, predict menghasilkan probabilitas
                    valid_probabilities = model.predict(chunk_flat[valid_mask])
                    # Jika hasil 1D (binary), ubah ke 2D
                    if valid_probabilities.ndim == 1:
                        valid_probabilities = np.stack([1 - valid_probabilities, valid_probabilities], axis=1)
                    # Ambil kelas dengan probabilitas tertinggi
                    valid_predictions = np.argmax(valid_probabilities, axis=1)

                    # Reshape kembali
                    chunk_result = np.zeros(chunk_flat.shape[0], dtype=np.uint8)
                    chunk_probs = np.zeros((chunk_flat.shape[0], len(class_names)))

                    chunk_result[valid_mask] = valid_predictions
                    chunk_probs[valid_mask] = valid_probabilities

                    chunk_result = chunk_result.reshape(chunk_shape)
                    chunk_probs = chunk_probs.reshape(chunk_shape + (len(class_names),))

                    # Simpan hasil
                    result[i:i_end, j:j_end] = chunk_result
                    probabilities[i:i_end, j:j_end] = chunk_probs
        
        return {
            'classification': result,
            'probabilities': probabilities,
            'metadata': tiff_data['metadata']
        }
        
    except Exception as e:
        logger.error(f"Error dalam klasifikasi: {str(e)}")
        raise

def calculate_statistics(classification_result):
    """Hitung statistik area untuk setiap kelas"""
    try:
        classification = classification_result['classification']
        
        # Hitung pixel per kelas
        unique, counts = np.unique(classification, return_counts=True)
        
        statistics = {}
        total_pixels = classification.size
        
        for class_id, count in zip(unique, counts):
            class_name = class_names.get(class_id, f'Unknown_{class_id}')
            esa_class_id = model_to_esa_mapping.get(class_id, class_id)
            percentage = (count / total_pixels) * 100
            
            statistics[class_name] = {
                'class_id': int(class_id),
                'esa_class_id': int(esa_class_id),
                'pixel_count': int(count),
                'percentage': float(percentage)
            }
        
        return statistics
        
    except Exception as e:
        logger.error(f"Error menghitung statistik: {str(e)}")
        raise

def save_classification_to_tiff(classification, metadata, output_path):
    profile = {
        'driver': 'GTiff',
        'height': classification.shape[0],
        'width': classification.shape[1],
        'count': 1,
        'dtype': rasterio.uint8,
        'crs': metadata.get('crs', None),
        'transform': metadata.get('transform', None),
        'compress': 'lzw'
    }
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(classification.astype(rasterio.uint8), 1)

# Flask Routes
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'geospatial_available': GEOSPATIAL_AVAILABLE,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/model/info', methods=['GET'])
def model_info():
    """Informasi model"""
    try:
        if model is None:
            logger.error("Model belum dimuat.")
            return jsonify({'error': 'Model belum dimuat.'}), 500

        # Deteksi jumlah fitur secara aman
        feature_count = 0
        try:
            if hasattr(model, 'num_feature'):
                attr = getattr(model, 'num_feature')
                feature_count = attr() if callable(attr) else attr
            elif hasattr(model, 'n_features_'):
                feature_count = model.n_features_
            elif hasattr(model, 'coef_'):
                feature_count = len(model.coef_)
        except Exception as e:
            logger.warning(f"Gagal membaca jumlah fitur: {str(e)}")
            feature_count = 0

        return jsonify({
            'model_type': type(model).__name__,
            'input_type': 'Composite TIFF',
            'supported_bands': list(band_indices.keys()),
            'classes': {
                'model_index': class_names,
                'esa_mapping': model_to_esa_mapping
            },
            'num_classes': len(class_names),
            'feature_count': int(feature_count),
            'geospatial_available': GEOSPATIAL_AVAILABLE
        })
    except Exception as e:
        logger.error(f"Error pada /model/info: {str(e)}")
        return jsonify({'error': f'Error pada /model/info: {str(e)}'}), 500

@app.route('/classify', methods=['POST'])
def classify():
    """Endpoint utama untuk klasifikasi TIFF"""
    if not model:
        return jsonify({'error': 'Model tidak dimuat'}), 500
    
    if not GEOSPATIAL_AVAILABLE:
        return jsonify({'error': 'Library geospatial tidak tersedia'}), 500
    
    try:
        # Cek file
        if 'file' not in request.files:
            return jsonify({'error': 'Tidak ada file yang diunggah'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'Tidak ada file yang dipilih'}), 400
        
        # Simpan file sementara
        file_id = str(uuid.uuid4())
        temp_path = os.path.join(tempfile.gettempdir(), f"{file_id}_{file.filename}")
        file.save(temp_path)
        
        try:
            print(f"🗺️  Memproses file: {file.filename}")
            
            # Baca dan klasifikasi TIFF
            tiff_data = read_tiff(temp_path)
            print(f"📐 Ukuran image: {tiff_data['shape']}")
            
            classification_result = classify_image(tiff_data)
            print("✅ Klasifikasi selesai")
            
            # Hitung statistik
            statistics = calculate_statistics(classification_result)

            # Simpan hasil ke GeoTIFF
            output_tiff_path = os.path.join(tempfile.gettempdir(), f"{file_id}_classified.tif")
            save_classification_to_tiff(
                classification_result['classification'],
                classification_result['metadata'],
                output_tiff_path
            )
            
            response_data = {
                'status': 'success',
                'file_id': file_id,
                'filename': file.filename,
                'timestamp': datetime.now().isoformat(),
                'image_shape': classification_result['classification'].shape,
                'statistics': statistics,
                'download_url': f'/download/{file_id}'
            }
            
            return jsonify(response_data)
            
        finally:
            # Cleanup file sementara
            if os.path.exists(temp_path):
                os.remove(temp_path)
        
    except Exception as e:
        logger.error(f"Error klasifikasi: {str(e)}")
        return jsonify({'error': f'Error klasifikasi: {str(e)}'}), 500
    
@app.route('/download/<file_id>', methods=['GET'])
def download_result(file_id):
    output_tiff_path = os.path.join(tempfile.gettempdir(), f"{file_id}_classified.tif")
    if os.path.exists(output_tiff_path):
        return send_file(output_tiff_path, as_attachment=True)
    else:
        return jsonify({'error': 'File tidak ditemukan'}), 404

# Main function
def main():
    print("🚀 LULC Classification API")
    print("=" * 50)
    
    # Cari file model di direktori saat ini
    model_files = [f for f in os.listdir('.') if f.endswith(('.joblib', '.pkl', '.model'))]
    
    if not model_files:
        print("❌ Tidak ada file model ditemukan!")
        print("📁 Direktori saat ini:", os.getcwd())
        print("💡 Pastikan file model (.joblib) ada di direktori yang sama")
        return
    
    print("🤖 File model yang tersedia:")
    for i, f in enumerate(model_files, 1):
        print(f"   {i}. {f}")
    
    # Pilih model (default: file pertama)
    if len(model_files) == 1:
        model_file = model_files[0]
        print(f"✅ Menggunakan model: {model_file}")
    else:
        try:
            choice = input(f"\nPilih model (1-{len(model_files)}) [1]: ").strip()
            if not choice:
                choice = '1'
            idx = int(choice) - 1
            model_file = model_files[idx]
            print(f"✅ Menggunakan model: {model_file}")
        except (ValueError, IndexError):
            model_file = model_files[0]
            print(f"✅ Menggunakan model default: {model_file}")
    
    # Load model
    if not load_model(model_file):
        return
    
    # Cek library geospatial
    if not GEOSPATIAL_AVAILABLE:
        print("\n⚠️  WARNING: Library geospatial tidak tersedia")
        print("   Install dengan: pip install rasterio matplotlib")
        print("   API akan tetap berjalan tapi tidak bisa memproses TIFF")
    
    # Tampilkan info model
    feature_count = 0
    if hasattr(model, 'num_feature'):
        attr = getattr(model, 'num_feature')
        feature_count = attr() if callable(attr) else attr
    elif hasattr(model, 'n_features_'):
        feature_count = model.n_features_
    elif hasattr(model, 'coef_'):
        feature_count = len(model.coef_)

    kelas = list(class_names.values())
    print(f"\n📊 Model Info:")
    print(f"   • Fitur count: {feature_count}")
    print(f"   • Jumlah kelas: {len(class_names)}")
    print(f"   • Kelas: {kelas}")
    print(f"   • ESA Class IDs: {list(model_to_esa_mapping.values())}")
    print(f"   • Band yang didukung: {list(band_indices.keys())}")
    
    print(f"\n🌐 Server Info:")
    print(f"   • URL: http://localhost:5000")
    print(f"   • Health check: http://localhost:5000/health")
    print(f"   • Model info: http://localhost:5000/model/info")
    print(f"   • Classify endpoint: POST /classify")
    
    print(f"\n💡 Contoh penggunaan:")
    print(f"   curl -X POST -F 'file=@your_composite.tif' http://localhost:5000/classify")
    
    print(f"\n🚀 Starting server...")
    print("   Tekan Ctrl+C untuk berhenti")
    
    # Jalankan server
    try:
        app.run(host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\n👋 Server dihentikan")

if __name__ == '__main__':
    main()