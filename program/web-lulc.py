#!/usr/bin/env python3
"""
Streamlit App untuk LULC Classification
Jalankan dengan: streamlit run lulc_streamlit_app.py
"""
import streamlit as st
from streamlit_folium import st_folium
import folium
import requests
import tempfile
import os
import numpy as np
import rasterio
from datetime import datetime, timedelta
import plotly.graph_objects as go
import io
import base64
from rasterio.plot import show
import matplotlib.pyplot as plt
import traceback
from PIL import Image
import math
import pandas as pd

# Konfigurasi halaman
st.set_page_config(
    page_title="LULC Classification System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Kustom
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    div[data-testid="metric-container"] {
        background-color: #f0f2f6;
        border: 1px solid #cccccc;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Konfigurasi API
API_BASE_URL = "http://localhost:5000"  # Sesuaikan dengan URL API Anda

# Definisi kelas LULC (ESA WorldCover - 5 kelas)
CLASS_COLORS = {
    0: '#006400',  # Tree cover - Dark Green
    1: '#FFBB22',  # Cropland - Yellow-Orange
    2: '#FF0000',  # Built-up - Red
    3: '#0000FF',  # Permanent water bodies - Blue
    4: '#4B0082'   # Herbaceous wetland - Indigo
}

CLASS_NAMES = {
    0: 'Tree cover',
    1: 'Cropland',
    2: 'Built-up',
    3: 'Permanent water bodies',
    4: 'Herbaceous wetland'
}

# Mapping dari model index ke ESA class ID (untuk referensi)
MODEL_TO_ESA_MAPPING = {
    0: 10,  # Tree cover
    1: 40,  # Cropland
    2: 50,  # Built-up
    3: 80,  # Permanent water bodies
    4: 90   # Herbaceous wetland
}

# Initialize session state
if 'polygon_coords' not in st.session_state:
    st.session_state.polygon_coords = None
if 'composite_downloaded' not in st.session_state:
    st.session_state.composite_downloaded = False
if 'classification_result' not in st.session_state:
    st.session_state.classification_result = None
if 'statistics' not in st.session_state:
    st.session_state.statistics = None
# TAMBAHAN: flag untuk kontrol map refresh
if 'map_refresh_counter' not in st.session_state:
    st.session_state.map_refresh_counter = 0

def create_base_map(center=[0.0, 109.3333], zoom=5):
    """Membuat peta dasar dengan Leaflet"""
    m = folium.Map(
        location=center,
        zoom_start=zoom,
        control_scale=True,
        tiles='OpenStreetMap'
    )
    
    # Tambahkan tile layer satelit
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Satellite',
        overlay=False,
        control=True
    ).add_to(m)
    
    # Tambahkan drawing tools
    from folium.plugins import Draw
    draw = Draw(
        draw_options={
            'polyline': False,
            'polygon': True,
            'circle': False,
            'rectangle': True,
            'marker': False,
            'circlemarker': False
        },
        edit_options={'edit': True}
    )
    draw.add_to(m)
    
    folium.LayerControl().add_to(m)
    
    return m

def extract_bounds_from_polygon(coords):
    """Extract bounding box dari polygon coordinates"""
    if not coords:
        return None
    
    lats = [coord[0] for coord in coords]
    lons = [coord[1] for coord in coords]
    
    return {
        'min_lat': min(lats),
        'max_lat': max(lats),
        'min_lon': min(lons),
        'max_lon': max(lons)
    }

def create_composite(bounds, start_date, end_date, scale=30):
    """Request pembuatan composite ke API"""
    try:
        payload = {
            'min_lon': bounds['min_lon'],
            'min_lat': bounds['min_lat'],
            'max_lon': bounds['max_lon'],
            'max_lat': bounds['max_lat'],
            'start_date': start_date,
            'end_date': end_date,
            'scale': scale
        }
        
        response = requests.post(
            f"{API_BASE_URL}/create_composite",
            json=payload,
            timeout=300
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error: {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        st.error(f"Error koneksi ke API: {str(e)}")
        return None

def download_composite(file_id):
    """Download composite dari API"""
    try:
        response = requests.get(
            f"{API_BASE_URL}/download_composite/{file_id}",
            stream=True
        )
        
        if response.status_code == 200:
            return response.content
        else:
            st.error(f"Error downloading composite: {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        st.error(f"Error koneksi ke API: {str(e)}")
        return None

def classify_image(file_bytes):
    """Kirim image untuk klasifikasi"""
    try:
        files = {'file': ('composite.tif', file_bytes, 'image/tiff')}
        response = requests.post(
            f"{API_BASE_URL}/classify",
            files=files,
            timeout=300
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error klasifikasi: {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        st.error(f"Error koneksi ke API: {str(e)}")
        return None

def download_classification_result(file_id):
    """Download hasil klasifikasi dari API"""
    try:
        response = requests.get(
            f"{API_BASE_URL}/download/{file_id}",
            stream=True
        )
        
        if response.status_code == 200:
            return response.content
        else:
            st.error(f"Error downloading result: {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        st.error(f"Error koneksi ke API: {str(e)}")
        return None

def visualize_classification_on_map_interactive(tiff_bytes, bounds=None):
    """Visualisasi hasil klasifikasi sebagai layer interaktif pada peta Folium"""
    try:
        # Baca file TIFF dari bytes
        with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp:
            tmp.write(tiff_bytes)
            tmp_path = tmp.name

        # Buka file dan baca data
        with rasterio.open(tmp_path) as src:
            data = src.read(1)
            transform = src.transform
            crs = src.crs
            
            # SELALU gunakan bounds dari raster file
            raster_bounds = src.bounds
            
            # Convert bounds ke format yang diperlukan Folium
            folium_bounds = [
                [raster_bounds.bottom, raster_bounds.left],  # SW corner
                [raster_bounds.top, raster_bounds.right]     # NE corner
            ]

        # Hitung center dari raster bounds
        center_lat = (raster_bounds.bottom + raster_bounds.top) / 2
        center_lon = (raster_bounds.left + raster_bounds.right) / 2
        
        # Validasi koordinat
        if not (-90 <= center_lat <= 90 and -180 <= center_lon <= 180):
            st.error(f"Invalid coordinates: lat={center_lat:.4f}, lon={center_lon:.4f}")
            st.error(f"Bounds: {raster_bounds}")
            os.unlink(tmp_path)
            return None
        
        # Hitung zoom level dengan formula yang lebih balanced
        lat_diff = abs(raster_bounds.top - raster_bounds.bottom)
        lon_diff = abs(raster_bounds.right - raster_bounds.left)
        
        # Formula zoom yang lebih akurat untuk Folium/Leaflet
        lat_zoom = math.log2(180 / lat_diff) if lat_diff > 0 else 10
        lon_zoom = math.log2(360 / lon_diff) if lon_diff > 0 else 10
        
        # Ambil zoom yang lebih kecil (lebih zoom out) tapi jangan terlalu ekstrem
        calculated_zoom = min(lat_zoom, lon_zoom) + 2
        
        # Adjustment berdasarkan ukuran area
        max_diff = max(lat_diff, lon_diff)
        
        if max_diff < 0.1:
            zoom_adjustment = 0  # Area sangat kecil, zoom pas
        elif max_diff < 0.5:
            zoom_adjustment = -0.5  # Area kecil, zoom out sedikit
        elif max_diff < 1.0:
            zoom_adjustment = -1  # Area medium, zoom out sedang
        else:
            zoom_adjustment = -1.5  # Area besar, zoom out lebih
        
        calculated_zoom = calculated_zoom + zoom_adjustment
        
        # Batasi zoom level antara 6-16
        zoom_start = max(6, min(16, int(calculated_zoom)))
        
        st.info(f"🗺️ Map Info: Center=({center_lat:.4f}, {center_lon:.4f}), Zoom={zoom_start}, Area={lat_diff:.4f}°×{lon_diff:.4f}°")
        
        # Buat map dengan zoom yang sudah dihitung
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=zoom_start,
            control_scale=True,
            prefer_canvas=True,
            zoom_control=True,
            scrollWheelZoom=True,
            dragging=True
        )
        
        # Tambahkan layer satelit
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite',
            overlay=False,
            control=True
        ).add_to(m)
        
        # Konversi data klasifikasi ke RGB
        rgb_data = np.zeros((data.shape[0], data.shape[1], 3), dtype=np.uint8)
        
        for class_id, color in CLASS_COLORS.items():
            mask = data == class_id
            color_rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
            rgb_data[mask] = color_rgb
        
        # Buat image overlay
        pil_image = Image.fromarray(rgb_data)
        img_buffer = io.BytesIO()
        pil_image.save(img_buffer, format='PNG')
        img_buffer.seek(0)
        
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        img_data_uri = f"data:image/png;base64,{img_base64}"
        
        # Tambahkan image overlay
        folium.raster_layers.ImageOverlay(
            image=img_data_uri,
            bounds=folium_bounds,
            opacity=0.7,
            name='LULC Classification',
            interactive=True,
            cross_origin=False
        ).add_to(m)
        
        # Tambahkan legend
        legend_html = '''
        <div style="position: fixed; 
                    top: 10px; right: 10px; width: 200px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px; border-radius: 5px;
                    ">
        <h4>LULC Classes</h4>
        '''
        
        for class_id, class_name in CLASS_NAMES.items():
            color = CLASS_COLORS[class_id]
            legend_html += f'''
            <div style="margin: 5px 0;">
                <span style="background-color: {color}; width: 20px; height: 15px; 
                           display: inline-block; margin-right: 10px; border: 1px solid black;">
                </span>
                {class_name}
            </div>
            '''
        
        legend_html += '</div>'
        m.get_root().html.add_child(folium.Element(legend_html))
        
        folium.LayerControl().add_to(m)
        
        # Hapus file temporary
        os.unlink(tmp_path)
        
        return m

    except Exception as e:
        st.error(f"Error visualizing classification: {str(e)}")
        st.error(traceback.format_exc())
        return None

def add_classification_statistics_to_map(m, statistics):
    """Tambahkan popup statistik ke peta"""
    if not statistics:
        return m
    
    # Buat HTML untuk statistik
    stats_html = "<div style='font-family: Arial; font-size: 12px;'>"
    stats_html += "<h4>Classification Statistics</h4>"
    
    for class_name, stats in statistics.items():
        color = CLASS_COLORS[stats['class_id']]
        stats_html += f"""
        <div style='margin: 5px 0; padding: 3px; border-left: 4px solid {color};'>
            <strong>{class_name}:</strong> {stats['percentage']:.2f}% 
            ({stats['pixel_count']:,} pixels)
        </div>
        """
    
    stats_html += "</div>"
    
    return m

def create_statistics_chart(statistics):
    """Membuat chart statistik hasil klasifikasi"""
    if not statistics:
        return None
    
    # Prepare data
    classes = []
    percentages = []
    colors = []
    
    for class_name, stats in statistics.items():
        classes.append(class_name)
        percentages.append(stats['percentage'])
        class_id = stats['class_id']
        colors.append(CLASS_COLORS.get(class_id, '#808080'))
    
    # Create pie chart
    fig = go.Figure(data=[go.Pie(
        labels=classes,
        values=percentages,
        hole=.3,
        marker_colors=colors,
        textinfo='label+percent',
        textposition='auto'
    )])
    
    fig.update_layout(
        title='Distribusi Tutupan Lahan dan Penggunaan Lahan',
        height=400
    )
    
    return fig

# Tambahkan fungsi caching untuk base images
@st.cache_data
def load_base_images(classified_tiff_bytes, composite_tiff_bytes, start_date, end_date):
    """Load dan normalize base images (di-cache untuk performa)"""
    
    # 1. Baca hasil klasifikasi
    with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp:
        tmp.write(classified_tiff_bytes)
        tmp_path = tmp.name

    with rasterio.open(tmp_path) as src:
        classified_data = src.read(1)
        height, width = classified_data.shape

    # 2. Baca composite asli (RGB bands)
    with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp2:
        tmp2.write(composite_tiff_bytes)
        tmp2_path = tmp2.name
    
    with rasterio.open(tmp2_path) as src:
        b4 = src.read(3).astype(np.float32)
        b3 = src.read(2).astype(np.float32)
        b2 = src.read(1).astype(np.float32)
        
        def normalize_band(band):
            valid_data = band[(band > 0) & np.isfinite(band)]
            if len(valid_data) == 0:
                return np.zeros_like(band, dtype=np.uint8)
            
            p2, p98 = np.percentile(valid_data, [2, 98])
            band_clipped = np.clip(band, p2, p98)
            band_normalized = ((band_clipped - p2) / (p98 - p2 + 1e-8) * 255)
            
            return band_normalized.astype(np.uint8)
        
        b4_norm = normalize_band(b4)
        b3_norm = normalize_band(b3)
        b2_norm = normalize_band(b2)
        
        base_array = np.stack([b4_norm, b3_norm, b2_norm], axis=2)
    
    # Cleanup
    os.unlink(tmp_path)
    os.unlink(tmp2_path)
    
    return base_array, classified_data, height, width


def create_overlay_visualization(base_array, classified_data, start_date, end_date, opacity=0.7):
    """Buat visualisasi dengan opacity yang bisa berubah (lebih cepat karena base sudah di-cache)"""
    height, width = classified_data.shape
    
    # Konversi hasil klasifikasi ke RGBA
    rgba_classification = np.zeros((height, width, 4), dtype=np.uint8)
    
    for class_id, color in CLASS_COLORS.items():
        mask = classified_data == class_id
        color_rgb = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
        rgba_classification[mask, :3] = color_rgb
        rgba_classification[mask, 3] = int(opacity * 255)
    
    # Overlay
    classification_overlay = Image.fromarray(rgba_classification, 'RGBA')
    base_image = Image.fromarray(base_array, 'RGB').convert('RGBA')
    result_image = Image.alpha_composite(base_image, classification_overlay)
    
    # Create figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 7))
    
    ax1.imshow(base_array)
    ax1.set_title(f'Citra Sentinel-2\n({start_date} - {end_date})', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    rgb_classification = rgba_classification[:, :, :3]
    ax2.imshow(rgb_classification)
    ax2.set_title('Hasil Klasifikasi LULC', fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    ax3.imshow(result_image)
    ax3.set_title(f'Citra + Overlay Klasifikasi\n(Opacity: {opacity*100:.0f}%)', fontsize=12, fontweight='bold')
    ax3.axis('off')
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=CLASS_COLORS[class_id], label=CLASS_NAMES[class_id])
        for class_id in sorted(CLASS_COLORS.keys())
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=5, 
              frameon=True, fontsize=10, bbox_to_anchor=(0.5, -0.05))
    
    plt.tight_layout()
    
    return fig, result_image

def create_pixel_classification_sample(classified_tiff_bytes, composite_tiff_bytes, n_samples=100):
    """Membuat sample tabel detail per-pixel dengan nilai fitur dan hasil klasifikasi"""
    try:
        # 1. Baca hasil klasifikasi
        with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp:
            tmp.write(classified_tiff_bytes)
            tmp_path = tmp.name

        with rasterio.open(tmp_path) as src:
            classified_data = src.read(1)
            height, width = classified_data.shape

        # 2. Baca composite asli (semua band + fitur)
        with tempfile.NamedTemporaryFile(suffix='.tif', delete=False) as tmp2:
            tmp2.write(composite_tiff_bytes)
            tmp2_path = tmp2.name
        
        with rasterio.open(tmp2_path) as src:
            # Band names sesuai urutan dalam composite
            band_names = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'B12',
                         'NDVI', 'NDWI', 'NDBI', 'EVI',
                         'GLCM_contrast', 'GLCM_diss', 'GLCM_homogeneity',
                         'GLCM_asm', 'GLCM_energy', 'GLCM_correlation']
            
            # Baca semua band
            all_bands = src.read()  # Shape: (n_bands, height, width)
            
            # Reshape ke (n_pixels, n_bands)
            n_bands = all_bands.shape[0]
            all_bands_flat = all_bands.reshape(n_bands, -1).T  # (height*width, n_bands)
            classified_flat = classified_data.flatten()
            
            # Buat koordinat pixel
            y_coords, x_coords = np.meshgrid(range(height), range(width), indexing='ij')
            y_flat = y_coords.flatten()
            x_flat = x_coords.flatten()
            
            # Total pixels
            total_pixels = len(classified_flat)
            
            # Ambil n_samples pertama saja (head)
            n_samples = min(n_samples, total_pixels)
            
            all_bands_sample = all_bands_flat[:n_samples]
            classified_sample = classified_flat[:n_samples]
            x_sample = x_flat[:n_samples]
            y_sample = y_flat[:n_samples]
            
            # Buat DataFrame
            data_dict = {
                'Pixel_X': x_sample,
                'Pixel_Y': y_sample,
            }
            
            # Tambahkan semua band values
            for i, band_name in enumerate(band_names[:n_bands]):
                data_dict[band_name] = all_bands_sample[:, i]
            
            # Tambahkan hasil klasifikasi
            data_dict['Class_ID'] = classified_sample
            data_dict['Class_Name'] = [CLASS_NAMES.get(int(c), f'Unknown_{c}') for c in classified_sample]
            data_dict['ESA_ID'] = [MODEL_TO_ESA_MAPPING.get(int(c), 'N/A') for c in classified_sample]
            
            df = pd.DataFrame(data_dict)
            
        # Cleanup
        os.unlink(tmp_path)
        os.unlink(tmp2_path)
        
        return df, total_pixels
        
    except Exception as e:
        st.error(f"Error creating pixel table: {str(e)}")
        return None, 0

# MAIN APP
def main():
    st.title("🌍 Sistem Klasifikasi Tutupan Lahan dan Penggunaan Lahan Melalui Citra Satelit Sentinel-2 Menggunakan Light Gradient Boosting Machine dan Gray Level Co-occurancy Matrix")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Konfigurasi")
        
        # Check API status
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                st.success("✅ API Terhubung")
                
                # Tampilkan info model dari API
                model_info = requests.get(f"{API_BASE_URL}/model/info", timeout=5)
                if model_info.status_code == 200:
                    info = model_info.json()
                    st.info(f"📊 Model: {info.get('model_type', 'Unknown')}")
                    st.info(f"🎯 Jumlah Kelas: {info.get('num_classes', 'N/A')}")
            else:
                st.error("❌ API Tidak Tersedia")
        except:
            st.error("❌ Tidak dapat terhubung ke API")
        
        st.markdown("---")
        
        # Date range for composite
        st.subheader("📅 Rentang Tanggal")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "Start Date",
                value=datetime.now() - timedelta(days=365),
                max_value=datetime.now()
            )
        with col2:
            end_date = st.date_input(
                "End Date",
                value=datetime.now(),
                max_value=datetime.now()
            )
        
        # Scale
        scale = st.slider(
            "Resolution (meters)",
            min_value=10,
            max_value=100,
            value=30,
            step=10
        )
        
        st.markdown("---")
        
        # Tampilkan informasi kelas
        st.subheader("📋 Kelas LULC")
        for class_id, class_name in CLASS_NAMES.items():
            color = CLASS_COLORS[class_id]
            esa_id = MODEL_TO_ESA_MAPPING[class_id]
            st.markdown(f"""
            <div style="display: flex; align-items: center; margin: 5px 0;">
                <div style="width: 20px; height: 20px; background-color: {color}; 
                           border: 1px solid black; margin-right: 10px;"></div>
                <span style="font-size: 12px;">{class_name} (ESA {esa_id})</span>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.info(
            "📍 **Cara menggunakan:**\n"
            "1. Gambar poligon di peta\n"
            "2. Buat & unduh komposit\n"
            "3. Unggah komposit untuk klasifikasi\n"
            "4. Lihat hasil dan statistik"
        )
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["📍 Select Area", "🎯 Classification", "📊 Results"])
    
    # TAB 1: Select Area
    with tab1:
        st.header("Pilih Area Minat")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.info("🖱️ Gunakan alat gambar untuk memilih area minat Anda (gambar poligon atau persegi panjang)")
            
            # Display map
            m = create_base_map()
            map_data = st_folium(
                m,
                key="map",
                width=700,
                height=500,
                returned_objects=["all_drawings"]
            )
            
            # Extract polygon coordinates
            if map_data['all_drawings'] and len(map_data['all_drawings']) > 0:
                last_drawing = map_data['all_drawings'][-1]
                if last_drawing['geometry']['type'] in ['Polygon', 'Rectangle']:
                    coords = last_drawing['geometry']['coordinates'][0]
                    # Convert [lon, lat] to [lat, lon]
                    coords = [[c[1], c[0]] for c in coords]
                    st.session_state.polygon_coords = coords
        
        with col2:
            st.subheader("Selected Area")
            
            if st.session_state.polygon_coords:
                bounds = extract_bounds_from_polygon(st.session_state.polygon_coords)
                
                st.success("✅ Area selected")
                st.write("**Bounding Box:**")
                st.text(f"Min Lat: {bounds['min_lat']:.4f}")
                st.text(f"Max Lat: {bounds['max_lat']:.4f}")
                st.text(f"Min Lon: {bounds['min_lon']:.4f}")
                st.text(f"Max Lon: {bounds['max_lon']:.4f}")
                
                st.markdown("---")
                
                if st.button("🛰️ Buat Komposit", type="primary"):
                    with st.spinner("Membuat komposit... Ini mungkin memerlukan beberapa menit"):
                        result = create_composite(
                            bounds,
                            start_date.strftime('%Y-%m-%d'),
                            end_date.strftime('%Y-%m-%d'),
                            scale
                        )
                        
                        if result and result['status'] == 'success':
                            file_id = result['file_id']
                            
                            # Download composite
                            with st.spinner("Mendownload komposit..."):
                                composite_bytes = download_composite(file_id)
                                
                                if composite_bytes:
                                    st.success("✅ Komposit berhasil dibuat!")
                                    
                                    # Simpan informasi tanggal untuk visualisasi nanti
                                    st.session_state.composite_dates = {
                                        'start': start_date.strftime('%Y-%m-%d'),
                                        'end': end_date.strftime('%Y-%m-%d')
                                    }
                                    
                                    # Download button
                                    st.download_button(
                                        label="📥 Download Komposit TIFF",
                                        data=composite_bytes,
                                        file_name=f"composite_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tif",
                                        mime="image/tiff"
                                    )
                                    
                                    st.session_state.composite_downloaded = True
                                    st.info("💡 Silakan ke tab Classification untuk mengunggah dan mengklasifikasikan komposit")
            else:
                st.warning("⚠️ Harap gambar poligon di peta terlebih dahulu")
    
    # TAB 2: Classification
    with tab2:
        st.header("Klasifikasi Tutupan Lahan dan Penggunaan Lahan")
        
        if not st.session_state.composite_downloaded:
            st.info("📝 Silakan buat dan unduh komposit dari tab Select Area terlebih dahulu!")
        
        uploaded_file = st.file_uploader(
            "Unggah TIFF Komposit untuk Klasifikasi",
            type=['tif', 'tiff'],
            help="Unggah file TIFF komposit yang Anda unduh"
        )
        
        if uploaded_file is not None:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.success(f"✅ File uploaded: {uploaded_file.name}")
                st.write(f"Size: {uploaded_file.size / 1024 / 1024:.2f} MB")
            
            with col2:
                if st.button("🚀 Jalankan Klasifikasi", type="primary"):
                    # Reset state sebelum klasifikasi baru
                    st.session_state.classification_result = None
                    st.session_state.statistics = None
                    if 'classified_tiff' in st.session_state:
                        del st.session_state.classified_tiff
                    
                    with st.spinner("Menjalankan klasifikasi... Harap tunggu"):
                        # Read file bytes dan reset pointer
                        file_bytes = uploaded_file.getvalue()  # Gunakan getvalue() bukan read()
                        
                        # SIMPAN COMPOSITE BYTES untuk visualisasi nanti
                        st.session_state.composite_tiff = file_bytes
                        
                        # Send for classification
                        result = classify_image(file_bytes)
                        
                        if result and result['status'] == 'success':
                            st.success("✅ Klasifikasi berhasil!")
                            
                            # Save result to session state
                            st.session_state.classification_result = result
                            st.session_state.statistics = result.get('statistics', {})
                            
                            # Download classified result
                            file_id = result['file_id']
                            classified_bytes = download_classification_result(file_id)
                            
                            if classified_bytes:
                                st.session_state.classified_tiff = classified_bytes
                                
                                st.info("💡 Silakan ke tab Results untuk melihat hasil klasifikasi")
                            else:
                                st.error("❌ Gagal mendownload hasil klasifikasi")
                        else:
                            st.error("❌ Klasifikasi gagal")
        

    # TAB 3: Results
    with tab3:
        st.header("🗺️ Hasil Klasifikasi Tutupan Lahan dan Penggunaan Lahan")
        
        if st.session_state.classification_result:
            result = st.session_state.classification_result
            
            # Display metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Image Width", f"{result['image_shape'][1]} px")
            with col2:
                st.metric("Image Height", f"{result['image_shape'][0]} px")
            with col3:
                st.metric("Total Pixels", f"{result['image_shape'][0] * result['image_shape'][1]:,}")
            
            st.markdown("---")
            
            # Display statistics
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("📊 Statistik Penggunaan dan Tutupan Lahan")
                
                if st.session_state.statistics:
                    # Create statistics chart
                    fig = create_statistics_chart(st.session_state.statistics)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("📈 Distribusi Kelas")
                
                if st.session_state.statistics:
                    for class_name, stats in st.session_state.statistics.items():
                        col_stat1, col_stat2 = st.columns([2, 1])
                        with col_stat1:
                            st.write(f"**{class_name}**")
                        with col_stat2:
                            st.write(f"{stats['percentage']:.2f}%")
                        
                        # Progress bar with color
                        progress_html = f"""
                        <div style="background-color: #e0e0e0; border-radius: 10px; overflow: hidden;">
                            <div style="background-color: {CLASS_COLORS[stats['class_id']]}; 
                                        width: {stats['percentage']}%; 
                                        height: 20px;">
                            </div>
                        </div>
                        """
                        st.markdown(progress_html, unsafe_allow_html=True)
                        st.markdown("")
        
        st.markdown("---")
        
        # Visualization dengan composite
        if hasattr(st.session_state, 'classified_tiff') and hasattr(st.session_state, 'composite_tiff'):
            # Ambil informasi tanggal
            if 'composite_dates' in st.session_state:
                start_date = st.session_state.composite_dates['start']
                end_date = st.session_state.composite_dates['end']
            else:
                start_date = "Date Unknown"
                end_date = "Date Unknown"
                st.warning("⚠️ Informasi tanggal tidak tersedia.")
            
            # LOAD BASE IMAGES (DI-CACHE - HANYA SEKALI)
            with st.spinner("Loading base images... (hanya sekali)"):
                base_array, classified_data, height, width = load_base_images(
                    st.session_state.classified_tiff,
                    st.session_state.composite_tiff,
                    start_date,
                    end_date
                )
            
            # SLIDER UNTUK OPACITY
            st.markdown("#### ⚙️ Pengaturan Visualisasi")
            col_slider, col_info = st.columns([2, 1])
            
            with col_slider:
                opacity = st.slider(
                    "Transparansi Overlay Klasifikasi",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.7,
                    step=0.05,
                    help="0 = Transparan penuh (hanya citra), 1 = Tidak transparan (hanya klasifikasi)",
                    key="opacity_slider"
                )
            
            with col_info:
                st.metric("Opacity", f"{opacity*100:.0f}%")
            
            st.markdown("---")
            
            # BUAT VISUALISASI (LEBIH CEPAT KARENA BASE SUDAH DI-CACHE)
            fig, overlay_image = create_overlay_visualization(
                base_array,
                classified_data,
                start_date,
                end_date,
                opacity=opacity
            )
            
            if fig:
                st.pyplot(fig)
                
                st.info(f"""
                📸 **Penjelasan Visualisasi:**
                - **Kiri**: Citra Sentinel-2 asli (RGB True Color: B4-B3-B2)
                - **Tengah**: Hasil klasifikasi LULC murni dengan warna kelas
                - **Kanan**: Overlay klasifikasi di atas citra asli (transparency {opacity*100:.0f}%)
                
                🎨 **Kelas LULC (ESA WorldCover):**
                - Tree cover (Hijau Tua)
                - Cropland (Kuning-Orange)
                - Built-up (Merah)
                - Permanent water bodies (Biru)
                - Herbaceous wetland (Indigo)
                
                💡 **Tips**: Geser slider untuk melihat keseimbangan antara citra asli dan hasil klasifikasi!
                """)
                
                # Download options
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if overlay_image:
                        overlay_buffer = io.BytesIO()
                        overlay_image.save(overlay_buffer, format='PNG')
                        overlay_buffer.seek(0)
                        
                        st.download_button(
                            label="📥 Download Overlay Image",
                            data=overlay_buffer.getvalue(),
                            file_name=f"lulc_overlay_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                            mime="image/png",
                            key="download_overlay"
                        )
                
                with col2:
                    fig_buffer = io.BytesIO()
                    fig.savefig(fig_buffer, format='png', dpi=300, bbox_inches='tight')
                    fig_buffer.seek(0)
                    
                    st.download_button(
                        label="📥 Download Full Figure (300dpi)",
                        data=fig_buffer.getvalue(),
                        file_name=f"lulc_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                        mime="image/png",
                        key="download_figure"
                    )
                
                with col3:
                    st.download_button(
                        label="📥 Download Classified TIFF",
                        data=st.session_state.classified_tiff,
                        file_name=f"classified_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tif",
                        mime="image/tiff",
                        key="download_tiff"
                    )
            else:
                st.error("❌ Gagal membuat visualisasi.")
            
        elif hasattr(st.session_state, 'classified_tiff'):
            st.warning("⚠️ Composite TIFF tidak tersedia. Upload ulang composite dan jalankan klasifikasi lagi.")
        else:
            st.info("🔄 Belum ada hasil klasifikasi.")
            
        st.markdown("---")
        
        # TAMBAHAN: Sample Tabel Detail Per-Pixel
        if hasattr(st.session_state, 'classified_tiff') and hasattr(st.session_state, 'composite_tiff'):
            st.subheader("📋 Sample Data Klasifikasi Per-Pixel")
            
            with st.expander("**Lihat Sample Data Per-Pixel dengan Nilai Fitur**", expanded=False):
                st.info("""
                📊 **Tabel ini menampilkan sample data per-pixel (100 pixel pertama) yang mencakup:**
                - Koordinat pixel (X, Y)
                - Nilai semua 19 fitur (9 band spektral + 4 indeks + 6 GLCM)
                - Hasil klasifikasi (Class ID, Nama Kelas, ESA ID)
                """)
                
                if st.button("🔄 Load Sample Data", type="secondary"):
                    with st.spinner("Loading sample pixel data..."):
                        df_pixels, total_pixels = create_pixel_classification_sample(
                            st.session_state.classified_tiff,
                            st.session_state.composite_tiff,
                            n_samples=100
                        )
                        
                        if df_pixels is not None:
                            st.success(f"✅ Sample data berhasil dimuat!")
                            st.warning(f"📊 Menampilkan 100 pixel pertama dari {total_pixels:,} total pixels")
                            
                            # Tampilkan tabel
                            st.markdown("**📋 Sample Data (100 pixel pertama):**")
                            st.dataframe(df_pixels, use_container_width=True, height=400)
                        else:
                            st.error("❌ Gagal memuat sample data")
        
        st.markdown("---")
        
if __name__ == "__main__":
    main()