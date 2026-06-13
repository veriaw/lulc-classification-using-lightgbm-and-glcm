# Land Use and Land Cover Classification Using Sentinel-2 Imagery with Light Gradient Boosting Machine and Gray Level Co-Occurrence Matrix Texture Feature Extraction

A machine learning-based land use and land cover (LULC) classification system developed as my undergraduate thesis project. This research was motivated by the challenges of accurately classifying land cover types from Sentinel-2 satellite imagery, particularly in tropical regions where different land classes often exhibit similar spectral characteristics.

To address this limitation, I explored the integration of Gray Level Co-occurrence Matrix (GLCM) texture features with traditional spectral features and implemented a Light Gradient Boosting Machine (LightGBM) model for multi-class classification. By incorporating spatial texture information, the model was able to better distinguish complex land cover patterns and improve overall classification performance.

The project includes a complete end-to-end workflow, from satellite image preprocessing and feature extraction to classification, visualization, statistical analysis, and result exportation.

## Machine Learning Performance
![LULC Classification Performance](./documentation/images/performance-picture.png)

## Interface Overview
![LULC Classification System](./documentation/images/uiux-picture.png)

## Features

* 🛰️ Sentinel-2 Satellite Image Processing
* ☁️ Automated Cloud Masking
* 📊 Spectral Index Extraction (NDVI, NDWI, NDBI, EVI)
* 🧩 GLCM Texture Feature Extraction
* 🤖 Multi-Class Land Cover Classification using LightGBM
* 🗺️ Interactive Map Visualization
* 🔍 Classification Overlay Comparison
* 📈 Land Cover Distribution Analysis
* 📥 Export Results to TIF and PNG
* 📊 Statistical Summary Generation

## Tech Stack

* Python 3.13
* LightGBM
* Google Earth Engine (GEE)
* Sentinel-2 Level-2A Imagery
* ESA WorldCover 2021 Dataset
* Jupyter Notebook
* Visual Studio Code
* Figma

## Classification Classes

* 🌳 Tree Cover
* 🌾 Cropland
* 🏙️ Built-up Area
* 💧 Permanent Water Bodies
* 🌿 Herbaceous Wetland

## Research Goals

* Improve LULC classification accuracy in tropical environments
* Reduce classification errors caused by spectral overlap
* Evaluate the effectiveness of GLCM texture features
* Compare different texture window sizes (3×3 and 5×5)
* Develop an efficient and scalable machine learning workflow for remote sensing applications

## Results

The integration of GLCM texture features successfully improved classification performance compared to using spectral features alone. The best-performing model, which combined spectral and texture features with a 3×3 texture window, achieved an overall accuracy of **86.53%**, outperforming the baseline spectral-only model (**83.23%**).

The results demonstrate that texture information, particularly features such as dissimilarity, can significantly improve the discrimination of complex land cover classes, especially built-up areas in heterogeneous tropical landscapes.

## Author

Developed as an undergraduate thesis project by Veri Anggoro W.
