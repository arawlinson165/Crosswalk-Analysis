"""
Crosswalk Coverage Walkability Analysis Tool
Starter version for Evansville, Indiana

This program determines crosswalk coverage in census tracts and correlates
it with demographic factors to assess walkability.

Requirements:
- Census API key (set via input prompt)
- Google Maps Static API key (set via input prompt)
- GPU (NVIDIA MX450/GTX1650 or better)
- Python packages: osmnx, geopandas, pandas, numpy, pillow, requests, 
  ultralytics, openpyxl, census, shapely

Install with: pip install osmnx geopandas pandas numpy pillow requests ultralytics openpyxl census shapely
"""

import os
import json
import logging
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import osmnx as ox
from PIL import Image
import io

from census import Census
from census.core import ESRIConnection
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not found. Will attempt to install on first run.")

# ============================================================================
# CONFIGURATION
# ============================================================================

CITY_NAME = "Evansville"
STATE = "Indiana"
YEAR = 2020

# Filtering parameters for OSM intersections
MIN_BRANCHES = 3  # Include 3-way, 4-way, etc.
EXCLUDE_HIGHWAY_TYPES = {
    "motorway", "trunk", "primary", "secondary",
    "service", "footway", "cycleway", "track"
}
EXCLUDE_TAGS = {
    "access": ["no", "private"],
}

# Image parameters
IMAGE_SIZE = 640
ZOOM_LEVEL = 19  # Google Maps zoom for detailed intersection view

# YOLO parameters
CONFIDENCE_THRESHOLD = 0.5
MODEL_NAME = "yolov8n.pt"  # Nano version for speed on slower GPU
CROSSWALK_MODEL_NAME = "best.pt"  # Placeholder; will use general detection

# Processing
MAX_WORKERS = 8  # Parallel downloads/processing threads
BATCH_SIZE = 16  # YOLO batch size (adjust based on GPU memory)

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging(log_dir):
    """Configure logging for the program."""
    log_dir = Path(log_dir)
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / f"crosswalk_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

# ============================================================================
# CENSUS DATA RETRIEVAL
# ============================================================================

def get_census_data(census_key, state_fips="18", county_fips="163"):
    """
    Fetch demographic data for Evansville, Indiana census tracts.
    
    State FIPS: 18 (Indiana)
    County FIPS: 163 (Vanderburgh County, where Evansville is located)
    """
    logger = logging.getLogger(__name__)
    logger.info("Fetching census data...")
    
    try:
        c = Census(census_key)
        
        # Variables: total population, school-age (5-17), below poverty line
        data = c.acs5.state_county_tract(
            fields=(
                'NAME',
                'B01003_001E',  # Total population
                'B01001_003E', 'B01001_004E', 'B01001_005E', 'B01001_006E', 'B01001_027E', 'B01001_028E', 'B01001_029E', 'B01001_030E',  # School age 5-17
                'C17002_001E', 'C17002_002E', 'C17002_003E'  # Poverty
            ),
            state_fips,
            county_fips,
            '*',
            Census.ALL,
            year=YEAR
        )
        
        df = pd.DataFrame(data)
        
        # Calculate school-age population
        school_age_cols = ['B01001_003E', 'B01001_004E', 'B01001_005E', 'B01001_006E', 
                           'B01001_027E', 'B01001_028E', 'B01001_029E', 'B01001_030E']
        df['school_age'] = df[school_age_cols].sum(axis=1)
        
        # Calculate poverty rate
        df['poverty_count'] = df['C17002_002E'] + df['C17002_003E']
        
        # Calculate percentages
        df['total_pop'] = df['B01003_001E']
        df['poverty_rate'] = (df['poverty_count'] / df['total_pop'] * 100).round(2)
        df['student_proportion'] = (df['school_age'] / df['total_pop'] * 100).round(2)
        
        # Extract tract ID
        df['tract'] = df['tract'].astype(str).str.zfill(6)
        
        census_data = df[['tract', 'total_pop', 'poverty_rate', 'student_proportion']].set_index('tract')
        
        logger.info(f"Retrieved census data for {len(census_data)} tracts")
        return census_data
        
    except Exception as e:
        logger.error(f"Error fetching census data: {e}")
        raise

# ============================================================================
# OSM INTERSECTION DETECTION
# ============================================================================

def get_census_tract_bounds(state, county):
    """Download census tract boundaries from Census Bureau."""
    logger = logging.getLogger(__name__)
    logger.info(f"Fetching census tract boundaries for {state}...")
    
    # Using Census TIGER/Line data via GeoPandas
    url = f"https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_{state}_tract.zip"
    try:
        gdf = gpd.read_file(url)
        # Filter for Vanderburgh County (FIPS 163)
        gdf = gdf[gdf['COUNTYFP'] == '163']
        logger.info(f"Retrieved {len(gdf)} census tracts")
        return gdf
    except Exception as e:
        logger.error(f"Error fetching census tracts: {e}")
        raise

def get_intersections_from_osm(bbox):
    """
    Query OpenStreetMap for intersections within bounding box.
    
    Returns GeoDataFrame with intersection points and branch counts.
    """
    logger = logging.getLogger(__name__)
    logger.info("Querying OpenStreetMap for intersections...")
    
    # Download all roads in bounding box
    G = ox.graph_from_bbox(bbox[3], bbox[1], bbox[2], bbox[0], 
                           network_type='all_private', simplify=True)
    
    # Convert to GeoDataFrame of nodes
    nodes, edges = ox.graph_to_gdfs(G)
    
    intersections = []
    
    for node_id, node_data in G.nodes(data=True):
        neighbors = list(G.neighbors(node_id))
        degree = len(neighbors)
        
        # Filter by minimum branches
        if degree < MIN_BRANCHES:
            continue
        
        # Check if any connected edges are highways to exclude
        is_highway = False
        for neighbor in neighbors:
            edge_data = G[node_id][neighbor]
            if isinstance(edge_data, dict):
                # Single edge
                if edge_data.get('highway') in EXCLUDE_HIGHWAY_TYPES:
                    is_highway = True
                    break
            else:
                # Multiple edges (parallel roads)
                for key, data in edge_data.items():
                    if data.get('highway') in EXCLUDE_HIGHWAY_TYPES:
                        is_highway = True
                        break
            if is_highway:
                break
        
        if is_highway:
            continue
        
        intersections.append({
            'node_id': node_id,
            'lat': node_data['y'],
            'lon': node_data['x'],
            'branches': degree,
            'geometry': Point(node_data['x'], node_data['y'])
        })
    
    gdf = gpd.GeoDataFrame(intersections, crs='EPSG:4326')
    logger.info(f"Found {len(gdf)} intersections ({MIN_BRANCHES}+ branches, no highways)")
    
    return gdf

def assign_intersections_to_tracts(intersections_gdf, tracts_gdf):
    """
    Assign each intersection to a census tract based on center point.
    """
    logger = logging.getLogger(__name__)
    
    # Spatial join: intersections to tracts
    intersections_with_tract = gpd.sjoin(
        intersections_gdf,
        tracts_gdf[['TRACTCE', 'geometry']],
        how='left',
        predicate='within'
    )
    
    # For edge cases (intersections not fully within any tract),
    # assign to nearest tract
    unassigned = intersections_with_tract[intersections_with_tract['TRACTCE'].isna()]
    if len(unassigned) > 0:
        logger.warning(f"{len(unassigned)} intersections on tract boundaries; assigning to nearest tract")
        
        for idx in unassigned.index:
            nearest_tract = tracts_gdf.geometry.distance(
                intersections_with_tract.loc[idx, 'geometry']
            ).idxmin()
            intersections_with_tract.loc[idx, 'TRACTCE'] = tracts_gdf.loc[nearest_tract, 'TRACTCE']
    
    intersections_with_tract = intersections_with_tract.dropna(subset=['TRACTCE'])
    logger.info(f"Assigned {len(intersections_with_tract)} intersections to tracts")
    
    return intersections_with_tract

# ============================================================================
# IMAGE DOWNLOAD
# ============================================================================

def download_intersection_images(intersections_gdf, output_dir, api_key, max_workers=8):
    """
    Download aerial images from Google Maps Static API for each intersection.
    """
    logger = logging.getLogger(__name__)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading {len(intersections_gdf)} images with {max_workers} workers...")
    
    successful = 0
    failed = 0
    
    def download_image(row):
        nonlocal successful, failed
        try:
            lat, lon = row['lat'], row['lon']
            node_id = row['node_id']
            tract = row['TRACTCE']
            
            # Create tract subfolder
            tract_dir = output_dir / f"Tract_{tract}"
            tract_dir.mkdir(exist_ok=True)
            
            image_path = tract_dir / f"intersection_{node_id}.png"
            
            if image_path.exists():
                return True
            
            # Google Maps Static API URL
            url = (
                f"https://maps.googleapis.com/maps/api/staticmap?"
                f"center={lat},{lon}&zoom={ZOOM_LEVEL}&size={IMAGE_SIZE}x{IMAGE_SIZE}"
                f"&key={api_key}"
            )
            
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                img = Image.open(io.BytesIO(response.content))
                img.save(image_path)
                successful += 1
                return True
            else:
                logger.warning(f"Failed to download {node_id}: HTTP {response.status_code}")
                failed += 1
                return False
                
        except Exception as e:
            logger.error(f"Error downloading image for {row['node_id']}: {e}")
            failed += 1
            return False
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(download_image, row) for _, row in intersections_gdf.iterrows()]
        
        for i, future in enumerate(as_completed(futures)):
            if (i + 1) % 100 == 0:
                logger.info(f"Downloaded {i + 1}/{len(intersections_gdf)} images")
    
    logger.info(f"Image download complete: {successful} successful, {failed} failed")
    return successful, failed

# ============================================================================
# YOLO CROSSWALK DETECTION
# ============================================================================

def setup_yolo_model():
    """Load or download YOLO model for crosswalk detection."""
    logger = logging.getLogger(__name__)
    logger.info("Setting up YOLO model...")
    
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.info("Installing ultralytics...")
        os.system("pip install ultralytics")
        from ultralytics import YOLO
    
    # For this starter, use YOLOv8 nano with general object detection
    # TODO: Replace with trained crosswalk-specific model from Roboflow
    model = YOLO(MODEL_NAME)
    logger.info(f"Loaded model: {MODEL_NAME}")
    
    return model

def detect_crosswalks(image_path, model, confidence_threshold=0.5):
    """
    Run YOLO inference on image and count crosswalks.
    
    Returns: (num_crosswalks, num_low_confidence_detections)
    """
    try:
        results = model(image_path, conf=0.1, verbose=False)
        
        crosswalk_count = 0
        low_confidence_count = 0
        
        for result in results:
            for box in result.boxes:
                if box.conf.item() >= confidence_threshold:
                    crosswalk_count += 1
                else:
                    low_confidence_count += 1
        
        return crosswalk_count, low_confidence_count
        
    except Exception as e:
        logging.getLogger(__name__).error(f"Error detecting crosswalks in {image_path}: {e}")
        return 0, 0

def process_intersection_images(intersections_gdf, image_dir, model, output_dir):
    """
    Run YOLO detection on all intersection images and collect results.
    """
    logger = logging.getLogger(__name__)
    logger.info("Processing images with YOLO model...")
    
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    results = []
    low_conf_log = []
    
    for idx, row in intersections_gdf.iterrows():
        tract = row['TRACTCE']
        node_id = row['node_id']
        
        image_path = image_dir / f"Tract_{tract}" / f"intersection_{node_id}.png"
        
        if not image_path.exists():
            logger.warning(f"Image not found: {image_path}")
            continue
        
        crosswalk_count, low_conf_count = detect_crosswalks(image_path, model, CONFIDENCE_THRESHOLD)
        
        results.append({
            'node_id': node_id,
            'tract': tract,
            'branches': row['branches'],
            'crosswalks': crosswalk_count,
            'low_confidence_detections': low_conf_count
        })
        
        if low_conf_count > 0:
            low_conf_log.append({
                'node_id': node_id,
                'tract': tract,
                'low_confidence_count': low_conf_count
            })
        
        if (idx + 1) % 100 == 0:
            logger.info(f"Processed {idx + 1}/{len(intersections_gdf)} images")
    
    # Save low-confidence log
    if low_conf_log:
        low_conf_df = pd.DataFrame(low_conf_log)
        low_conf_path = output_dir / "low_confidence_detections.json"
        low_conf_df.to_json(low_conf_path, orient='records', indent=2)
        logger.info(f"Saved low-confidence log to {low_conf_path}")
    
    logger.info("YOLO processing complete")
    return pd.DataFrame(results)

# ============================================================================
# DATA AGGREGATION & ANALYSIS
# ============================================================================

def aggregate_by_tract(detections_df, intersections_gdf):
    """Aggregate crosswalk data by census tract."""
    logger = logging.getLogger(__name__)
    
    # Group by tract
    tract_summary = detections_df.groupby('tract').agg({
        'crosswalks': 'sum',
        'branches': 'sum',
        'node_id': 'count'  # number of intersections
    }).rename(columns={'node_id': 'intersections'})
    
    # Calculate crosswalk coverage percentage
    # (crosswalks / branches * 100)
    tract_summary['crosswalk_coverage'] = (
        tract_summary['crosswalks'] / tract_summary['branches'] * 100
    ).round(2)
    
    logger.info(f"Aggregated data for {len(tract_summary)} tracts")
    
    return tract_summary

def create_output_spreadsheet(tract_summary, census_data, output_path):
    """
    Create Excel spreadsheet with tract-level and city-level summaries.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Creating spreadsheet: {output_path}")
    
    # Merge tract summary with census data
    combined = pd.concat([tract_summary, census_data], axis=1)
    combined = combined.reset_index().rename(columns={'tract': 'Tract ID'})
    
    # Reorder columns as specified
    column_order = [
        'Tract ID',
        'intersections',
        'branches',
        'crosswalks',
        'crosswalk_coverage',
        'poverty_rate',
        'student_proportion',
        'total_pop'
    ]
    
    combined = combined[[col for col in column_order if col in combined.columns]]
    
    # Create workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Tracts"
    
    # Header row
    for col_num, header in enumerate(combined.columns, 1):
        cell = ws.cell(row=1, column=col_num)
        cell.value = header
        cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    
    # Data rows
    for row_num, row_data in enumerate(combined.values, 2):
        for col_num, value in enumerate(row_data, 1):
            cell = ws.cell(row=row_num, column=col_num)
            cell.value = value
            cell.alignment = Alignment(horizontal="center", vertical="center")
    
    # Add city-level average row
    average_row = len(combined) + 3
    ws.cell(row=average_row, column=1).value = "CITY AVERAGE"
    ws.cell(row=average_row, column=1).font = Font(bold=True)
    
    # Calculate averages for numeric columns
    numeric_cols = ['intersections', 'branches', 'crosswalks', 'crosswalk_coverage', 
                    'poverty_rate', 'student_proportion', 'total_pop']
    
    for col_num, col_name in enumerate(combined.columns, 1):
        if col_name in numeric_cols:
            avg_value = combined[col_name].mean()
            cell = ws.cell(row=average_row, column=col_num)
            cell.value = round(avg_value, 2)
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center")
    
    # Adjust column widths
    for col_num, col_name in enumerate(combined.columns, 1):
        ws.column_dimensions[get_column_letter(col_num)].width = 18
    
    wb.save(output_path)
    logger.info(f"Spreadsheet saved to {output_path}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    # Setup
    log_dir = Path("logs")
    logger = setup_logging(log_dir)
    logger.info("="*70)
    logger.info(f"Starting Crosswalk Coverage Analysis for {CITY_NAME}, {STATE}")
    logger.info("="*70)
    
    try:
        # Input: API keys
        census_key = input("Enter your Census API key: ").strip()
        google_maps_key = input("Enter your Google Maps Static API key: ").strip()
        
        # Create output directories
        base_output = Path(f"output/{CITY_NAME}")
        images_dir = base_output / "images"
        data_dir = base_output / "data"
        images_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # Step 1: Get census tracts and calculate bounding box
        logger.info("STEP 1: Fetching census tract boundaries...")
        tracts_gdf = get_census_tract_bounds("18", "163")  # Indiana, Vanderburgh
        bbox = tracts_gdf.total_bounds  # (minx, miny, maxx, maxy)
        logger.info(f"Bounding box: {bbox}")
        
        # Step 2: Get census demographic data
        logger.info("STEP 2: Fetching census demographic data...")
        census_data = get_census_data(census_key)
        
        # Step 3: Query OSM for intersections
        logger.info("STEP 3: Querying OpenStreetMap for intersections...")
        intersections = get_intersections_from_osm(bbox)
        
        # Step 4: Assign intersections to tracts
        logger.info("STEP 4: Assigning intersections to census tracts...")
        intersections = assign_intersections_to_tracts(intersections, tracts_gdf)
        
        # Save intersection data
        intersections.to_file(data_dir / "intersections.geojson", driver='GeoJSON')
        logger.info(f"Saved {len(intersections)} intersections to GeoJSON")
        
        # Step 5: Download images
        logger.info("STEP 5: Downloading aerial images from Google Maps...")
        successful, failed = download_intersection_images(
            intersections, images_dir, google_maps_key, max_workers=MAX_WORKERS
        )
        
        # Step 6: Setup YOLO and detect crosswalks
        logger.info("STEP 6: Setting up YOLO model for crosswalk detection...")
        model = setup_yolo_model()
        
        logger.info("STEP 7: Running crosswalk detection on all images...")
        detections = process_intersection_images(intersections, images_dir, model, data_dir)
        
        # Save raw detections
        detections.to_csv(data_dir / "raw_detections.csv", index=False)
        logger.info("Saved raw detection results to CSV")
        
        # Step 8: Aggregate and analyze
        logger.info("STEP 8: Aggregating data by census tract...")
        tract_summary = aggregate_by_tract(detections, intersections)
        
        # Step 9: Create final spreadsheet
        logger.info("STEP 9: Creating output spreadsheet...")
        output_file = base_output / f"{CITY_NAME}_Crosswalk_Analysis.xlsx"
        create_output_spreadsheet(tract_summary, census_data, output_file)
        
        logger.info("="*70)
        logger.info(f"Analysis complete! Output saved to: {output_file}")
        logger.info("="*70)
        
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()