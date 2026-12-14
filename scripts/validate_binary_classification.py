import pandas as pd
import json
import requests
from sqlalchemy import create_engine, text
import yaml
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

API_URL = "http://localhost:5000/api/predict"
OUTPUT_PATH = "data/artifacts/validation_results_pv_pixel_fraction.csv"
TRAINING_DATA_PATH = "data/training/training.csv"
META_PATH = "data/artifacts/validate_binary_classification/test_metadata.json"
MAX_WORKERS = 4
RETRIES = 2

with open("config.yaml", "r") as f:
    CFG = yaml.safe_load(f)

DB_URL = f"postgresql+psycopg2://{CFG['database']['user']}:{CFG['database']['password']}@{CFG['database']['host']}:{CFG['database']['port']}/{CFG['database']['dbname']}"
ENGINE = create_engine(DB_URL)


def get_building_data(lon, lat):
    """Fetches GeoJSON and Area (sqm) from PostGIS using coordinates."""
    tbl = CFG['database']['footprints_table']
    geom_col = CFG['database']['geometry_column']

    query = text(f"""
        SELECT 
            ST_AsGeoJSON(ST_Transform({geom_col}, 4326)),
            ST_Area(ST_Transform({geom_col}, 3857)) as area_sqm
        FROM {tbl} 
        WHERE ST_Intersects(
            {geom_col}, 
            ST_Transform(
                ST_SetSRID(ST_Point(:lon, :lat), 3857), 
                (SELECT ST_SRID({geom_col}) FROM {tbl} LIMIT 1)
            )
        ) 
        LIMIT 1
    """)

    with ENGINE.connect() as conn:
        res = conn.execute(query, {"lon": lon, "lat": lat}).fetchone()
        if res:
            return json.loads(res[0]), res[1]
        return None, None


def validate_single_row(row):
    poly_id = str(row['parent_poly_id'])
    geojson, area_sqm = get_building_data(row['lon'], row['lat'])

    if not geojson:
        return {"skip": True}

    for attempt in range(RETRIES):
        try:
            with requests.post(
                API_URL,
                json={"building_geojson": {"geometry": geojson}},
                timeout=120,
                stream=True,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data["status"] == "error":
                        raise RuntimeError(data["message"])
                    if data["status"] == "success":
                        classification = data["classification"]
                        return {
                            "poly_id": poly_id,
                            "ground_truth": int(row["label"]),
                            "prediction": int(classification["is_pv"]),
                            "score": classification["score"],
                            "pv_pixel_count": classification["pv_pixel_count"],
                            "valid_pixel_count": classification["valid_pixel_count"],
                            "area_sqm": area_sqm,
                        }
        except (requests.RequestException, ValueError, KeyError, RuntimeError) as error:
            if attempt == RETRIES - 1:
                return {"error": f"Failed API call for {poly_id}: {error}"}
            time.sleep(2)
    return {"error": f"Failed API call for {poly_id}"}


def analyze_and_plot(df):
    """Calculates global stats and Recall by Size."""
    if df.empty:
        print("❌ No successful results to analyze.")
        return

    print(f"\n📊 Analyzing {len(df)} successful validations...")

    y_true = df['ground_truth']
    y_pred = df['prediction']
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"F1: {f1_score(y_true, y_pred, zero_division=0):.4f}")
    if y_true.nunique() == 2:
        print(f"AUC: {roc_auc_score(y_true, df['score']):.4f}")

    bins = [0, 100, 200, 500, 1000, 5000, 1000000]
    labels = ['<100', '100-200', '200-500', '500-1k', '1k-5k', '>5k']
    df['size_bin'] = pd.cut(df['area_sqm'], bins=bins, labels=labels)

    size_stats = df.groupby('size_bin', observed=True).apply(
        lambda g: pd.Series({
            'recall': ((g['prediction'] == 1) & (g['ground_truth'] == 1)).sum() / (g['ground_truth'] == 1).sum() if (g['ground_truth'] == 1).sum() > 0 else np.nan,
            'samples': len(g)
        })
    )
    print(size_stats)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(confusion_matrix(y_true, y_pred, labels=[0, 1]), annot=True,
                fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title("Confusion Matrix")

    sns.barplot(x=size_stats.index,
                y=size_stats['recall'], palette="viridis", ax=axes[1])
    axes[1].set_title("Recall by Building Size (sqm)")
    axes[1].set_ylim(0, 1.1)

    plt.tight_layout()
    plt.show()


def run_validation():
    if not os.path.exists(META_PATH):
        print(f"❌ Error: {META_PATH} not found.")
        return
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    test_ids = set(str(x) for x in meta['test_polygons'])

    processed_ids = set()
    all_results = []
    if os.path.exists(OUTPUT_PATH) and os.path.getsize(OUTPUT_PATH) > 0:
        df_existing = pd.read_csv(OUTPUT_PATH, dtype={"poly_id": str})
        if not df_existing.empty:
            all_results = df_existing.to_dict('records')
            processed_ids = set(df_existing['poly_id'])
            print(f"🔄 Resuming: {len(processed_ids)} already processed.")

    df_train = pd.read_csv(TRAINING_DATA_PATH, on_bad_lines='skip')
    df_train['parent_poly_id'] = df_train['parent_poly_id'].astype(str)

    df_test = df_train[df_train['parent_poly_id'].isin(test_ids)].copy()
    df_test = df_test.drop_duplicates(subset=['parent_poly_id'])
    df_todo = df_test[~df_test['parent_poly_id'].isin(processed_ids)].copy()

    print(
        f"📋 Total Test Polygons: {len(df_test)} | Remaining to process: {len(df_todo)}")

    if len(df_todo) == 0:
        if all_results:
            analyze_and_plot(pd.DataFrame(all_results))
        return

    skipped_count = 0
    try:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            tasks = [row for _, row in df_todo.iterrows()]
            futures = {executor.submit(
                validate_single_row, t): t for t in tasks}

            with tqdm(total=len(tasks), desc="Validating") as pbar:
                for future in as_completed(futures):
                    res = future.result()
                    if res:
                        if res.get("skip"):
                            skipped_count += 1
                        elif "error" in res:
                            tqdm.write(f"⚠️ {res['error']}")
                        else:
                            all_results.append(res)
                            if len(all_results) % 20 == 0:
                                pd.DataFrame(all_results).to_csv(
                                    OUTPUT_PATH, index=False)
                    pbar.update(1)
    finally:
        print(
            f"\n✅ Finished. Skipped {skipped_count} buildings (not found in DB).")
        if all_results:
            df_final = pd.DataFrame(all_results)
            df_final.to_csv(OUTPUT_PATH, index=False)
            analyze_and_plot(df_final)


if __name__ == "__main__":
    run_validation()
