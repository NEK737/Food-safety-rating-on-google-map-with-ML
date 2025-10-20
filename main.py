from scripts.simulate_iot import simulate_iot_and_merge
from scripts.clean_dataset import clean_dataset
from scripts.eda_analysis import run_full_eda
from scripts.ml_training import run_models
from scripts.map_dataset_builder import build_map_dataset

from originals.EDA_FoodSafety_Project import run_original_eda
from originals.Cleaning import clean_original
from originals.ml_analysis import run_original_models

df = clean_original(raw_file, cleaned_file)
run_original_eda(cleaned_file)
run_original_models(cleaned_file)





def main():
    raw_file = "data/raw/DOHMH_New_York_City_Restaurant_Inspection_Results.csv"
    iot_file = "data/raw/iot_mock_data_full.csv"
    merged_file = "data/raw/merged_inspection_iot_data_full.csv"
    cleaned_file = "data/processed/merged_inspection_iot_data_cleaned.csv"

    print("🔹 Simulating IoT...")
    simulate_iot_and_merge(raw_file, iot_file, merged_file)

    print("🔹 Cleaning dataset...")
    clean_dataset(merged_file, cleaned_file)

    print("🔹 Running EDA...")
    run_full_eda(cleaned_file)

    print("🔹 Training models...")
    run_models(cleaned_file)

    print("🔹 Building map dataset...")
    build_map_dataset(cleaned_file)

    print("✅ Pipeline finished")

if __name__ == "__main__":
    main()
