import pandas as pd
import numpy as np
import pickle

# Dataset paths for each division
DATASET_PATHS = {
    "Barisal": r"E:\xxx\updated_2022-2024_Barisal_Area_Total_Sorted_Date_Fixed.xlsx",
    "Chittagong": r"E:\xxx\updated_2022-2024_Chattogram_Area_Total_Sorted_Date_Fixed.xlsx",
    "Cumilla": r"E:\xxx\updated_2022-2024_Cumilla_Area_Total_Sorted_Date_Fixed.xlsx",
    "Dhaka": r"E:\xxx\updated_2022-2024_Dhaka_Area_Total_Sorted_Date_Fixed.xlsx",
    "Khulna": r"E:\xxx\updated_2022-2024_Khulna_Area_Total_Sorted_Date_Fixed.xlsx",
    "Mymensingh": r"E:\xxx\updated_2022-2024_Mymensingh_Area_Total_Sorted_Date_Fixed.xlsx",
    "Rajshahi": r"E:\xxx\updated_2022-2024_Rajshahi_Area_Total_Sorted_Date_Fixed.xlsx",
    "Rangpur": r"E:\xxx\updated_2022-2024_Rangpur_Area_Total_Sorted_Date_Fixed.xlsx",
    "Sylhet": r"E:\xxx\updated_2022-2024_Sylhet_Area_Total_Sorted_Date_Fixed.xlsx"
}

# Function to process each file and calculate GER and CEF
def process_file(file_path):
    # Load the dataset
    df = pd.read_excel(file_path)
    
    # Add the 'demand' column as the sum of Day Peak and Evening Peak values
    df['demand'] = df['during (Day Peak)(MW)'] + df['during(Ev. Peak)(MW)']
    
    # Calculate Renewable Energy and Total Energy Generation
    df['Renewable Energy (MW)'] = df['for Fuel(Limitation)(MW)'] + df['for plant. S/D(M/C Problem)(MW)']
    df['Total Energy Generation (MW)'] = (
        df['On yesterday(Day Peak)(MW)'] + 
        df['yesterday(Ev. Peak)(MW)'] + 
        df['during (Day Peak)(MW)'] + 
        df['during(Ev. Peak)(MW)']
    )

    # Calculate Green Energy Ratio (GER)
    df['GER'] = (df['Renewable Energy (MW)'] / df['Total Energy Generation (MW)']) * 100
    average_ger = df['GER'].mean()

    # CEF Calculation
    baseline_ef = 400
    # Calculate Emission Factor based on fuel limitation and demand
    df['Emission Factor (kg CO2e/MWh)'] = baseline_ef + (df['for Fuel(Limitation)(MW)'] / df['demand']) * 200
    # Clip the values of Emission Factor between 400 and 800
    df['Emission Factor (kg CO2e/MWh)'] = df['Emission Factor (kg CO2e/MWh)'].clip(lower=400, upper=800)
    # Calculate CEF by replacing Inf or NaN values with the baseline EF (400)
    df['CEF (kg CO2e/MWh)'] = df['Emission Factor (kg CO2e/MWh)'].replace([np.inf, -np.inf], np.nan).fillna(baseline_ef)
    average_cef = df['CEF (kg CO2e/MWh)'].mean()

    return average_ger, average_cef

# Process all divisions and store results
results = {}
for division, file_path in DATASET_PATHS.items():
    try:
        average_ger, average_cef = process_file(file_path)
        results[division] = {
            'Average GER (%)': average_ger,
            'Average CEF (kg CO2e/MWh)': average_cef
        }
    except Exception as e:
        print(f"Error processing {division}: {e}")

# Save results to test2result.pkl
with open('test2result.pkl', 'wb') as f:
    pickle.dump(results, f)

print("Precomputation complete. Results saved to test2result.pkl")