import os
import pandas as pd

# folder with CSV files (current folder)
folder_path = '.'

# loop through all files in folder
for filename in os.listdir(folder_path):
    if filename.lower().endswith('.csv'):
        file_path = os.path.join(folder_path, filename)
        try:
            # read first row
            df = pd.read_csv(file_path, nrows=1)
            if 'Date' in df.columns:
                first_date = df.loc[0, 'Date']
                # get year part
                day, month, year = map(int, first_date.split('/'))
                season_start = year
                season_end = year + 1
                season_name = f"{season_start}-{season_end}"
                
                # new file path
                new_file_path = os.path.join(folder_path, f"{season_name}.csv")
                
                # handle duplicates
                counter = 1
                while os.path.exists(new_file_path):
                    new_file_path = os.path.join(folder_path, f"{season_name}_{counter}.csv")
                    counter += 1
                
                os.rename(file_path, new_file_path)
                print(f"Renamed {filename} -> {os.path.basename(new_file_path)}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")
