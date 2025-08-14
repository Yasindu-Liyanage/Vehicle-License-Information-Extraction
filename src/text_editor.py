import os
import pandas as pd

def save_dataframe_as_text(df: pd.DataFrame, image_path: str, base_dir: str = "outputs"):
    try:
        # Column widths
        class_width = 3
        start_width = 21
        end_width = 21

        # Extract image base name
        image_name = os.path.splitext(os.path.basename(image_path))[0]

        os.makedirs(base_dir, exist_ok=True)
        file_path = os.path.join(base_dir, f"{image_name}.txt")

        # Debugging: check the content of the DataFrame
        print(f"DataFrame has {len(df)} rows")
        if df.empty:
            print("DataFrame is empty!")
            return

        print(f"Columns: {df.columns}")  # Check the columns

        # Clean data
        df['start_date'] = df['start_date'].astype(str)
        df['expiry_date'] = df['expiry_date'].astype(str)

        # Filter out rows with invalid date formats but keep those with placeholders
        # This will keep rows with "Hi, Fill me manually" and keep rows with valid date formats.
        valid_dates_start = df['start_date'].str.match(r"\d{2}\.\d{2}\.\d{4}") | df['start_date'].str.contains('Hi, Fill me manually', na=False)
        valid_dates_end = df['expiry_date'].str.match(r"\d{2}\.\d{2}\.\d{4}") | df['expiry_date'].str.contains('Hi, Fill me manually', na=False)

        # Apply the filters to keep valid rows
        df = df[valid_dates_start & valid_dates_end]

        # Debugging: check after cleaning
        print(f"Data after cleaning: {df.head()}")

        with open(file_path, "w", encoding="utf-8") as file:
            print(f"Writing to file: {file_path}")  # Debugging line
            # Write header
            file.write(f"{'class':<{class_width}} | {'start_date':<{start_width}} | {'expiry_date':<{end_width}}\n")
            file.write("-" * (class_width + start_width + end_width + 6) + "\n")  # 6 for ' | ' separators

            # Write rows
            for _, row in df.iterrows():
                print(f"Writing row: {row}")  # Debugging line
                class_name = str(row['class_name'])[:class_width].ljust(class_width)
                start_date = str(row['start_date'])[:start_width].ljust(start_width)
                end_date = str(row['expiry_date'])[:end_width].ljust(end_width)

                file.write(f"{class_name} | {start_date} | {end_date}\n")

        print(f"DataFrame saved to '{file_path}'.")

    except PermissionError:
        print(f"Permission denied when writing to '{file_path}'.")
    except FileNotFoundError:
        print(f"File or directory not found for '{file_path}'.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

