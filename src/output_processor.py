from datetime import datetime
import re
import pandas as pd

def process_ocr_results(ocr_results):
    """
    Process OCR results to extract relevant information.
    
    Args:
        ocr_results (list): List of OCR results.
        
    Returns:
        list: Processed results.
    """
    processed_results = []
    for detection in ocr_results:
        # Extract relevant information from each detection
        text = detection[1]  # Assuming the text is in the second element
        processed_results.append(text)
        print(f"Detected text: {text}")
    
    return processed_results


from typing import List, Tuple, Dict, Optional
from datetime import datetime
import pandas as pd
import re
import numpy as np
# Type definition for OCR result
OCRResult = Tuple[List[List[int]], str, float]



def is_date(text: str) -> bool:
    """Check if the text contains at least 6 digits (which would form a date)."""
    # Remove non-digit characters
    cleaned_text = re.sub(r'\D', '', text)  # This removes any character that is not a digit
    return len(cleaned_text) >= 6  # Check if there are at least 6 digits


def clean_date(text: str) -> str:
    """Normalize dates to dd.mm.yyyy."""
    text = text.replace(',', '.')
    text = re.sub(r'\.{2,}', '.', text)  # Replace multiple dots with a single dot
    match = re.match(r'(\d{2})[.,](\d{2})[.,](\d{4})', text)
    if match:
        return f"{match.group(1)}.{match.group(2)}.{match.group(3)}"
    return text

def group_by_rows(results: List[OCRResult], y_thresh: int = 15) -> List[List[OCRResult]]:
    """Group OCR results by horizontal alignment (based on midpoint Y)."""
    rows = []

    # Sort by midpoint Y of the bounding box
    results = sorted(results, key=lambda x: sum([pt[1] for pt in x[0]]) / 4)

    for item in results:
        mid_y = sum([pt[1] for pt in item[0]]) / 4
        added = False

        for row in rows:
            # Compute mid_y for the first item in the row
            row_mid_y = sum([pt[1] for pt in row[0][0]]) / 4
            if abs(row_mid_y - mid_y) < y_thresh:
                row.append(item)
                added = True
                break

        if not added:
            rows.append([item])

    return rows



def clean_text(text: str) -> str:
    return text.strip().strip('.').strip(',').strip()


def is_class_name(text: str) -> bool:
    return bool(re.fullmatch(r'[A-Z]{1}\d?', text.strip()))


def identify_reference_positions(grouped_rows: List[List[OCRResult]]) -> Optional[Dict[str, int]]:
    """Find a row with all 3 values and return its x-positions for class, start_date, expiry_date."""
    for row in grouped_rows:
        sorted_row = sorted(row, key=lambda x: x[0][0][0])
        fields = {"class": None, "start": None, "expiry": None}

        for item in sorted_row:
            text = clean_text(item[1])
            if is_class_name(text) and fields["class"] is None:
                fields["class"] = int(np.mean([pt[0] for pt in item[0]]))

            elif is_date(text):
                if fields["start"] is None:
                    fields["start"] = int(np.mean([pt[0] for pt in item[0]]))

                elif fields["expiry"] is None:
                    fields["expiry"] =int(np.mean([pt[0] for pt in item[0]]))    #   item[0][0][0]

        if all(fields.values()):
            return fields
    return None




def assign_by_position(items: List[OCRResult], ref_xs: Dict[str, int]) -> Dict[str, str]:
    result = {"class_name": "", "start_date": "", "expiry_date": ""}
    for item in items:
        text = clean_text(item[1])
        #x = item[0][0][0]
        x = np.mean([pt[0] for pt in item[0]])
        distances = {field: abs(x - ref_xs[field]) for field in ref_xs}
        closest = min(distances, key=distances.get)

        if closest == "class" and is_class_name(text):
            result["class_name"] = text
        elif closest in ["start", "expiry"] and is_date(text):
            date = clean_date(text)
            if closest == "start":
                result["start_date"] = date
            else:
                result["expiry_date"] = date
    return result



def classify_single_date(date_str: str) -> Tuple[str, str]:
    """Classify a single date as start or expiry based on today's date."""
    today = datetime(2025, 5, 5)
    try:
        date_obj = datetime.strptime(date_str, "%d.%m.%Y")
        if date_obj < today:
            return date_str, ''  # start_date, expiry_date
        else:
            return '', date_str  # start_date, expiry_date
    except ValueError:
        return '', ''  # If the format is invalid


def extract_table_data(ocr_results: List[OCRResult]) -> pd.DataFrame:
    grouped = group_by_rows(ocr_results)  # Group based on Y coordinate
    data = []

    for row in grouped:
        # Sort left to right within the row
        sorted_row = sorted(row, key=lambda x: x[0][0][0])

        aligned = {"class_name": "", "start_date": "", "expiry_date": ""}
        date_list = []

        for item in sorted_row:
            text = clean_text(item[1])
            
            if is_class_name(text) and not aligned["class_name"]:
                aligned["class_name"] = text

            elif is_date(text):
                date = clean_date(text)
                date_list.append(date)

        # Assign dates only if they are in the same visual row
        if len(date_list) == 1:
            start, expiry = classify_single_date(date_list[0])
            aligned["start_date"] = start
            aligned["expiry_date"] = expiry
        elif len(date_list) >= 2:
            aligned["start_date"] = date_list[0]
            aligned["expiry_date"] = date_list[1]

        # Keep the row as long as at least one of the fields is filled
        if aligned["class_name"] or aligned["start_date"] or aligned["expiry_date"]:
            data.append(aligned)

    return pd.DataFrame(data)


from datetime import datetime, timedelta

def fill_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    df_filled = df.copy()

    for index, row in df_filled.iterrows():
        start = row['start_date']
        expiry = row['expiry_date']

        # Skip rows where both are filled or both are empty
        if (not start and not expiry) or (start and expiry):
            continue

        # Identify what is missing
        known_col = 'start_date' if start else 'expiry_date'
        missing_col = 'expiry_date' if start else 'start_date'
        known_date = start or expiry

        # Try to find a matching date in other rows to infer the missing one
        matches = df_filled[df_filled[known_col] == known_date]
        valid = matches[matches[missing_col] != '']

        if not valid.empty:
            df_filled.at[index, missing_col] = valid.iloc[0][missing_col]
        else:
            # Fallback: infer using 8-year difference
            try:
                date_obj = datetime.strptime(known_date, "%d.%m.%Y")
                if known_col == 'start_date':
                    new_date = (date_obj + timedelta(days=365*8)).strftime("%d.%m.%Y")
                    df_filled.at[index, 'expiry_date'] = new_date
                else:
                    new_date = (date_obj - timedelta(days=365*8)).strftime("%d.%m.%Y")
                    df_filled.at[index, 'start_date'] = new_date
            except ValueError:
                continue  # Invalid date format, skip

    return df_filled



def is_valid_date(date_str: str) -> bool:
    """Check if the date is valid according to the given ranges (dd.mm.yyyy)."""
    try:
        day, month, year = map(int, date_str.split('.'))
        # Check if day, month, year are within valid ranges
        if 1 <= day <= 31 and 1 <= month <= 12 and 1950 <= year <= 2050:
            # Check if the date actually exists in the calendar (valid day/month combo)
            datetime(year, month, day)
            return True
    except ValueError:
        return False
    return False

def fill_invalid_date(row: Dict[str, str], column: str, current_year: int = 2025) -> Dict[str, str]:
    """Fill invalid date based on surrounding information or logic."""
    if column == 'start_date' and not row[column]:
        # Fallback if start_date is empty
        if row['expiry_date'] and is_valid_date(row['expiry_date']):
            expiry_date = datetime.strptime(row['expiry_date'], "%d.%m.%Y")
            start_date = expiry_date.replace(year=expiry_date.year - 8)  # 8 years difference
            row['start_date'] = start_date.strftime("%d.%m.%Y")
        else:
            row['start_date'] = f"01.01.{current_year}"
    
    elif column == 'expiry_date' and not row[column]:
        # Fallback if expiry_date is empty
        if row['start_date'] and is_valid_date(row['start_date']):
            start_date = datetime.strptime(row['start_date'], "%d.%m.%Y")
            expiry_date = start_date.replace(year=start_date.year + 8)  # 8 years difference
            row['expiry_date'] = expiry_date.strftime("%d.%m.%Y")
        else:
            row['expiry_date'] = f"01.01.{current_year + 8}"

    return row


def correct_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Correct dates if they're invalid based on the specified rules."""
    for index, row in df.iterrows():
        # Check and fill invalid start_date and expiry_date
        if row['start_date'] and not is_valid_date(row['start_date']):
            row = fill_invalid_date(row, 'start_date')
        if row['expiry_date'] and not is_valid_date(row['expiry_date']):
            row = fill_invalid_date(row, 'expiry_date')
        df.loc[index] = row  # Update the row in the dataframe
    
    return df



import re

import re

def clean_date(text: str) -> str:
    """Normalize dates to dd.mm.yyyy and replace common OCR misreads."""
    replacements = {
        'o': '0', 'O': '0', 'Q': '0', 'u': '0', 'U': '0',
        'B': '8', 'S': '5', 's': '5',
        'G': '6', 'c': '6', 'C': '6',
        'g': '9', 'q': '9',
        't': '1', 'i': '1', 'I': '1', 'l': '1', 'L': '1',
        'z': '2', 'Z': '2',
        'T': '7',
        '!': '1', '|': '1', '\\': '1', '/': '1',
        '&': '8', '$': '8', '*': '8', '@': '8',
        '+': '1', '%': '5',
        '?': '2',
        'A': '4', 'D': '4'
    }

    # Apply replacements
    for k, v in replacements.items():
        text = text.replace(k, v)

    text = text.strip().replace(',', '.')
    text = re.sub(r'\.{2,}', '.', text)  # Replace multiple dots with one
    text = re.sub(r'\s+', '.', text)     # Replace all spaces with dots

    # Remove any leading/trailing dots
    text = text.strip('.')

    # Skip text like "Hi, Fill me manually"
    if 'Hi, Fill me manually' in text:
        return text

    # Handle pattern: dd.mm.yyyy or dd.mm.yy
    match = re.match(r'^(\d{2})[.,](\d{2})[.,](\d{4})$', text)
    if match:
        return f"{match.group(1)}.{match.group(2)}.{match.group(3)}"

    # Handle 9 digits with dots or no dots
    digits = re.sub(r'\D', '', text)  # Remove any non-digit characters
    if len(digits) == 9:
        # Split the digits as a, b, c, d, e, f, g, h, i (where a = first, i = last)
        a, b, c, d, e, f, g, h, i = digits

        # Check if e == 1 and d != 1 or d != 2, and remove the last digit (i)
        if e == '1' and d not in ['1', '2']:
            digits = digits[:-1]  # Remove the last digit (i)
        # Check if e != 1, and then check first digit (a)
        elif e != '1':
            if a == '1':
                digits = digits[1:]  # Remove the first digit (a)
            # If a != 1, leave the digits as is
        # If e == 1, we don't change anything else

        # Return in dd.mm.yyyy format
        return f"{digits[:2]}.{digits[2:4]}.{digits[4:]}"

    # Handle compact date like 13092018 or 1309.2018 or 13.09.18
    if len(digits) == 8:
        return f"{digits[:2]}.{digits[2:4]}.{digits[4:]}"

    elif len(digits) == 6:  # If year is two-digit, we assume 20xx
        return f"{digits[:2]}.{digits[2:4]}.20{digits[4:]}"

    return text



# Function to reorder the dataframe based on the custom order
def reorder_dataframe(df: pd.DataFrame, custom_order: list) -> pd.DataFrame:
    # Create a new dataframe to store the reordered rows
    reordered_data = []
    
    # Loop through the custom order and add rows from the original df
    for class_name in custom_order:
        # Check if class_name exists in the dataframe
        row = df[df['class_name'] == class_name]
        
        if not row.empty:
            # If the class_name exists, append the row to reordered_data
            reordered_data.append(row.iloc[0].to_dict())  # Convert the row to a dictionary and append
        else:
            # If the class_name doesn't exist, add an empty row with the right structure
            reordered_data.append({
                'class_name': class_name,
                'start_date': '',
                'expiry_date': ''
            })
    
    # Convert the reordered data back to a DataFrame
    reordered_df = pd.DataFrame(reordered_data)
    
    return reordered_df


import pandas as pd

def fill_accessible_classes(df: pd.DataFrame) -> pd.DataFrame:
    # Define access mapping
    access_map = {
        'A1': ['A'],
        'A': ['A1', 'G1'],
        'B1': ['G1'],
        'B': ['G1'],
        'B2': ['G1'],
        'C1': ['B', 'G1'],
        'C': ['C1', 'B', 'J', 'G', 'G1'],
        'CE': ['C', 'C1', 'B', 'B1', 'G', 'G1', 'J'],
        'D1': ['C1', 'B', 'B1', 'G', 'G1'],
        'D': ['D1', 'C', 'C1', 'B', 'B1', 'G', 'G1', 'J'],
        'DE': ['D', 'D1', 'C', 'C1', 'CE', 'B', 'B1', 'G', 'G1', 'J'],
        'G1': ['G1'],
        'G': ['G1'],
        'J': ['G1']
        # 'H' has no dependencies
    }

    df = df.copy()  # Work on a copy

    # Convert class_name column to string to avoid issues
    df['class_name'] = df['class_name'].astype(str)

    # Create a lookup dictionary for easy access
    class_date_map = {
        row['class_name']: (row['start_date'], row['expiry_date'])
        for _, row in df.iterrows()
        if pd.notna(row['start_date']) and pd.notna(row['expiry_date']) and str(row['start_date']).strip() != '' and str(row['expiry_date']).strip() != ''
    }

    for left, rights in access_map.items():
        if left in class_date_map:
            left_start, left_expiry = class_date_map[left]
            for right in rights:
                # Proceed only if the right-hand class exists in df
                if right in df['class_name'].values:
                    right_idx = df[df['class_name'] == right].index[0]
                    right_start = df.at[right_idx, 'start_date']
                    right_expiry = df.at[right_idx, 'expiry_date']

                    if (pd.isna(right_start) or str(right_start).strip() == '') and \
                       (pd.isna(right_expiry) or str(right_expiry).strip() == ''):
                        if left == 'A':  # Special case — copy dates for A1 only
                            if right == 'A1':
                                df.at[right_idx, 'start_date'] = left_start
                                df.at[right_idx, 'expiry_date'] = left_expiry
                        else:
                            df.at[right_idx, 'start_date'] = "Hi, Fill me manually"
                            df.at[right_idx, 'expiry_date'] = "Hi, Fill me manually"

    return df






