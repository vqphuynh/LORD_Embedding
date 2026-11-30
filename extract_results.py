import os
import csv

def collect_avg_values(root_dir, filter: str, output_file):
    not_header_yet = True

    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith(filter):
                file_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(file_path, root_dir)
                
                if not_header_yet:
                    not_header_yet = False
                    with open(file_path, newline='', encoding='utf-8') as f:
                        reader = csv.reader(f)
                        next(reader)    # Skip the first row (header)
                        
                        # Loop through the remaining rows
                        for row in reader:
                            if row:  # Make sure the row is not empty
                                print(f', {row[0]}', end='', file=output_file)

                try:
                    print(f'\n{rel_path}', end='', file=output_file)
                    with open(file_path, newline='', encoding='utf-8') as f:
                        reader = csv.reader(f)
                        next(reader)    # Skip the first row (header)
                        
                        # Loop through the remaining rows
                        for row in reader:
                            if row:  # Make sure the row is not empty
                                print(f', {row[-1]}', end='', file=output_file)

                except Exception as e:
                    print(f"Error reading {file_path}: {e}", file=output_file)

# Example usage
# m_values = [0, 0.1, 5, 10, 15, 20, 25, 30, 35]
# with open("export.txt", 'w') as f:
#     for m in m_values:
#         print(f'\n\nm = {m}', file=f)
#         # root_dir = f"outputs/embedding/statistic/synthetic/m{m}"
#         root_dir = f"outputs/embedding/statistic/real/m{m}"
#         collect_avg_values(root_dir, "lord_results.csv", f)
#         print(file=f)
#         collect_avg_values(root_dir, "train_statistic.csv", f)
#         print(file=f)
#         collect_avg_values(root_dir, "test_statistic.csv", f)

import argparse
parser = argparse.ArgumentParser(description="Provide: root_dir, filter_name, output_filename")
parser.add_argument("root_dir", type=str)
parser.add_argument("filter_name", type=str)
parser.add_argument("output_filename", type=str)

args = parser.parse_args()

with open(args.output_filename, 'w') as f:
    collect_avg_values(args.root_dir, args.filter_name, f)
    print(file=f)
