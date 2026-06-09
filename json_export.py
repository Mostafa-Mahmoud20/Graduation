import json
from collections import defaultdict
import pandas as pd

def export_json(full_df, save_path):
    
    df_json = full_df.copy()

    df_json["Timestamp"] = pd.to_datetime(df_json["Timestamp"])
    df_json["Timestamp"] = df_json["Timestamp"].astype("int64") // 10**6  # ms

    result = defaultdict(list)

    for component, group in df_json.groupby("Component"):

        group = group.sort_values("Timestamp")

        data_list = []

        for _, row in group.iterrows():

            price = row["Price"]

            if pd.isna(price):
                price = None

            data_list.append([
                int(row["Timestamp"]),
                price
            ])

        result[component].append({
            "data": data_list
        })

    result = dict(result)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)



