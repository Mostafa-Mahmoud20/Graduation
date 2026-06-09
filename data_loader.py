import json
import pandas as pd
import numpy as np


def load_data(json_path):
    with open(json_path) as f:
       data = json.load(f)

    rows = []

    for component, stores in data.items():
        for store in stores:
            label = store.get('label')
            for entry in store.get('data', []):
                timestamp, price = entry
                rows.append({
                    'Component': component,
                    'Timestamp': timestamp,
                    'Price': price
                })

    df = pd.DataFrame(rows)
    return df