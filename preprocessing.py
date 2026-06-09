import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

def preprocess_data(df):
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], unit='ms')

    df['Price'] = df['Price'].fillna(method='bfill')
    df = df.drop_duplicates()

    df.reset_index(drop=True, inplace=True)
    df['Price'] = df['Price'] / 100.0

    df = df.set_index('Timestamp')
    df = df.groupby('Component').apply(lambda x: x['Price'].resample(
        'D').mean().interpolate()).reset_index()

    df = df.sort_values(['Component', 'Timestamp']).copy().reset_index(drop=True)
    min_length = 30

    valid_components = []

    for c in df['Component'].unique():

        length = len(
            df[df['Component'] == c]
        )

        if length >= min_length:
            valid_components.append(c)

    df = df[df['Component'].isin(valid_components)]

    le = LabelEncoder()
    df['Component_ID_enc'] = le.fit_transform(df['Component'])

    price_scaler = MinMaxScaler()
    df['Price_scaled'] = price_scaler.fit_transform(df['Price'].values.reshape(-1, 1))

    return df,  price_scaler