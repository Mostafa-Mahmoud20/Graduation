import numpy as np
import pandas as pd
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding, Flatten, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

def create_sequences_per_component(df, look_back):
    X_train, y_train, component_train = [], [], []
    X_val, y_val, component_val = [], [], []

    for component in df['Component_ID_enc'].unique():

        component_df = df[df['Component_ID_enc'] == component].sort_values('Timestamp')

        values = component_df[['Price_scaled']].values

        split_idx = int(len(values) * 0.9)

        train_values = values[:split_idx]
        test_values = values[split_idx:]

        for i in range(len(train_values) - look_back):
            X_train.append(train_values[i:i+look_back])
            y_train.append(train_values[i+look_back, 0])
            component_train.append(component)

        for i in range(len(test_values) - look_back):
            X_val.append(test_values[i:i+look_back])
            y_val.append(test_values[i+look_back, 0])
            component_val.append(component)

    return (
        np.array(X_train), np.array(y_train), np.array(component_train),
        np.array(X_val), np.array(y_val), np.array(component_val)
    )


def build_lstm_model(df, num_components, price_scaler, look_back=7,  future_days=7):
    X_train, y_train, component_train, X_val, y_val, component_val = create_sequences_per_component(df, look_back)
    component_train = component_train.reshape(-1, 1)
    component_val = component_val.reshape(-1, 1)

    price_input = Input(shape=(look_back, 1), name='price_input')
    component_input = Input(shape=(1,), name='component_input')

    component_emb = Embedding(
        input_dim=num_components,
        output_dim=16   
    )(component_input)

    component_emb = Flatten()(component_emb)

    x = LSTM(64)(price_input)
    x = Concatenate()([x, component_emb])

    x = Dense(16, activation='relu')(x)

    output = Dense(1)(x)

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=0
    )

    model = Model(
        inputs=[price_input, component_input],
        outputs=output
    )

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mae'
    )

    model.fit(
        [X_train, component_train],
        y_train,
        epochs=50,
        batch_size=32,
        validation_data=([X_val, component_val], y_val),
        callbacks=[early_stopping]
    )
    train_pred = model.predict([X_train, component_train])

    component_histories = {}

    for component in df['Component_ID_enc'].unique():

        component_df = (
            df[df['Component_ID_enc'] == component]
            .sort_values('Timestamp')
        )

        history = component_df['Price_scaled'].values.tolist()

        component_histories[component] = history


    for component in component_histories:
        component_histories[component] = [
            round(v, 8) for v in component_histories[component]
        ]

    def is_flat_window_lstm(values, tol=1e-3):
        arr = np.array(values, dtype=float)
        return np.var(arr) < tol

        
    future_predictions = {}

    for component in df['Component_ID_enc'].unique():

        history = component_histories[component].copy()

        preds_scaled = []

        for _ in range(future_days):

            window = history[-look_back:]

            if is_flat_window_lstm(window):

                flat_value = window[-1]   

                preds_scaled.append(flat_value)
                history.append(flat_value)
                continue

            x_input = np.array(window).reshape(1, look_back, 1)

            component_input = np.array([[component]])

            pred_scaled = model.predict(
                [x_input, component_input],
                verbose=0
            )[0, 0]

            preds_scaled.append(pred_scaled)

            history.append(pred_scaled)

        future_predictions[component] = preds_scaled


    future_predictions_real = {}

    for component, preds_scaled in future_predictions.items():

        preds_real = price_scaler.inverse_transform(
            np.array(preds_scaled).reshape(-1, 1)
        ).flatten()

        future_predictions_real[component] = preds_real

    future_rows = []

    for component in df['Component_ID_enc'].unique():

        component_df = (
            df[df['Component_ID_enc'] == component]
            .sort_values('Timestamp')
        )

        last_date = component_df['Timestamp'].max()

        component_name = component_df['Component'].iloc[0]

        preds = future_predictions_real[component]

        for i, pred in enumerate(preds, start=1):

            future_rows.append({
                'Component': component_name,
                'Component_ID_enc': component,
                'Timestamp': last_date + pd.Timedelta(days=i),
                'Predicted_Price': pred
            })

    future_df = pd.DataFrame(future_rows)

    y_train = y_train.reshape(-1, 1)
    residuals = y_train - train_pred

    for component in future_predictions:
        future_predictions[component] = [
            round(v, 8) for v in future_predictions[component]
        ]
    return residuals, component_train,future_predictions