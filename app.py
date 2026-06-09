from fastapi import FastAPI, HTTPException
import os
import json

app = FastAPI()

all_components = {}

PREDICTIONS_DIR = "Predictions"

for filename in os.listdir(PREDICTIONS_DIR):

    if filename.endswith(".json"):

        filepath = os.path.join(
            PREDICTIONS_DIR,
            filename
        )

        with open(filepath, "r", encoding="utf-8") as f:

            data = json.load(f)

            all_components.update(data)

print(f"Loaded {len(all_components)} components")


@app.get("/component/{component_name}")
def get_component(component_name: str):

    if component_name not in all_components:

        raise HTTPException(
            status_code=404,
            detail="Component not found"
        )

    return {
        "component": component_name,
        "history": all_components[component_name]
    }