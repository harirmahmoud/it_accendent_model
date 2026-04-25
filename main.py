from fastapi import FastAPI
from model import load_model
from pydantic import BaseModel
import numpy as np

class InputData(BaseModel):
    CPU_LOAD: float
    MEMORY_LOAD: float
    DELAY: float
    ERROR_1000:float
    ERROR_1001:float
    ERROR_1002:float
    ERROR_1003:float


app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "Hello World"}

@app.get("/items/{item_id}")
def read_item(item_id: int):
    return {"item_id": item_id}

@app.post("/predict")
def predict(data: InputData):
    vector =[
        data.CPU_LOAD,
        data.MEMORY_LOAD,
        data.DELAY,
        data.ERROR_1000,
        data.ERROR_1001,
        data.ERROR_1002,
        data.ERROR_1003
    ]
    model=load_model()
    new_sample = np.array([vector])
    # predict
    prediction = model.predict(new_sample)
    # return prediction
    return {"prediction": prediction[0]}