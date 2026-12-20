# ---------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# ---------------------------------------------------------
import json
import logging
import os
import pickle
import numpy as np
import pandas as pd
import joblib

import azureml.automl.core
from azureml.automl.core.shared import logging_utilities, log_server
from azureml.telemetry import INSTRUMENTATION_KEY

from inference_schema.schema_decorators import input_schema, output_schema
from inference_schema.parameter_types.numpy_parameter_type import NumpyParameterType
from inference_schema.parameter_types.pandas_parameter_type import PandasParameterType
from inference_schema.parameter_types.standard_py_parameter_type import StandardPythonParameterType

data_sample = PandasParameterType(pd.DataFrame({"school": pd.Series(["example_value"], dtype="object"), "sex": pd.Series(["example_value"], dtype="object"), "age": pd.Series([0], dtype="int64"), "address": pd.Series(["example_value"], dtype="object"), "famsize": pd.Series(["example_value"], dtype="object"), "Pstatus": pd.Series(["example_value"], dtype="object"), "Medu": pd.Series([0], dtype="int64"), "Fedu": pd.Series([0], dtype="int64"), "Mjob": pd.Series(["example_value"], dtype="object"), "Fjob": pd.Series(["example_value"], dtype="object"), "reason": pd.Series(["example_value"], dtype="object"), "guardian": pd.Series(["example_value"], dtype="object"), "traveltime": pd.Series([0], dtype="int64"), "studytime": pd.Series([0], dtype="int64"), "failures": pd.Series([0], dtype="int64"), "schoolsup": pd.Series(["example_value"], dtype="object"), "famsup": pd.Series(["example_value"], dtype="object"), "paid": pd.Series(["example_value"], dtype="object"), "activities": pd.Series(["example_value"], dtype="object"), "nursery": pd.Series(["example_value"], dtype="object"), "higher": pd.Series(["example_value"], dtype="object"), "internet": pd.Series(["example_value"], dtype="object"), "romantic": pd.Series(["example_value"], dtype="object"), "famrel": pd.Series([0], dtype="int64"), "freetime": pd.Series([0], dtype="int64"), "goout": pd.Series([0], dtype="int64"), "Dalc": pd.Series([0], dtype="int64"), "Walc": pd.Series([0], dtype="int64"), "health": pd.Series([0], dtype="int64"), "absences": pd.Series([0], dtype="int64"), "G1": pd.Series([0], dtype="int64"), "G2": pd.Series([0], dtype="int64")}))
input_sample = StandardPythonParameterType({'data': data_sample})

result_sample = NumpyParameterType(np.array([0]))
output_sample = StandardPythonParameterType({'Results':result_sample})
sample_global_parameters = StandardPythonParameterType(1.0)

try:
    log_server.enable_telemetry(INSTRUMENTATION_KEY)
    log_server.set_verbosity('INFO')
    logger = logging.getLogger('azureml.automl.core.scoring_script_v2')
except:
    pass


def get_model_root(model_root: str):
    root_contents = os.listdir(model_root)
    logger.info(f"List model root dir: {os.listdir(model_root)}")
    if len(root_contents) == 1:
        root_file_path = os.path.join(model_root, root_contents[0])
        return root_file_path if os.path.isdir(root_file_path) else model_root
    else:
        raise Exception("Unexpected. root must contain a model file or a mlflow model directory")


def init():
    global model
    # This name is model.id of model that we want to deploy deserialize the model file back
    # into a sklearn model
    model_root = get_model_root(os.getenv('AZUREML_MODEL_DIR'))
    model_path = os.path.join(model_root, 'model.pkl')
    path = os.path.normpath(model_path)
    path_split = path.split(os.sep)
    log_server.update_custom_dimensions({'model_name': path_split[-3], 'model_version': path_split[-2]})
    try:
        logger.info("Loading model from path.")
        model = joblib.load(model_path)
        logger.info("Loading successful.")
    except Exception as e:
        logging_utilities.log_traceback(e, logger)
        raise

@input_schema('Inputs', input_sample)
@input_schema('GlobalParameters', sample_global_parameters, convert_to_provided_type=False)
@output_schema(output_sample)
def run(Inputs, GlobalParameters=1.0):
    data = Inputs['data']
    result = model.predict(data)
    return {'Results':result.tolist()}
