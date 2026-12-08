"""Shipping charge for the XYZ Route & Rate app (Job 2).

Uses Person 2's model: predict_shipping_cost.py + model_part1/2/3.joblib
(a LightGBM + XGBoost + CatBoost ensemble built on FedEx's rate sheets).
"""
import math

from predict_shipping_cost import predict_shipping_cost

# False = the real model is connected, so the app shows no "demo price" warning.
IS_PLACEHOLDER = False

DIM_DIVISOR = 194  # from FedEx: billable weight uses L x W x H / 194

# The FedEx services the model was trained on (FedEx Freight left out: it is not parcel shipping).
SERVICES = [
    "FedEx Ground",
    "FedEx Express Saver",
    "FedEx 2Day",
    "FedEx 2Day AM",
    "FedEx Standard Overnight",
    "FedEx Priority Overnight",
    "FedEx Priority Overnight Sat",
    "FedEx First Overnight",
]


def billable_weight(weight_lb, length_in, width_in, height_in):
    """The bigger of the actual weight and the dimensional weight, rounded up to a whole pound."""
    dim = (length_in * width_in * height_in) / DIM_DIVISOR
    return math.ceil(max(weight_lb, dim))


def predict_details(ship_to_zip, warehouse, service, item, weight_lb, length_in, width_in, height_in):
    """Everything the model returns for one package (dict), shipping from `warehouse`."""
    return predict_shipping_cost(
        dest_zip=ship_to_zip,
        ship_via=service,
        weight=weight_lb,
        box_l=length_in, box_w=width_in, box_h=height_in,
        origin=warehouse,
        item=item or None,
    )


def predict_charge(ship_to_zip, warehouse, service, item, weight_lb, length_in, width_in, height_in, **_):
    """Predicted FedEx charge in dollars (float)."""
    return float(predict_details(ship_to_zip, warehouse, service, item,
                                 weight_lb, length_in, width_in, height_in)["predicted_cost"])
