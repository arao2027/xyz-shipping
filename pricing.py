"""Shipping charge for the XYZ app  --  PERSON 2 FILLS THIS IN.

The app calls predict_charge(...) with everything below and shows the number
it returns. Replace the body of predict_charge with your real model (load it
once at the top of this file, e.g. with joblib) and set IS_PLACEHOLDER = False.
Keep the function name and arguments the same and the app needs no changes.
"""

# While True, the app shows a yellow "demo price" warning above the result.
IS_PLACEHOLDER = True

DIM_DIVISOR = 194  # from FedEx: billable weight uses L x W x H / 194

SERVICES = [
    "FedEx Ground",
    "FedEx Home Delivery",
    "FedEx Express Saver",
    "FedEx 2Day",
    "FedEx 2Day A.M.",
    "FedEx Standard Overnight",
    "FedEx Priority Overnight",
    "FedEx First Overnight",
]


def billable_weight(weight_lb, length_in, width_in, height_in):
    """The bigger of the actual weight and the dimensional weight, rounded up to a whole pound."""
    import math
    dim = (length_in * width_in * height_in) / DIM_DIVISOR
    return math.ceil(max(weight_lb, dim))


def predict_charge(ship_to_zip, warehouse, zone, service, item,
                   weight_lb, length_in, width_in, height_in, residential):
    """Return the predicted FedEx charge in dollars (a float).

    ship_to_zip  5-digit string        warehouse  "San Antonio" or "Fullerton"
    zone         FedEx zone from that warehouse (int, or None for PR/VI)
    service      one of SERVICES       item       item code typed by the user (may be "")
    weight_lb, length_in, width_in, height_in   box weight and size
    residential  True if delivering to a home
    """
    # ---- PLACEHOLDER: a made-up formula so the app can be built and tested.
    # ---- NOT the real model. Person 2 replaces everything below this line.
    bw = billable_weight(weight_lb, length_in, width_in, height_in)
    z = zone if zone is not None else 8
    speed = {"FedEx Ground": 1.0, "FedEx Home Delivery": 1.0,
             "FedEx Express Saver": 2.2, "FedEx 2Day": 2.6, "FedEx 2Day A.M.": 3.0,
             "FedEx Standard Overnight": 3.8, "FedEx Priority Overnight": 4.3,
             "FedEx First Overnight": 6.0}.get(service, 1.0)
    cost = (7.5 + 0.55 * bw + 0.9 * (z - 2)) * speed
    if residential:
        cost += 2.5
    return round(cost, 2)
