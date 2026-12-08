"""Find which XYZ warehouse should ship a package.

Rule: ship from the warehouse with the lower FedEx zone (= lower cost).
If both are in the same zone, ship from the closer one.

Needs only Python - no installs. Keep warehouse_lookup.csv in the same folder.

Use it in your code:
    from find_warehouse import find_warehouse
    find_warehouse("98445")
    # {'warehouse': 'Fullerton', 'zip': '98445', 'city': 'Tacoma', 'state': 'WA',
    #  'miles_from_san_antonio': 1772.7, 'miles_from_fullerton': 946.6,
    #  'zone_from_san_antonio': 7, 'zone_from_fullerton': 5}

Or from the command line:
    python find_warehouse.py 98445
"""
import csv
import os
import sys

_LOOKUP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "warehouse_lookup.csv")
_lookup = None


def _load():
    global _lookup
    if _lookup is None:
        with open(_LOOKUP_FILE, newline="", encoding="utf-8") as f:
            _lookup = {row["zip"]: row for row in csv.DictReader(f)}
    return _lookup


def find_warehouse(zip_code):
    """Return the recommended warehouse and details for a US ZIP code.

    Accepts '98445', 98445, '98445-1234' or '2324' (leading zeros added).
    Raises ValueError if the ZIP is not valid.
    """
    z = str(zip_code).strip().split("-")[0]
    if not z.isdigit() or len(z) > 5:
        raise ValueError(f"'{zip_code}' is not a valid ZIP code")
    z = z.zfill(5)
    table = _load()
    row = table.get(z)
    if row is None:
        # Newer ZIPs missing from our list: use the closest ZIP with the same first 3 digits
        same_area = [k for k in table if k[:3] == z[:3]]
        if not same_area:
            raise ValueError(f"ZIP {z} was not found")
        row = table[min(same_area, key=lambda k: abs(int(k) - int(z)))]
    return {
        "warehouse": row["warehouse"],
        "zip": z,
        "city": row["city"],
        "state": row["state"],
        "miles_from_san_antonio": float(row["miles_from_san_antonio"]),
        "miles_from_fullerton": float(row["miles_from_fullerton"]),
        "zone_from_san_antonio": _zone(row["zone_from_san_antonio"]),
        "zone_from_fullerton": _zone(row["zone_from_fullerton"]),
    }


def _zone(value):
    return int(float(value)) if value else None  # blank for Puerto Rico / Virgin Islands


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python find_warehouse.py <ZIP code>")
        sys.exit(1)
    r = find_warehouse(sys.argv[1])
    print(f"Ship to {r['city']}, {r['state']} ({r['zip']}) from: {r['warehouse']}")
    na = lambda z: "n/a" if z is None else z
    print(f"  San Antonio: {r['miles_from_san_antonio']:,.0f} miles, FedEx zone {na(r['zone_from_san_antonio'])}")
    print(f"  Fullerton:   {r['miles_from_fullerton']:,.0f} miles, FedEx zone {na(r['zone_from_fullerton'])}")
