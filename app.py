"""XYZ Route & Rate - web app.

Run it with:   streamlit run app.py
"""
import streamlit as st

from find_warehouse import find_warehouse
import pricing

MARKUP = 0.20  # XYZ wants to charge 20% over what FedEx bills

# ---------------------------------------------------------------- your team (edit these)
TEAM_NAME = "Team [Name]"
MEMBERS = ["[Person 1]", "[Person 2]", "[Person 3]"]
COURSE = "BAT 3305 · Fall 2026"

st.set_page_config(page_title="XYZ Route & Rate", layout="centered")

# Colours match the team's slide deck: navy, blue, orange.
st.markdown("""
<style>
  .block-container { padding-top: 2rem; }
  h3 { color: #1F5FAE !important; }
  [data-testid="stMetricValue"] { color: #14213D; }
  .xyz-footer { text-align: center; color: #6B7486; font-size: 0.85rem; margin-top: 2.5rem;
                padding-top: 1rem; border-top: 1px solid #DDE3EC; }
  .xyz-footer b { color: #14213D; }
</style>
""", unsafe_allow_html=True)

st.title("XYZ Route & Rate")
st.caption("Answer a few quick questions about the order. "
           "The app tells you which warehouse should ship it and what to charge the customer.")

tab_quote, tab_how = st.tabs(["Get a quote", "How it works"])

# ---------------------------------------------------------------- how it works tab
with tab_how:
    st.subheader("Using the app")
    st.markdown("""
Answer one question at a time. Each new question appears once you answer the one before.

1. Type the customer's **ZIP code**. The app shows the city so you can check it.
2. Choose the **FedEx service** the customer picked (Ground, 2Day, etc.).
3. Enter the box **weight** and **size**, then click **Get warehouse and price**.

Click **Start over** to clear everything for the next order.
""")

    st.subheader("What happens behind the scenes")
    st.markdown("""
1. **Finds the customer.** The ZIP code is looked up to get the city and its location on the map.
2. **Compares the two warehouses.** The app measures the distance from San Antonio, TX and Fullerton, CA,
   and finds the FedEx zone from each. FedEx charges more the higher the zone.
3. **Picks the warehouse.** The one in the **lower zone** wins. If both are in the same zone, the **closer** one wins.
4. **Works out the billable weight.** FedEx charges big, light boxes by size:
   length × width × height ÷ 194. It bills whichever is bigger, that or the real weight.
5. **Predicts the FedEx cost.** A machine-learning model starts from FedEx's published rate card and adjusts it
   using what FedEx actually billed on 12,000 past XYZ shipments: fuel surcharges, extra handling for long boxes,
   remote-area fees, and whether shipments to that area usually get residential charges.
6. **Adds XYZ's 20% markup** to get the price to charge the customer.
""")

    st.subheader("Why only two warehouses?")
    st.write("San Antonio and Fullerton are the only warehouses that stock every product, "
             "so the app always chooses between them. The product never changes which one is picked.")

    st.subheader("Key terms")
    st.table({
        "Term": ["FedEx zone", "Billable weight", "Long-box handling", "Delivery area surcharge", "Markup"],
        "Meaning": ["A price band based on distance. Higher zone = more expensive.",
                    "The weight FedEx charges for: the larger of the real weight and the size-based weight.",
                    "An extra FedEx fee for boxes longer than 48 inches or very large overall.",
                    "An extra FedEx fee for deliveries to remote or rural ZIP codes.",
                    "The 20% XYZ adds on top of the FedEx cost."],
    })

# ---------------------------------------------------------------- quote tab
def show_results(wh, service, item, weight, length, width, height):
    warehouse = wh["warehouse"]
    with st.spinner("Calculating the price..."):
        res = pricing.predict_details(wh["zip"], warehouse, service, item.strip(),
                                      weight, length, width, height)
    fedex_cost = float(res["predicted_cost"])
    customer_price = round(fedex_cost * (1 + MARKUP), 2)

    st.divider()
    st.markdown(f"#### Shipping to **{wh['city']}, {wh['state']} {wh['zip']}**")

    if pricing.IS_PLACEHOLDER:
        st.warning("Demo price: the pricing model is not connected yet, so the dollar amounts below are not real.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Ship from", warehouse)
    c2.metric("Expected FedEx cost", f"${fedex_cost:,.2f}")
    c3.metric("Charge the customer", f"${customer_price:,.2f}", help="FedEx cost + 20% markup")

    na = lambda z: "n/a" if z is None or z != z else int(z)
    zs, zf = wh["zone_from_san_antonio"], wh["zone_from_fullerton"]
    if zs is not None and zf is not None and zs != zf:
        reason = f"{warehouse} is in a lower FedEx zone, so it costs less to ship from there."
    else:
        reason = f"Both warehouses are in the same FedEx zone, so {warehouse} wins because it is closer."
    st.info(f"**Why {warehouse}?** {reason}")

    st.markdown("**Comparison of the two warehouses**")
    st.table({
        "Warehouse": ["San Antonio, TX", "Fullerton, CA"],
        "Distance (miles)": [f"{wh['miles_from_san_antonio']:,.0f}", f"{wh['miles_from_fullerton']:,.0f}"],
        "FedEx zone": [na(zs), na(zf)],
        "Recommended": ["✅" if warehouse == "San Antonio" else "", "✅" if warehouse == "Fullerton" else ""],
    })

    with st.expander("Package details used for the price"):
        dim = length * width * height / pricing.DIM_DIVISOR
        bw = res.get("billable_weight") or pricing.billable_weight(weight, length, width, height)
        das = {0: "None", 1: "Yes (delivery area)", 2: "Yes (extended area)", 3: "Yes (remote area)"}
        st.write(f"- Actual weight: **{weight:g} lb**")
        st.write(f"- Size-based (dimensional) weight: {length:g} × {width:g} × {height:g} ÷ 194 = **{dim:.1f} lb**")
        st.write(f"- FedEx bills the larger, rounded up: **{bw:g} lb**")
        st.write(f"- Service: **{service}**")
        st.write(f"- FedEx zone from {warehouse}: **{na(res.get('zone'))}**")
        st.write(f"- Long-box handling fee likely: **{'Yes' if res.get('is_long_box_ahs') else 'No'}**")
        st.write(f"- Remote delivery area surcharge: **{das.get(res.get('das_tier'), 'None')}**")
        st.write(f"- FedEx rate-card starting point: **${res['rule_baseline']:,.2f}**")


BLANK_ANSWERS = {"q_zip": "", "q_service": None, "q_item": "",
                 "q_weight": 5.0, "q_length": 36.0, "q_width": 8.0, "q_height": 8.0}


def start_over():
    for k, v in BLANK_ANSWERS.items():
        st.session_state[k] = v


def quote_steps():
    """One question at a time: each step appears once the one before it is answered."""
    # Step 1: ZIP code
    st.subheader("1. Where is it going?")
    zip_code = st.text_input("Destination ZIP code", placeholder="e.g. 98445", max_chars=10, key="q_zip")
    if not zip_code.strip():
        return
    try:
        wh = find_warehouse(zip_code)
    except ValueError:
        st.error("Please enter a valid 5-digit US ZIP code (for example 98445).")
        return
    st.success(f"📍 {wh['city']}, {wh['state']}")

    # Step 2: FedEx service
    st.subheader("2. Which FedEx service did the customer choose?")
    service = st.selectbox("FedEx service", pricing.SERVICES, index=None,
                           placeholder="Choose a service", key="q_service", label_visibility="collapsed")
    if service is None:
        return
    item = st.text_input("Item code (optional)", placeholder="e.g. XUP36-100", key="q_item")

    # Step 3: the box
    st.subheader("3. What is the box?")
    c1, c2, c3, c4 = st.columns(4)
    weight = c1.number_input("Weight (lb)", min_value=0.1, value=5.0, step=0.5, key="q_weight")
    length = c2.number_input("Length (in)", min_value=1.0, value=36.0, step=1.0, key="q_length")
    width = c3.number_input("Width (in)", min_value=1.0, value=8.0, step=1.0, key="q_width")
    height = c4.number_input("Height (in)", min_value=1.0, value=8.0, step=1.0, key="q_height")

    c1, c2 = st.columns([3, 1])
    go = c1.button("Get warehouse and price", type="primary", use_container_width=True)
    c2.button("Start over", on_click=start_over, use_container_width=True)
    if go:
        show_results(wh, service, item, weight, length, width, height)


with tab_quote:
    quote_steps()

st.markdown(f"""
<div class="xyz-footer">
  Built by <b>{TEAM_NAME}</b>: {" · ".join(MEMBERS)}<br>
  {COURSE} · Warehouse choice: lowest FedEx zone, ties go to the closer warehouse.
</div>
""", unsafe_allow_html=True)
