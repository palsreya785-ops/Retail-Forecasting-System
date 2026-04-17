import numpy as np
from scipy.stats import norm

def calculate_inventory(forecast, std_dev, lead_time, service_level=0.95):
    z = norm.ppf(service_level)

    demand_lead_time = sum(forecast[:lead_time])
    safety_stock = z * std_dev * (lead_time ** 0.5)

    reorder_point = demand_lead_time + safety_stock

    return safety_stock, reorder_point