import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination

# Load your dataset
df = pd.read_csv("final_data.csv.zip")

# Convert datetime columns
df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
df['order_delivered_customer_date'] = pd.to_datetime(df['order_delivered_customer_date'])

# Compute delivery time in days
df['delivery_time_days'] = (df['order_delivered_customer_date'] - df['order_purchase_timestamp']).dt.total_seconds() / (3600 * 24)

# Clean and select required columns
cols = ['freight_value', 'payment_value', 'product_weight_g',
        'product_length_cm', 'product_height_cm', 'product_width_cm', 'delivery_time_days']

df = df[cols].dropna()

# Features and objectives
X = df[['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm', 'freight_value']].values
Y = df[['payment_value', 'delivery_time_days']].values

# Normalize
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_Y = MinMaxScaler()
Y_scaled = scaler_Y.fit_transform(Y)

# Define Problem
class ECommerceProblem(ElementwiseProblem):
    def __init__(self, X_data, Y_data):
        super().__init__(n_var=X_data.shape[1],
                         n_obj=2,
                         n_constr=0,
                         xl=0.0,
                         xu=1.0)
        self.X_data = X_data
        self.Y_data = Y_data

    def _evaluate(self, x, out, *args, **kwargs):
        distances = np.linalg.norm(self.X_data - x, axis=1)
        idx = np.argmin(distances)
        out["F"] = self.Y_data[idx]

# Create and solve the problem
problem = ECommerceProblem(X_scaled, Y_scaled)
algorithm = NSGA2(pop_size=100)
termination = get_termination("n_gen", 100)

result = minimize(problem, algorithm, termination, seed=1, save_history=True, verbose=True)

# Rescale the results
X_opt = scaler_X.inverse_transform(result.X)
Y_opt = scaler_Y.inverse_transform(result.F)

# Show top 5 optimal solutions
for i in range(5):
    print(f"Solution {i+1}:")
    print("Inputs (decision vars):", X_opt[i])
    print("Objectives [Cost, Delivery Time]:", Y_opt[i])
    print("-----")
    import matplotlib.pyplot as plt

# Plot Pareto front
costs = Y_opt[:, 0]
delivery_times = Y_opt[:, 1]

plt.figure(figsize=(8,6))
plt.scatter(delivery_times, costs, c='blue', edgecolors='k', alpha=0.7)
plt.xlabel("Delivery Time (Days)")
plt.ylabel("Payment Value (₹)")
plt.title("Pareto Front: Delivery Time vs Payment Cost")
plt.grid(True)
plt.show()
# Define filters for practical solutions
max_weight = 2000  # grams
max_cost = 50      # INR
max_delivery = 10  # days

# Extract weights (1st column of decision vars)
weights = X_opt[:, 0]

# Create mask for practical solutions
mask = (weights <= max_weight) & (Y_opt[:, 0] <= max_cost) & (Y_opt[:, 1] <= max_delivery)

# Filtered solutions
X_feasible = X_opt[mask]
Y_feasible = Y_opt[mask]

# Print them
print("\n Practical Feasible Solutions:\n")
for i in range(len(X_feasible)):
    print(f"Solution {i+1}:")
    print("Inputs:", X_feasible[i])
    print("Objectives [Cost, Delivery Time]:", Y_feasible[i])
    print("-----")
