# Multiobjective-retail-optimization-using-NSGA-II
Multi-objective optimization using NSGA-II with the Pymoo library on e-commerce datasets. Optimizes conflicting goals like reducing logistics cost vs. delivery time or maximizing customer satisfaction vs. expenses. Features Pareto front plots, custom problems, and real-world data support.

## 🚀 Objective

To optimize conflicting business goals in an e-commerce setting:
- **Minimize delivery time** to enhance customer satisfaction.
- **Minimize payment cost** to control operational expenses.

## 📦 Dataset

The dataset contains e-commerce order information including:
- Freight and payment values
- Product dimensions and weight
- Order and delivery timestamps

The file used: `final_data.csv.zip`

Key columns used:
- `freight_value`, `payment_value`
- `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm`
- `order_purchase_timestamp`, `order_delivered_customer_date`

## 🧠 Optimization Problem

We treat the decision variables as:
- Product weight, length, height, width, and freight value (normalized)

Objective functions:
1. **Payment Cost**
2. **Delivery Time (in days)**

The optimization uses nearest neighbor-based surrogate evaluation from the dataset.

## ⚙️ Technologies Used

- Python
- Pymoo (`NSGA2`)
- Scikit-learn (`MinMaxScaler`)
- Pandas, NumPy
- Matplotlib

## 📈 Features

- Custom `ElementwiseProblem` for mapping decision vectors to nearest neighbors in dataset
- NSGA-II optimization with 2 objectives
- Visualization of Pareto front (cost vs. delivery time)
- Post-optimization filtering for practical constraints

## ✅ Practical Filters Applied

After optimization, results are filtered with:
- Max weight: 2000 grams
- Max cost: ₹50
- Max delivery time: 10 days

Filtered solutions provide business-viable options from the Pareto front.

## 📊 Visualization

The Pareto front shows the trade-off between:
- Delivery Time (X-axis)
- Payment Cost (Y-axis)

Useful for decision-makers to balance between fast shipping and operational cost.

## 🔧 How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn pymoo
   ```

2. Place `final_data.csv.zip` in the project directory.

3. Run the Python script:
   ```bash
   python main.py
   ```

## 📁 Project Structure

```
.
├── final_data.csv.zip
├── main.py
└── README.md
```

## 📌 Notes

- The approach is extendable to other domains with structured multi-objective datasets.
- Future work can include more sophisticated surrogate models (e.g., KNN, regression).

## 📈 output
<img width="1002" height="837" alt="Screenshot 2025-08-07 233325" src="https://github.com/user-attachments/assets/b24641f4-4df9-4497-83be-39e65a1775f0" />
    
