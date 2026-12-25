-- Run against a table named scored_customers with model probabilities.
SELECT contract, COUNT(*) AS customers,
       AVG(churn_probability) AS mean_risk,
       SUM(churn_probability * monthly_charges * 6) AS estimated_revenue_at_risk
FROM scored_customers
GROUP BY contract
ORDER BY estimated_revenue_at_risk DESC;

