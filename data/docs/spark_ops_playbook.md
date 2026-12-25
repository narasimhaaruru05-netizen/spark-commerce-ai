\# Spark Commerce AI Operations Playbook



\## 1. Fraud Shield Escalation Policy

\- Any transaction with a fraud probability >= 0.70 is classified as HIGH risk and must be blocked automatically pending manual review within 2 hours.

\- Transactions with fraud probability between 0.40 and 0.69 are MEDIUM risk and require step-up verification (OTP or 3DS challenge).

\- Transactions below 0.40 are LOW risk and auto-approved.

\- Key fraud signals monitored by LightGBM v1 include transaction amount ratio vs. user average, 5-minute transaction velocity, 1-hour transaction velocity, distance from home location, international flag, new device flag, and late-night hour (1 AM to 5 AM).



\## 2. Inventory \& Reorder Policy

\- Safety stock is set to 2 days of average forecasted daily demand.

\- Reorder point = (average daily demand \* supplier lead time in days) + safety stock.

\- SKUs with current stock below (average daily demand \* lead time) are flagged as HIGH stockout risk and require expedited purchase orders within 24 hours.

\- SKUs below the reorder point but above lead-time demand are flagged as MEDIUM stockout risk and queued for standard replenishment.

\- SKUs monitored: SKU-101 Wireless Earbuds (lead time 5 days, unit cost $35), SKU-102 Mechanical Keyboard (lead time 7 days, unit cost $65), SKU-103 USB-C Hub (lead time 4 days, unit cost $22), SKU-104 Smart Watch (lead time 10 days, unit cost $120), and SKU-105 Laptop Stand (lead time 3 days, unit cost $28).



\## 3. SLA \& Observability Standards

\- Target gateway latency for scoring endpoints (/fraud/score and /forecast/predict) is under 150ms at P95.

\- All HTTP requests, status codes, and latencies are exported to Prometheus via GET /metrics.

\- Model drift checks should be scheduled weekly; if fraud ROC-AUC drops below 0.75 or forecast MAPE exceeds 20%, trigger automated retraining.



\## 4. Return \& Refund Policy

\- Customers may return electronics within 30 days of delivery in original packaging for a full refund.

\- Accounts with more than 3 high-value returns in 30 days are routed to the Fraud Shield team for manual review.

\- Expedited replacements for stockout delays receive a 10% loyalty credit.

