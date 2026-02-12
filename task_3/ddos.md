# DDoS time interval detection from web server logs (regression approach)

## Log file
- Source: `http://max.ge/aiml_final/i_beroshvili25_91478_server.log`
- Put the file in this folder as: `./i_beroshvili25_91478_server.log`

## Goal
Find the **time interval(s)** of a DDoS attack using **regression analysis**: model baseline traffic and detect sustained positive deviations.

## Approach
1. **Parse timestamps** from each log line (e.g., `[12/Feb/2026:13:05:22 +0400]`).
2. **Aggregate** into requests per window (default: 60 seconds).
3. **Fit a robust regression baseline** with **HuberRegressor** (less sensitive to attack spikes).
4. Compute residual z-score \(z_t\) and flag windows where `z_t > 3.0`.
5. Merge consecutive flagged windows into **attack intervals** (default: ≥ 3 windows).

## Results (fill in after running)
Run the script and copy the intervals from `./detected_intervals.txt` into this section.

> Note: this environment cannot reach `max.ge` (connection blocked), so you must download the log and run the script locally to produce the exact intervals. The method is fully reproducible.

## Reproduce

```bash
python task_3/ddos_regression.py --log task_3/i_beroshvili25_91478_server.log.csv --outdir task_3 --z 2.5 --min-len 2


## Visualizations (generated)
After running, commit and embed:
- `![Requests per window](./requests_per_window.png)`
- `![Regression fit](./regression_fit.png)`
- `![Residual z-score](./residuals_z.png)`
## Detected DDoS interval(s)

I aggregated the log into **requests per minute**, fitted a **Huber regression baseline** (trend + daily cycle features), then computed residual **z-scores**. Minutes with residual z-score above the threshold were flagged and merged into intervals (minimum duration enforced).

**Parameters used**
- `z = 2.5`
- `min_len = 2` minutes

**Detected DDoS time interval(s)**
- **2024-03-22 18:38:00+04:00 → 2024-03-22 18:39:00+04:00**
- **2024-03-22 18:42:00+04:00 → 2024-03-22 18:43:00+04:00**

