# Final Evaluation Report — GrowthOrbit AI (Stage 7)

- **Requests CSV:** `dataset/marketing_requests.csv`
- **Output CSV:** `output.csv`
- **Overall Status:** **PASS**

## 1. Case & Budget Summary

| Metric | Value |
| --- | --- |
| Total cases processed | 500 / 500 |
| Successful cases | 500 |
| Failed cases | 0 |
| Validation failures | 0 |
| Missing case IDs | 0 |
| Duplicate case IDs | 0 |
| Total request budget (USD) | $70,136.00 |
| Total allocated budget (USD) | $63,595.00 |
| Total unallocated budget (USD) | $6,541.00 |
| Budget reconciliation delta | $0.0000 |
| Total warnings | 0 |

## 2. Objective-Wise Case Counts

| Objective | Case Count |
| --- | --- |
| `cost_per_outcome` | 418 |
| `max_confirmed_outcomes` | 30 |
| `net_value` | 52 |

## 3. Schema & Integrity Checks

- Exact 8-column header, unique `case_id` coverage (500 rows), valid JSON arrays, strict `as_of` cutoff provenance, and deterministic budget/constraint reconciliation verified.

## 4. Unresolved Cases / Warnings

- None. All cases passed deterministic validation with 0 warnings.
