# Accuracy bench

seed 302; profiles legacy, balanced, adaptive; cubes identity, s-curve, film, saturated, legal-range, hue-twist, highlight-rolloff

All numbers are ΔE00 mean / P95 / max. The selection set drives the
candidate gate; the random and real test sets are locked final checks.
Software simulation only (synthetic LUTs, no camera measurement).

## legacy

| cube | train | selection | test random | test real |
|---|---|---|---|---|
| identity | 0.0294 / 0.0647 / 0.8200 | 0.0428 / 0.0997 / 0.8596 | 0.0321 / 0.0700 / 0.8150 | 0.0255 / 0.0521 / 0.2190 |
| s-curve | 0.0159 / 0.0366 / 0.2626 | 0.0197 / 0.0500 / 0.3178 | 0.0191 / 0.0400 / 0.2422 | 0.0126 / 0.0280 / 0.0705 |
| film | 0.1752 / 0.4004 / 1.9250 | 0.3342 / 1.4348 / 2.3738 | 0.1682 / 0.3593 / 1.6047 | 0.4320 / 1.9253 / 2.1065 |
| saturated | 0.4421 / 1.2938 / 4.1647 | 0.8387 / 2.3695 / 20.4143 | 0.5429 / 1.5073 / 4.9217 | 0.4404 / 0.9755 / 3.2340 |
| legal-range | 0.0442 / 0.0921 / 1.7670 | 0.0699 / 0.1379 / 1.8273 | 0.0331 / 0.0748 / 1.1750 | 0.0289 / 0.0585 / 1.2912 |
| hue-twist | 0.8673 / 2.3476 / 9.7179 | 1.4689 / 5.0235 / 29.7401 | 1.0779 / 2.6831 / 11.3086 | 0.8788 / 2.2268 / 3.9165 |
| highlight-rolloff | 0.0897 / 0.2365 / 0.7330 | 0.1283 / 0.3061 / 2.9032 | 0.1110 / 0.3058 / 0.9558 | 0.1010 / 0.2991 / 0.3009 |

## balanced

| cube | train | selection | test random | test real |
|---|---|---|---|---|
| identity | 0.0355 / 0.0808 / 0.6025 | 0.0414 / 0.0936 / 0.4928 | 0.0345 / 0.0693 / 0.6110 | 0.0259 / 0.0500 / 0.2150 |
| s-curve | 0.0173 / 0.0399 / 0.2329 | 0.0191 / 0.0465 / 0.2986 | 0.0181 / 0.0374 / 0.1960 | 0.0137 / 0.0289 / 0.0705 |
| film | 0.1549 / 0.3798 / 0.7163 | 0.1639 / 0.4054 / 0.7772 | 0.1419 / 0.3268 / 0.5607 | 0.1441 / 0.2717 / 0.6600 |
| saturated | 0.6425 / 1.8064 / 19.1426 | 0.8387 / 2.3695 / 20.4143 | 0.5429 / 1.5073 / 4.9217 | 0.4404 / 0.9755 / 3.2340 |
| legal-range | 0.0605 / 0.0914 / 1.7708 | 0.0770 / 0.1101 / 1.8192 | 0.0428 / 0.0727 / 0.8639 | 0.0338 / 0.0593 / 1.2857 |
| hue-twist | 1.1933 / 3.2867 / 27.7234 | 1.4689 / 5.0235 / 29.7401 | 1.0779 / 2.6831 / 11.3086 | 0.8788 / 2.2268 / 3.9165 |
| highlight-rolloff | 0.1251 / 0.2479 / 0.9798 | 0.1338 / 0.2631 / 1.1398 | 0.1265 / 0.2490 / 0.6540 | 0.0955 / 0.1653 / 0.5289 |

## adaptive

| cube | train | selection | test random | test real |
|---|---|---|---|---|
| identity | 0.0406 / 0.0821 / 0.5533 | 0.0449 / 0.1026 / 0.5854 | 0.0415 / 0.0783 / 0.4591 | 0.0400 / 0.0678 / 0.1859 |
| s-curve | 0.0169 / 0.0394 / 0.2422 | 0.0195 / 0.0467 / 0.3096 | 0.0190 / 0.0383 / 0.2080 | 0.0124 / 0.0251 / 0.0637 |
| film | 0.1603 / 0.3744 / 0.8907 | 0.1760 / 0.4491 / 0.9266 | 0.1477 / 0.3163 / 0.9509 | 0.1371 / 0.2560 / 0.6153 |
| saturated | 0.6218 / 1.7278 / 19.1426 | 0.8387 / 2.3695 / 20.4143 | 0.5429 / 1.5073 / 4.9217 | 0.4404 / 0.9755 / 3.2340 |
| legal-range | 0.0580 / 0.0881 / 1.7685 | 0.0770 / 0.1226 / 1.8313 | 0.0421 / 0.0738 / 0.8512 | 0.0356 / 0.0682 / 1.2905 |
| hue-twist | 1.1619 / 3.1202 / 27.7234 | 1.4689 / 5.0235 / 29.7401 | 1.0779 / 2.6831 / 11.3086 | 0.8788 / 2.2268 / 3.9165 |
| highlight-rolloff | 0.1045 / 0.2991 / 2.4055 | 0.1283 / 0.3061 / 2.9032 | 0.1110 / 0.3058 / 0.9558 | 0.1010 / 0.2991 / 0.3009 |

## Locked test tails (real held-out and over-white P95)

| profile | cube | real mean / P95 | over-white P95 |
|---|---|---|---|
| legacy | identity | 0.0255 / 0.0521 | 0.1003 |
| legacy | s-curve | 0.0126 / 0.0280 | 0.0598 |
| legacy | film | 0.4320 / 1.9253 | 1.9729 |
| legacy | saturated | 0.4404 / 0.9755 | 1.9383 |
| legacy | legal-range | 0.0289 / 0.0585 | 0.0246 |
| legacy | hue-twist | 0.8788 / 2.2268 | 3.4104 |
| legacy | highlight-rolloff | 0.1010 / 0.2991 | 0.2991 |
| balanced | identity | 0.0259 / 0.0500 | 0.1044 |
| balanced | s-curve | 0.0137 / 0.0289 | 0.0598 |
| balanced | film | 0.1441 / 0.2717 | 0.1276 |
| balanced | saturated | 0.4404 / 0.9755 | 1.9383 |
| balanced | legal-range | 0.0338 / 0.0593 | 0.0560 |
| balanced | hue-twist | 0.8788 / 2.2268 | 3.4104 |
| balanced | highlight-rolloff | 0.0955 / 0.1653 | 0.3064 |
| adaptive | identity | 0.0400 / 0.0678 | 0.1028 |
| adaptive | s-curve | 0.0124 / 0.0251 | 0.0519 |
| adaptive | film | 0.1371 / 0.2560 | 0.1699 |
| adaptive | saturated | 0.4404 / 0.9755 | 1.9383 |
| adaptive | legal-range | 0.0356 / 0.0682 | 0.0907 |
| adaptive | hue-twist | 0.8788 / 2.2268 | 3.4104 |
| adaptive | highlight-rolloff | 0.1010 / 0.2991 | 0.2991 |

## Gate (selection set, balanced/adaptive vs legacy)

- identity / balanced: **pass** (candidate 0.0414, baseline 0.0428; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- identity / adaptive: **pass** (candidate 0.0449, baseline 0.0428; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- s-curve / balanced: **pass** (candidate 0.0191, baseline 0.0197; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- s-curve / adaptive: **pass** (candidate 0.0195, baseline 0.0197; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- film / balanced: **pass** (candidate 0.1639, baseline 0.3342; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- film / adaptive: **pass** (candidate 0.1760, baseline 0.3342; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- saturated / balanced: **FAIL -> legacy fallback** (candidate 0.5287, baseline 0.8387; mean✓, p95✓, over_white_p95✓, grey_p95✗, max✓)
- saturated / adaptive: **FAIL -> legacy fallback** (candidate 0.5086, baseline 0.8387; mean✓, p95✓, over_white_p95✓, grey_p95✗, max✓)
- legal-range / balanced: **pass** (candidate 0.0770, baseline 0.0699; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- legal-range / adaptive: **pass** (candidate 0.0770, baseline 0.0699; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- hue-twist / balanced: **FAIL -> legacy fallback** (candidate 1.6468, baseline 1.4689; mean✗, p95✓, over_white_p95✓, grey_p95✗, max✓)
- hue-twist / adaptive: **FAIL -> legacy fallback** (candidate 1.6446, baseline 1.4689; mean✗, p95✓, over_white_p95✓, grey_p95✗, max✓)
- highlight-rolloff / balanced: **pass** (candidate 0.1338, baseline 0.1283; mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- highlight-rolloff / adaptive: **FAIL -> legacy fallback** (candidate 0.1493, baseline 0.1283; mean✗, p95✓, over_white_p95✓, grey_p95✓, max✓)

Legacy rows are the baseline; a fallback row means the requested profile was rejected and its payload equals the legacy result.

