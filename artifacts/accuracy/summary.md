# Accuracy bench

seed 302; profiles legacy, balanced, adaptive; cubes identity, s-curve, film, saturated, legal-range, hue-twist, highlight-rolloff

All numbers are ΔE00 mean / P95 / max. The selection set drives the
candidate gate; the random and real test sets are locked final checks.
Software simulation only (synthetic LUTs, no camera measurement).

## legacy

| cube | train | selection | test random | test real |
|---|---|---|---|---|
| identity | 0.0288 / 0.0658 / 0.8869 | 0.0392 / 0.0898 / 0.9294 | 0.0334 / 0.0728 / 0.8881 | 0.0259 / 0.0550 / 0.1222 |
| s-curve | 0.0160 / 0.0371 / 0.3195 | 0.0185 / 0.0456 / 0.3479 | 0.0193 / 0.0406 / 0.2945 | 0.0129 / 0.0290 / 0.0757 |
| film | 0.1801 / 0.4865 / 1.0797 | 0.2445 / 0.6562 / 1.2011 | 0.1958 / 0.4687 / 1.1093 | 0.2124 / 0.3772 / 0.9397 |
| saturated | 0.4297 / 1.2584 / 4.2478 | 0.8319 / 2.3319 / 20.9870 | 0.5224 / 1.4508 / 3.8711 | 0.4364 / 0.9467 / 3.9510 |
| legal-range | 0.0405 / 0.0883 / 1.2892 | 0.0594 / 0.1245 / 1.3264 | 0.0340 / 0.0768 / 1.2735 | 0.0294 / 0.0603 / 0.8639 |
| hue-twist | 0.8724 / 2.3561 / 10.6734 | 1.4577 / 5.0410 / 30.2266 | 1.1110 / 2.7904 / 11.9929 | 0.8906 / 2.2241 / 4.3305 |
| highlight-rolloff | 0.0948 / 0.2586 / 0.5525 | 0.1404 / 0.3912 / 3.3646 | 0.1287 / 0.3437 / 0.9543 | 0.1000 / 0.3912 / 0.3912 |

## balanced

| cube | train | selection | test random | test real |
|---|---|---|---|---|
| identity | 0.0309 / 0.0793 / 1.4800 | 0.0353 / 0.0879 / 1.4603 | 0.0297 / 0.0700 / 1.1989 | 0.0249 / 0.0422 / 0.1119 |
| s-curve | 0.0166 / 0.0403 / 0.2750 | 0.0183 / 0.0469 / 0.3358 | 0.0184 / 0.0387 / 0.2229 | 0.0130 / 0.0287 / 0.0757 |
| film | 0.1539 / 0.3964 / 1.0752 | 0.1622 / 0.4163 / 0.9366 | 0.1370 / 0.3197 / 0.9817 | 0.1462 / 0.2703 / 0.6071 |
| saturated | 0.2716 / 0.7186 / 5.1582 | 0.3404 / 1.2950 / 4.9207 | 0.2661 / 0.6080 / 2.7866 | 0.5053 / 3.0562 / 4.4676 |
| legal-range | 0.0485 / 0.0917 / 1.2963 | 0.0586 / 0.1141 / 1.3273 | 0.0326 / 0.0710 / 0.8666 | 0.0299 / 0.0613 / 0.8631 |
| hue-twist | 1.3638 / 3.6096 / 22.4644 | 1.6005 / 5.0188 / 23.1806 | 1.2535 / 2.8467 / 10.0820 | 1.4357 / 5.6777 / 9.5750 |
| highlight-rolloff | 0.1179 / 0.2516 / 0.9502 | 0.1249 / 0.2538 / 1.1124 | 0.1295 / 0.2526 / 1.1097 | 0.0735 / 0.1364 / 0.3160 |

## adaptive

| cube | train | selection | test random | test real |
|---|---|---|---|---|
| identity | 0.0304 / 0.0722 / 1.4800 | 0.0356 / 0.0852 / 1.4603 | 0.0302 / 0.0685 / 1.1989 | 0.0245 / 0.0411 / 0.1119 |
| s-curve | 0.0163 / 0.0399 / 0.2750 | 0.0182 / 0.0468 / 0.3358 | 0.0183 / 0.0389 / 0.2229 | 0.0129 / 0.0287 / 0.0757 |
| film | 0.1545 / 0.3889 / 1.1455 | 0.1635 / 0.4104 / 1.0681 | 0.1414 / 0.3207 / 0.9627 | 0.1323 / 0.2546 / 0.7277 |
| saturated | 0.5248 / 1.7970 / 9.8508 | 0.5942 / 2.1134 / 9.5651 | 0.4818 / 1.5109 / 4.1430 | 0.7749 / 5.6084 / 7.7503 |
| legal-range | 0.0464 / 0.0847 / 1.4136 | 0.0578 / 0.1154 / 1.4704 | 0.0314 / 0.0712 / 1.1924 | 0.0281 / 0.0585 / 0.8634 |
| hue-twist | 1.3470 / 3.9124 / 21.3754 | 1.5653 / 4.7697 / 20.9840 | 1.2657 / 2.7830 / 10.0893 | 1.1865 / 4.7023 / 6.7658 |
| highlight-rolloff | 0.1054 / 0.2252 / 0.8706 | 0.1173 / 0.2392 / 1.2618 | 0.1230 / 0.2452 / 0.5830 | 0.0592 / 0.1369 / 0.3111 |

## Gate (selection set, balanced/adaptive vs legacy)

- identity: chose `None`; no candidate passed the selection gate; keeping the old baseline
  - balanced: FAIL (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✗)
  - adaptive: FAIL (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✗)
- s-curve: chose `adaptive`; lowest selection mean among 2 passing candidates
  - balanced: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
  - adaptive: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- film: chose `balanced`; lowest selection mean among 2 passing candidates
  - balanced: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
  - adaptive: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- saturated: chose `balanced`; lowest selection mean among 2 passing candidates
  - balanced: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
  - adaptive: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- legal-range: chose `adaptive`; lowest selection mean among 2 passing candidates
  - balanced: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
  - adaptive: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
- hue-twist: chose `None`; no candidate passed the selection gate; keeping the old baseline
  - balanced: FAIL (mean✗, p95✓, over_white_p95✓, grey_p95✓, max✓)
  - adaptive: FAIL (mean✗, p95✓, over_white_p95✓, grey_p95✓, max✓)
- highlight-rolloff: chose `adaptive`; lowest selection mean among 2 passing candidates
  - balanced: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)
  - adaptive: pass (mean✓, p95✓, over_white_p95✓, grey_p95✓, max✓)

