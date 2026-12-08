# Third-Party Notices

SIGMA ISP Studio is licensed under the GNU General Public License v3.0 (GPL-3.0).
It builds upon and references the following open-source projects:

- **fpSup** (https://github.com/ijigen/fpSup) — Licensed under **GPL-3.0**.
  Used as the authoritative reference for the SIGMA ISP pixel chain (`jfit.c`, `jfit_host.c`), `.JFT` / `JFC1` binary format (`jft.py`), `CAM1` cache identity rules (`import.c`, `lvb.c`), and sensor/gamut colour models (`color.py`, `cinemadng.py`).

- **fpLSup** (https://github.com/kxms/fplsup) — Licensed under **GPL-3.0**.
  Used as the reference for SIGMA fp L firmware 3.02 ISP table addresses (`fpsup_isp_tables.c`), offline `.JFT` acceptance checks (`import_jft.py`), and native Contrast / TONE composition (`native_lut_contrast.h`, `native_standard_tone.h`).

## Disclaimer

This is an unofficial community tool and is not affiliated with, endorsed by, or supported by SIGMA Corporation.
No official SIGMA firmware binaries are distributed in this repository.
