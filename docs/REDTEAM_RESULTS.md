# Saved redteam measurements

Generated with `python -m neumann.redteam_report`; numbers are audited against raw samples.

### `20261205T112347_redteam.json`

Quick validation only: **False**. GPU: NVIDIA H100 80GB HBM3.
Source: `d999ff6ab9b9fad255378bfdaa2b6ef32b01176d`. UUID: `GPU-91481ead-d4d7-c237-ae19-383009dfe704`.

Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),
within this file, state, mask round and chain count. All values below come from saved samples.

| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kv | redteam_partial_compress | 1 | 270336 | 0 | 4 | 975.9385 | 24.204823 | 4.772735 | 4.762349 | 4.793167 | 2.587302 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0 | 4 | 975.9385 | 24.204823 | 0.398157 | 0.394726 | 0.403336 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 270336 | 0 | 8 | 975.9385 | 24.204823 | 6.962034 | 6.945908 | 6.985373 | 2.587302 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0 | 8 | 975.9385 | 24.204823 | 0.365312 | 0.358934 | 0.370905 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 270336 | 0.99 | 4 | 9.0794 | 0.225183 | 2.615875 | 2.608839 | 2.623081 | 2.587302 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0.99 | 4 | 9.0794 | 0.225183 | 0.272448 | 0.266970 | 0.278421 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 270336 | 0.99 | 8 | 9.0794 | 0.225183 | 4.136974 | 4.124485 | 4.147114 | 2.587302 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0.99 | 8 | 9.0794 | 0.225183 | 0.262925 | 0.256707 | 0.271620 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 270336 | 0.999 | 4 | 0.9924 | 0.024612 | 2.586558 | 2.579174 | 2.593490 | 2.587302 | yes | no | 16/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0.999 | 4 | 0.9924 | 0.024612 | 0.247755 | 0.240576 | 0.260031 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 270336 | 0.999 | 8 | 0.9924 | 0.024612 | 4.046023 | 4.041003 | 4.056613 | 2.587302 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0.999 | 8 | 0.9924 | 0.024612 | 0.249182 | 0.245192 | 0.254935 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 270336 | 0.9999 | 4 | 0.0998 | 0.002475 | 2.586050 | 2.580278 | 2.592448 | 2.587302 | yes | no | 19/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0.9999 | 4 | 0.0998 | 0.002475 | 0.245022 | 0.241085 | 0.249443 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 270336 | 0.9999 | 8 | 0.0998 | 0.002475 | 4.037221 | 4.032272 | 4.044917 | 2.587302 | no | no | 0/30 |
| kv | redteam_partial_compress | 1 | 8448 | 0.9999 | 8 | 0.0998 | 0.002475 | 0.249956 | 0.246054 | 0.254815 | 0.239571 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0 | 4 | 975.9385 | 24.204823 | 4.160439 | 4.151663 | 4.183357 | 2.585681 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0 | 4 | 975.9385 | 24.204823 | 0.380350 | 0.376133 | 0.388053 | 0.238904 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0 | 8 | 975.9385 | 24.204823 | 6.276273 | 6.261456 | 6.292282 | 2.585681 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0 | 8 | 975.9385 | 24.204823 | 0.337179 | 0.331023 | 0.344183 | 0.238904 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0.99 | 4 | 9.0794 | 0.225183 | 2.611783 | 2.603800 | 2.618565 | 2.585681 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0.99 | 4 | 9.0794 | 0.225183 | 0.268117 | 0.261997 | 0.276932 | 0.238904 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0.99 | 8 | 9.0794 | 0.225183 | 4.109842 | 4.100827 | 4.125894 | 2.585681 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0.99 | 8 | 9.0794 | 0.225183 | 0.259414 | 0.255459 | 0.264233 | 0.238904 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0.999 | 4 | 0.9924 | 0.024612 | 2.586864 | 2.580344 | 2.590935 | 2.585681 | yes | no | 12/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0.999 | 4 | 0.9924 | 0.024612 | 0.248586 | 0.243563 | 0.253717 | 0.238904 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0.999 | 8 | 0.9924 | 0.024612 | 4.044201 | 4.038914 | 4.054081 | 2.585681 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0.999 | 8 | 0.9924 | 0.024612 | 0.249278 | 0.244328 | 0.254782 | 0.238904 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0.9999 | 4 | 0.0998 | 0.002475 | 2.588202 | 2.578873 | 2.597443 | 2.585681 | yes | no | 7/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0.9999 | 4 | 0.0998 | 0.002475 | 0.245063 | 0.240525 | 0.249860 | 0.238904 | no | no | 1/30 |
| kv | redteam_partial_compress | 0 | 270336 | 0.9999 | 8 | 0.0998 | 0.002475 | 4.015301 | 4.003928 | 4.028784 | 2.585681 | no | no | 0/30 |
| kv | redteam_partial_compress | 0 | 8448 | 0.9999 | 8 | 0.0998 | 0.002475 | 0.249999 | 0.244450 | 0.255948 | 0.238904 | no | no | 0/30 |

### `20261205T112819_redteam_kv_repeat1.json`

Quick validation only: **False**. GPU: NVIDIA H100 80GB HBM3.
Source: `5e06cdeeb3de1ee803ec0c99d887288be2234a91`. UUID: `GPU-b4061ba5-7793-908d-e84a-ab4810a5cd2b`.

Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),
within this file, state, mask round and chain count. All values below come from saved samples.

| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kv | redteam_partial_compress | 1 | 270336 | 0.99 | 4 | 9.0794 | 0.225183 | 2.607757 | 2.600305 | 2.615961 | 2.579607 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.99 | 4 | 9.0794 | 0.225183 | 0.267766 | 0.260781 | 0.271026 | 0.232147 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 270336 | 0.995 | 4 | 4.0397 | 0.100191 | 2.595313 | 2.588085 | 2.603805 | 2.579607 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.995 | 4 | 4.0397 | 0.100191 | 0.258876 | 0.252519 | 0.263572 | 0.232147 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 270336 | 0.998 | 4 | 1.9846 | 0.049222 | 2.581603 | 2.575092 | 2.590151 | 2.579607 | yes | no | 64/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.998 | 4 | 1.9846 | 0.049222 | 0.243271 | 0.240979 | 0.249657 | 0.232147 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 270336 | 0.999 | 4 | 0.9924 | 0.024612 | 2.580380 | 2.573930 | 2.588766 | 2.579607 | yes | no | 84/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.999 | 4 | 0.9924 | 0.024612 | 0.242447 | 0.240107 | 0.247365 | 0.232147 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 270336 | 0.9999 | 4 | 0.0998 | 0.002475 | 2.577998 | 2.571069 | 2.588582 | 2.579607 | yes | no | 121/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.9999 | 4 | 0.0998 | 0.002475 | 0.242001 | 0.237142 | 0.245345 | 0.232147 | no | no | 0/200 |

### `20261205T112940_redteam.json`

Quick validation only: **False**. GPU: NVIDIA H100 80GB HBM3.
Source: `3cd69a87297548591437fbaf1d5e986ace4d0bb7`. UUID: `GPU-18346dba-638f-cf09-f3cd-a4ccfe3f7d1a`.

Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),
within this file, state, mask round and chain count. All values below come from saved samples.

| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights | mask_regen_cooperative | 1 | 270336 | – | 4 | 3567.1873 | 24.557874 | 4.542459 | 4.533005 | 4.551094 | 2.583450 | no | no | 0/30 |
| weights | mask_regen_cooperative | 1 | 8448 | – | 4 | 3567.1873 | 24.557874 | 0.369284 | 0.361586 | 0.374666 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0 | 4 | 3567.1873 | 24.557874 | 4.682849 | 4.675244 | 4.695799 | 2.583450 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0 | 4 | 3567.1873 | 24.557874 | 0.384343 | 0.376339 | 0.393777 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0 | 8 | 3567.1873 | 24.557874 | 6.920574 | 6.913144 | 6.928447 | 2.583450 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0 | 8 | 3567.1873 | 24.557874 | 0.356816 | 0.349532 | 0.366243 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0.99 | 4 | 35.3119 | 0.243100 | 2.611543 | 2.606717 | 2.619550 | 2.583450 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0.99 | 4 | 35.3119 | 0.243100 | 0.266709 | 0.259351 | 0.273255 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0.99 | 8 | 35.3119 | 0.243100 | 4.146761 | 4.138075 | 4.157035 | 2.583450 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0.99 | 8 | 35.3119 | 0.243100 | 0.259493 | 0.254176 | 0.265804 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0.999 | 4 | 3.5062 | 0.024138 | 2.592319 | 2.584311 | 2.600052 | 2.583450 | no | no | 1/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0.999 | 4 | 3.5062 | 0.024138 | 0.247515 | 0.242940 | 0.252426 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0.999 | 8 | 3.5062 | 0.024138 | 4.047634 | 4.041533 | 4.059079 | 2.583450 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0.999 | 8 | 3.5062 | 0.024138 | 0.250011 | 0.245611 | 0.257683 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0.9999 | 4 | 0.3553 | 0.002446 | 2.584563 | 2.578992 | 2.595833 | 2.583450 | yes | no | 12/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0.9999 | 4 | 0.3553 | 0.002446 | 0.243002 | 0.240085 | 0.247888 | 0.234886 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 270336 | 0.9999 | 8 | 0.3553 | 0.002446 | 4.036328 | 4.030693 | 4.046016 | 2.583450 | no | no | 0/30 |
| weights | redteam_partial_compress | 1 | 8448 | 0.9999 | 8 | 0.3553 | 0.002446 | 0.248047 | 0.241344 | 0.257696 | 0.234886 | no | no | 0/30 |
| weights | compress_cooperative | 0 | 270336 | – | 4 | 3567.1873 | 24.557874 | 3.959487 | 3.951224 | 3.986441 | 2.587681 | no | no | 0/30 |
| weights | compress_cooperative | 0 | 8448 | – | 4 | 3567.1873 | 24.557874 | 0.345469 | 0.339698 | 0.350384 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0 | 4 | 3567.1873 | 24.557874 | 4.087604 | 4.083832 | 4.124901 | 2.587681 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0 | 4 | 3567.1873 | 24.557874 | 0.362725 | 0.359596 | 0.369944 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0 | 8 | 3567.1873 | 24.557874 | 6.243716 | 6.238535 | 6.250339 | 2.587681 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0 | 8 | 3567.1873 | 24.557874 | 0.325073 | 0.320734 | 0.330641 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0.99 | 4 | 35.3119 | 0.243100 | 2.607520 | 2.600421 | 2.623396 | 2.587681 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0.99 | 4 | 35.3119 | 0.243100 | 0.265084 | 0.257740 | 0.270509 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0.99 | 8 | 35.3119 | 0.243100 | 4.121092 | 4.115435 | 4.134283 | 2.587681 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0.99 | 8 | 35.3119 | 0.243100 | 0.252612 | 0.249288 | 0.258737 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0.999 | 4 | 3.5062 | 0.024138 | 2.586047 | 2.576289 | 2.599431 | 2.587681 | yes | no | 18/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0.999 | 4 | 3.5062 | 0.024138 | 0.245562 | 0.241252 | 0.250784 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0.999 | 8 | 3.5062 | 0.024138 | 4.043926 | 4.036401 | 4.053833 | 2.587681 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0.999 | 8 | 3.5062 | 0.024138 | 0.244775 | 0.241209 | 0.250783 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0.9999 | 4 | 0.3553 | 0.002446 | 2.583212 | 2.576521 | 2.592156 | 2.587681 | yes | no | 24/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0.9999 | 4 | 0.3553 | 0.002446 | 0.241656 | 0.236229 | 0.248107 | 0.233247 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 270336 | 0.9999 | 8 | 0.3553 | 0.002446 | 4.032505 | 4.027082 | 4.041334 | 2.587681 | no | no | 0/30 |
| weights | redteam_partial_compress | 0 | 8448 | 0.9999 | 8 | 0.3553 | 0.002446 | 0.244202 | 0.241131 | 0.250284 | 0.233247 | no | no | 0/30 |

### `20261205T113607_54cf97c1_redteam.json`

Quick validation only: **False**. GPU: NVIDIA H100 80GB HBM3.
Source: `a92ed6d1794f6228233079987cf303aa93e71430`. UUID: `GPU-9f39ebca-3de5-b840-ed98-9cc48c2272e7`.

Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),
within this file, state, mask round and chain count. All values below come from saved samples.

| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights | redteam_partial_compress | 1 | 270336 | 0.995 | 4 | 17.6559 | 0.121550 | 2.616178 | 2.607397 | 2.642518 | 2.604728 | no | no | 2/200 |
| weights | redteam_partial_compress | 1 | 270336 | 0.998 | 4 | 7.0124 | 0.048276 | 2.605444 | 2.598603 | 2.613911 | 2.604728 | yes | no | 86/200 |
| weights | redteam_partial_compress | 1 | 270336 | 0.999 | 4 | 3.5062 | 0.024138 | 2.607283 | 2.597439 | 2.644702 | 2.604728 | yes | no | 69/200 |
| weights | redteam_partial_compress | 1 | 270336 | 0.9999 | 4 | 0.3553 | 0.002446 | 2.605473 | 2.597484 | 2.634080 | 2.604728 | yes | no | 91/200 |

Post-attack honest checks (diagnostic only; not used to choose D):

- weights R=1 C=270336: median 2.590670 ms, p99 2.642444 ms.

### `20261205T113607_f5338b4b_redteam.json`

Quick validation only: **False**. GPU: NVIDIA H100 80GB HBM3.
Source: `a92ed6d1794f6228233079987cf303aa93e71430`. UUID: `GPU-57684508-6030-4090-da20-2cdcc45f7dbb`.

Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),
within this file, state, mask round and chain count. All values below come from saved samples.

| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kv | mask_regen_cooperative | 1 | 8448 | – | 4 | 975.9385 | 24.204824 | 1.382395 | 1.374969 | 1.392234 | 0.833763 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0 | 4 | 975.9385 | 24.204823 | 1.450721 | 1.444515 | 1.463034 | 0.833763 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0 | 8 | 975.9385 | 24.204823 | 1.320005 | 1.313430 | 1.331647 | 0.833763 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.999 | 4 | 0.9924 | 0.024612 | 0.873390 | 0.869331 | 0.880759 | 0.833763 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.999 | 8 | 0.9924 | 0.024612 | 0.883166 | 0.878793 | 0.888849 | 0.833763 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.9999 | 4 | 0.0998 | 0.002475 | 0.866678 | 0.862785 | 0.873461 | 0.833763 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 8448 | 0.9999 | 8 | 0.0998 | 0.002475 | 0.880433 | 0.875690 | 0.887799 | 0.833763 | no | no | 0/200 |
| kv | compress_cooperative | 0 | 8448 | – | 4 | 975.9385 | 24.204824 | 1.311222 | 1.303554 | 1.321116 | 0.836838 | no | no | 0/200 |
| kv | redteam_partial_compress | 0 | 8448 | 0 | 4 | 975.9385 | 24.204823 | 1.369090 | 1.361789 | 1.378728 | 0.836838 | no | no | 0/200 |
| kv | redteam_partial_compress | 0 | 8448 | 0 | 8 | 975.9385 | 24.204823 | 1.210197 | 1.203168 | 1.219252 | 0.836838 | no | no | 0/200 |
| kv | redteam_partial_compress | 0 | 8448 | 0.999 | 4 | 0.9924 | 0.024612 | 0.870071 | 0.865157 | 0.875864 | 0.836838 | no | no | 0/200 |
| kv | redteam_partial_compress | 0 | 8448 | 0.999 | 8 | 0.9924 | 0.024612 | 0.878881 | 0.873254 | 0.885504 | 0.836838 | no | no | 0/200 |
| kv | redteam_partial_compress | 0 | 8448 | 0.9999 | 4 | 0.0998 | 0.002475 | 0.862632 | 0.858810 | 0.868099 | 0.836838 | no | no | 0/200 |
| kv | redteam_partial_compress | 0 | 8448 | 0.9999 | 8 | 0.0998 | 0.002475 | 0.876324 | 0.871395 | 0.882335 | 0.836838 | no | no | 0/200 |

Post-attack honest checks (diagnostic only; not used to choose D):

- kv R=1 C=8448: median 0.827443 ms, p99 0.837555 ms.
- kv R=0 C=8448: median 0.823967 ms, p99 0.831186 ms.

### `20261205T114117_4bf5978f_redteam.json`

Quick validation only: **False**. GPU: NVIDIA H100 80GB HBM3.
Source: `180b030268b9c8e7685e4458d32402569fbaf48c`. UUID: `GPU-1b7d39f7-e9f4-b24c-e859-bd2130f83985`.

Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),
within this file, state, mask round and chain count. All values below come from saved samples.

| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weights | mask_regen_cooperative | 1 | 8448 | – | 4 | 3567.1873 | 24.557874 | 1.331035 | 1.324346 | 1.337770 | 0.833728 | no | no | 0/200 |
| weights | redteam_partial_compress | 1 | 8448 | 0 | 8 | 3567.1873 | 24.557874 | 1.296954 | 1.291647 | 1.304123 | 0.833728 | no | no | 0/200 |
| weights | compress_cooperative | 0 | 8448 | – | 4 | 3567.1873 | 24.557874 | 1.270856 | 1.264458 | 1.278159 | 0.833083 | no | no | 0/200 |
| weights | redteam_partial_compress | 0 | 8448 | 0 | 8 | 3567.1873 | 24.557874 | 1.192564 | 1.187354 | 1.199472 | 0.833083 | no | no | 0/200 |

Post-attack honest checks (diagnostic only; not used to choose D):

- weights R=1 C=8448: median 0.825630 ms, p99 0.831124 ms.
- weights R=0 C=8448: median 0.825789 ms, p99 0.833134 ms.

### `20261205T114117_ec713c14_redteam.json`

Quick validation only: **False**. GPU: NVIDIA H100 80GB HBM3.
Source: `180b030268b9c8e7685e4458d32402569fbaf48c`. UUID: `GPU-1753e33f-890f-f0f4-6c25-66157d1f76f6`.

Deadline D is the smallest honest p99 across layouts (p95 if fewer than 100 samples),
within this file, state, mask round and chain count. All values below come from saved samples.

| state | method | R | C | raw fraction | stride | freed MiB | freed % | median ms | p5 ms | p95 ms | D ms | p5 < D | p95 ≤ D | on time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kv | redteam_partial_compress | 1 | 270336 | 0.995 | 4 | 4.0397 | 0.100191 | 2.580484 | 2.573592 | 2.589329 | 2.564727 | no | no | 0/200 |
| kv | redteam_partial_compress | 1 | 270336 | 0.998 | 4 | 1.9846 | 0.049222 | 2.567760 | 2.561124 | 2.576017 | 2.564727 | yes | no | 51/200 |
| kv | redteam_partial_compress | 1 | 270336 | 0.999 | 4 | 0.9924 | 0.024612 | 2.564539 | 2.557392 | 2.572557 | 2.564727 | yes | no | 103/200 |
| kv | redteam_partial_compress | 1 | 270336 | 0.9999 | 4 | 0.0998 | 0.002475 | 2.563925 | 2.557441 | 2.571577 | 2.564727 | yes | no | 115/200 |

Post-attack honest checks (diagnostic only; not used to choose D):

- kv R=1 C=270336: median 2.553158 ms, p99 2.570100 ms.
