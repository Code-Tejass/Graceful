# Graceful: A Solar-Aware Adaptive System

Code for the M.S. thesis *Graceful: A Solar-Aware Adaptive System*, Tejas D. Shinde,
University of Georgia, 2026 (major professor: Lakshmish Ramaswamy).

A solar-powered edge node has to choose between accuracy and uptime. A large
network drains the battery and forces the node to sleep; a small one wastes
harvested energy. **Graceful** picks, every hour, one of six sub-networks of a
single [CompOFA](https://openreview.net/forum?id=IgIk8RRT-Z) supernet (or sleeps),
using the battery charge, the remaining daylight, the current irradiance and a
24-hour forecast.

## Results

Across twelve panel and battery configurations, tuned on 2016–2020 and tested on
2021–2025 irradiance for Athens, Georgia, Graceful stays within 0.55–1.14 accuracy
points of always running the largest model while cutting its downtime by about
5% to 40%. The benefit narrows as energy becomes scarce.

Best-provisioned configuration (0.5 m² panel, 100 Wh battery):

| Policy | Top-1 accuracy (%) | Downtime (% of hours) |
|---|---|---|
| Always smallest | 73.48 | 5.4 |
| Always middle | 76.87 | 8.6 |
| Always largest | 77.88 | 14.4 |
| **Graceful** | **77.17** | **8.6** |

## How Graceful chooses

1. **Score** the energy situation from 0 to 1: a weighted sum of usable battery
   charge, daylight left, current irradiance and forecast supply against demand.
2. **Smooth** the score with an exponential moving average.
3. **Map** it to one of six models, or sleep if it is below 0.10.
4. **Constrain** the choice: limit sudden drops in accuracy, cap it overnight to
   what lasts until sunrise, and never let the battery fall below 20%.

The weights and the smoothing factor are tuned separately for each panel and
battery configuration.

## Layout

| Folder | Contents |
|---|---|
| `solar/` | Policies, hourly simulator, tuning, evaluation, ablation, irradiance download |
| `jetson/` | Energy and memory profiling of the six sub-networks on Jetson Orin |
| `figures/` | Scripts for the thesis figures |
| `data/` | NASA POWER irradiance (Athens, 2016–2025) and the Jetson measurements |
| `results/` | Tuned weights and test results |
| `ofa/` | CompOFA / Once-For-All network code and the pretrained elastic checkpoint |

## Reproducing the results

Python 3.9 or newer.

```bash
pip install -r requirements.txt
python3 solar/evaluate.py          # Tables 5.2 and 5.3, seconds to minutes
python3 solar/ablation.py          # Table 5.5
python3 figures/weather_windows.py # Table 5.4 and Figures 5.3-5.6
```

The other figures:

```bash
python3 figures/search_space.py      # Figure 3.1
python3 figures/energy_tradeoff.py   # Figures 3.2 and 3.3
python3 figures/flowchart.py         # Figure 4.1
python3 figures/accuracy_downtime.py # Figures 5.1 and 5.2
```

To tune the weights again from scratch (this takes several hours):

```bash
python3 solar/tune.py
```

## Profiling the models on a Jetson

Needs a Jetson Orin, the ImageNet dataset, PyTorch and torchvision.

```bash
PYTHONPATH=. python3 jetson/measure_energy.py -n ofa/checkpoints/model_best_compofa_simple_elastic.pth.tar --imagenet_path <IMAGENET>
```

```bash
PYTHONPATH=. python3 jetson/measure_memory.py -n ofa/checkpoints/model_best_compofa_simple_elastic.pth.tar
```

The raw runs from two Jetson Orin modules are in `data/jetson_runs_*.csv`, and
`data/model_power_table.csv` holds their averages.

## Scope

The results come from simulation, not from a deployed node. The forecast is the
recorded irradiance with Gaussian noise (σ = 0.20), and the workload is fixed at
100,000 images per hour.

## Credits

The supernet code and checkpoint come from
[CompOFA](https://openreview.net/forum?id=IgIk8RRT-Z), which builds on
[Once-For-All](https://github.com/mit-han-lab/once-for-all). Irradiance data is from
[NASA POWER](https://power.larc.nasa.gov/).

```bibtex
@inproceedings{compofa-iclr21,
  author = {Manas Sahni and Shreya Varshini and Alind Khare and Alexey Tumanov},
  title = {{C}omp{OFA}: Compound Once-For-All Networks for Faster Multi-Platform Deployment},
  booktitle = {Proc. of the 9th International Conference on Learning Representations},
  series = {ICLR '21},
  year = {2021},
  url = {https://openreview.net/forum?id=IgIk8RRT-Z}
}
```
