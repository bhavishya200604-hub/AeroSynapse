<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="media/hero_still.webp">
  <img src="media/hero.webp" width="100%" alt="AeroSynapse. Smoke streams round a cylinder and rolls up into vortices">
</picture>

[![Tests](https://github.com/bhavishya200604-hub/AeroSynapse/actions/workflows/tests.yml/badge.svg)](https://github.com/bhavishya200604-hub/AeroSynapse/actions/workflows/tests.yml)

AeroSynapse is a desktop program for designing and analysing aircraft, engines and machines. It holds CAD, 3D flow, finite elements, combustion, optimisation and neural networks in one window. I write its solvers from the published equations and check them on exact solutions and measurements.

**This is the public showcase.** It holds results, films and a [small sample library](#try-the-sample) that you can run. The source of the full program is not in this repository.

[Watch the films](https://bhavishya200604-hub.github.io/#films) · [About me](https://github.com/bhavishya200604-hub) · [LinkedIn](https://www.linkedin.com/in/bhavishya-846a84383)

## What it computes

Every picture below is drawn from a computed result.

<table>
<tr>
<td width="50%" valign="top"><img src="media/fan.webp" width="100%" alt="Air particles drawn through a turning engine fan"><br><b>Fans and compressors</b><br>The fan of my ASF-120 engine at 5,380 turns a minute, solved in 3D.</td>
<td width="50%" valign="top"><img src="media/turbine.webp" width="100%" alt="Hot gas flowing between turbine blades, coloured by Mach number"><br><b>Turbines</b><br>Hot gas pushes a row of turbine blades. The colour is the Mach number the blade sees.</td>
</tr>
<tr>
<td valign="top"><img src="media/wake.webp" width="100%" alt="Tangled vortices under a hovering propeller"><br><b>Propellers</b><br>The vortices under a hovering drone propeller, solved in time.</td>
<td valign="top"><img src="media/flame.webp" width="100%" alt="A flame wrapping round a cold steel tube"><br><b>Fire</b><br>A methane flame meets a cold steel tube and goes out about 0.16 mm before it touches.</td>
</tr>
<tr>
<td valign="top"><img src="media/pump.webp" width="100%" alt="Liquid spun outwards by the wheel of a centrifugal pump"><br><b>Pumps</b><br>The wheel turns through the liquid. Pressure rises from blue to orange.</td>
<td valign="top"><img src="media/gearbox.webp" width="100%" alt="Two gears splashing through oil in a box"><br><b>Gears in oil</b><br>Two gears throw the oil about. The colour is the speed of the liquid.</td>
</tr>
</table>

## Checked against measurements and benchmarks

| Test | AeroSynapse | Reference | Source of the reference |
|---|---:|---:|---|
| Beat of the vortices behind a cylinder, Re 150 | 0.1849 | 0.1834 | Williamson's measurements |
| Length of the backflow behind a sudden widening, Re 100 | 4.42 diameters | 4.40 diameters | Measurement |
| Drag of a cylinder in a channel, Re 20 | 5.464 | 5.580 | DFG benchmark 2D-1 |
| NASA Rotor 67 fan, pressure ratio near its best point | 1.593 | 1.642 | NASA TP-2879 |
| NASA Rotor 67 fan, efficiency near its best point | 90.0 % | 93.0 % | NASA TP-2879 |

The fan shows a real gap: 3.0 % too little pressure ratio and 3.0 points too little efficiency. Nothing in the solver was adjusted to close it.

## A fast network with a referee

A trained network answers much faster than a solver, but it fails quietly on questions it has never seen. AeroSynapse puts a referee between them. When a question lies outside what the network has learned, the solver answers instead.

<picture>
  <source media="(max-width: 640px)" srcset="media/referee_small.webp">
  <img src="media/referee.webp" width="100%" alt="A question goes to the neural network, then to the referee. If it is inside what the network has learned, the answer goes into the design. If not, the solver answers.">
</picture>

## Try the sample

`aerosynapse_lite` is three small solvers written to be read. They need only NumPy, and the demo draws with Matplotlib.

```bash
git clone https://github.com/bhavishya200604-hub/AeroSynapse.git
```
```bash
cd AeroSynapse
```
```bash
pip install -e ".[demo]"
```
```bash
python demo.py
```

<img src="media/demo.webp" width="100%" alt="Left: pressure over a NACA 2412 aerofoil at 4 degrees. Right: the error of the heat solver falls with the square of the cell size.">

```python
from aerosynapse_lite import heat, nozzle, panel

panel.solve(panel.naca4("2412"), angle_deg=4).lift   # 0.737, without friction
heat.observed_order(peclet=10)                       # 2.000, theory says 2
nozzle.mach_number(4.2346, supersonic=True)          # 3.000, the tables say 3
```

| File | What it solves | What its tests compare it with |
|---|---|---|
| [`panel.py`](aerosynapse_lite/panel.py) | Ideal flow and lift of an aerofoil | Exact cylinder pressure, thin-aerofoil theory |
| [`heat.py`](aerosynapse_lite/heat.py) | Heat carried by a stream | The exact solution, and the rate at which the error falls |
| [`nozzle.py`](aerosynapse_lite/nozzle.py) | Mach number along a nozzle | Printed gas tables |

## Limits

AeroSynapse is a research and design tool. Its results are not certified for building or flying anything.

© 2026 Bhavishya. All rights reserved. You may read and run the sample; please ask before you reuse the code, pictures or films.
