# DC Motor Speed Control with PID and Automatic Gain Tuning

A Python simulation of a DC motor speed loop with a PID controller, a grid-search auto-tuner and a load capability analysis.

## Features

- DC motor model (electrical and mechanical equations), 1 ms forward Euler step, 5 s run
- PID with 0–24 V output limit, anti-windup (conditional integration) and derivative on measurement
- Grid search over 36 gain sets, ranked by a weighted score of seven performance terms
- Load sweep from 1 to 60 mN·m to find the maximum acceptable load

## How to run

```bash
pip install numpy matplotlib
python auto_tuner.py
```

## Test scenario

The motor starts from rest with a 2 rad/s setpoint. A 0.02 N·m load torque is applied at t = 2 s.

| Parameter | Value |
|---|---|
| Armature resistance, inductance | 1 Ω, 0.5 H |
| Inertia | 0.01 kg·m² |
| Viscous friction | 0.1 N·m·s/rad |
| Torque / back-EMF constant | 0.01 N·m/A, 0.01 V·s/rad |
| Supply limit | 24 V |

## Results

| Controller | Kp / Ki / Kd | Overshoot | Start-up settling | Recovery | Max load |
|---|---|---|---|---|---|
| Manual | 200 / 2000 / 1 | 0.44 % | 0.96 s | 0.347 s | 27 mN·m |
| Automatic | 150 / 500 / 2 | 0.00 % | 1.21 s | 0.353 s | 28 mN·m |
| Test candidate | 150 / 1000 / 1 | 0.17 % | 0.98 s | 0.353 s | 27 mN·m |

Rise time is 0.692 s for all three. Start-up settling is measured on the 0–2 s window, before the load is applied.

A load is acceptable when final speed is within 2 % of the setpoint, recovery takes at most 1 s and post-load voltage saturation is at most 20 %. These are project-defined limits.

## Key finding

The three controllers perform almost the same. The 24 V supply sets the rise time and caps the load at 39.8 mN·m, while the PID gains mainly affect overshoot and settling.

## Limitations and future work

- Idealised model: no sensor noise, delay or Coulomb friction
- No current limit (start-up current is about 22 A)
- Coarse grid, and the best Ki is on its lower edge
- Next steps: current limiting, derivative filter, finer tuning and hardware validation

## Author

Raj Amitbhai Patel, B.Tech Electronics and Communication Engineering
