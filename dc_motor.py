import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# DC Motor Parameters
Ra = 1.0       # Armature resistance (ohm)
La = 0.5       # Armature inductance (H)
J = 0.01       # Moment of inertia
b = 0.1        # Friction coefficient
Kt = 0.01      # Torque constant
Kb = 0.01      # Back EMF constant

# Transfer Function
# G(s) = Speed(s) / Voltage(s)

num = [Kt]

den = [
    La * J,
    La * b + Ra * J,
    Ra * b + Kt * Kb
]

motor = signal.TransferFunction(num, den)

print("DC Motor Transfer Function:")
print(motor)

# Apply 12V step input
time = np.linspace(0, 5, 1000)
voltage = 12

t, speed, _ = signal.lsim(
    motor,
    U=np.ones_like(time) * voltage,
    T=time
)

# Plot motor response
plt.plot(t, speed)
plt.xlabel("Time (seconds)")
plt.ylabel("Angular Speed (rad/s)")
plt.title("DC Motor Speed Response")
plt.grid(True)

# Motor Dynamic Analysis

poles = np.roots(den)

print("\nMotor Dynamic Analysis")
print("----------------------")

print("Motor Poles:", poles)

time_constants = -1 / np.real(poles)

print("Time Constants:", time_constants)

print("Dominant Time Constant:",
      max(time_constants), "seconds")

# Display graph last



# Calculate theoretical steady-state speed

steady_speed = (Kt * voltage) / (Ra * b + Kt * Kb)

print("\nMotor Analysis")
print("----------------------")
print("Input Voltage:", voltage, "V")
print("Steady State Speed:", steady_speed, "rad/s")
print("Steady State Speed:", steady_speed * 60 / (2 * np.pi), "RPM")
print("Simulated Final Speed:", speed[-1], "rad/s")


