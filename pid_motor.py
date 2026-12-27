
import numpy as np
import matplotlib.pyplot as plt

# 1. DC MOTOR PARAMETERS
Ra = 1.0
La = 0.5
J = 0.01
b = 0.1
Kt = 0.01
Kb = 0.01
load_torque = 0.0

# 2. PID PARAMETERS
Kp = 200
Ki = 2000
Kd = 1

# 3. SIMULATION SETTINGS
setpoint = 2.0       # Desired speed (rad/s)
voltage_limit = 24   # Maximum voltage
dt = 0.001           # Sampling time
duration = 5

time = np.arange(0, duration, dt)

# 4. INITIAL CONDITIONS
current = 0.0
speed = 0.0
integral = 0.0
previous_speed = 0.0

speed_data = []
voltage_data = []

# 5. PID CONTROL LOOP
for t in time:

    # Calculate error
    error = setpoint - speed

    # Derivative on measurement
    derivative = (speed - previous_speed) / dt

    # PID output
    output = (
        Kp * error
        + Ki * integral
        - Kd * derivative
    )

    # Voltage saturation
    voltage = np.clip(output, 0, voltage_limit)

    # Conditional integral anti-windup
    if (
        output == voltage
        or (voltage == voltage_limit and error < 0)
        or (voltage == 0 and error > 0)
    ):
        integral += error * dt

    # DC motor electrical equation
    di = (voltage - Ra * current - Kb * speed) / La

    # DC motor mechanical equation
   # Apply external load after 2 seconds
    load_torque = 0.06 if t >= 2.0 else 0.0

   # Motor speed equation with external load
    dw = (Kt * current - b * speed - load_torque) / J

    # Update motor states
    previous_speed = speed

    current += di * dt
    speed += dw * dt

    # Store results
    speed_data.append(speed)
    voltage_data.append(voltage)

speed_array = np.array(speed_data)

# Find disturbance starting index
disturbance_index = np.where(time >= 2.0)[0][0]

# Speed immediately before disturbance
speed_before = speed_array[disturbance_index - 1]

# Minimum speed after disturbance
speed_after = speed_array[disturbance_index:]
minimum_speed = np.min(speed_after)

# Calculate speed drop
speed_drop = speed_before - minimum_speed

# Percentage speed drop
percentage_drop = (speed_drop / setpoint) * 100

# Find recovery time using 2% tolerance
outside = np.where(
    np.abs(speed_after - setpoint) > 0.02 * setpoint
)[0]

if len(outside) > 0 and outside[-1] + 1 < len(speed_after):
    recovery_time = (
        time[disturbance_index + outside[-1] + 1] - 2.0
    )
else:
    recovery_time = float("nan")


# ==========================================
#  AUTOMATIC PID PERFORMANCE EVALUATION
# ==========================================

speed_array = np.array(speed_data)
voltage_array = np.array(voltage_data)

# Evaluation settings
disturbance_time = 2.0
tolerance = 0.02 * setpoint
recovery_limit = 1.0

# 1. Final speed (average over last 0.5 seconds)
window_samples = max(1, int(0.5 / dt))

final_window = speed_array[-window_samples:]
final_average_speed = np.mean(final_window)

final_error = abs(setpoint - final_average_speed)

# 2. Check whether target is reached
tracking_success = final_error <= tolerance

# 3. Check voltage saturation in final 0.5 seconds
final_voltage = voltage_array[-window_samples:]

saturation_ratio = np.mean(
    final_voltage >= voltage_limit - 1e-6
)

# 4. Calculate recovery time
disturbance_index = np.searchsorted(
    time, disturbance_time
)

within_band = (
    np.abs(speed_array - setpoint) <= tolerance
)

# Find the first point after disturbance
# that remains within tolerance until simulation ends
stable_from_here = np.logical_and.accumulate(
    within_band[::-1]
)[::-1]

recovery_candidates = np.where(
    stable_from_here[disturbance_index:]
)[0]

if len(recovery_candidates) > 0:
    recovery_time = (
        time[disturbance_index + recovery_candidates[0]]
        - disturbance_time
    )
else:
    recovery_time = None
if recovery_time is not None:
    print("Recovery Time:", recovery_time, "seconds")
else:
    print("Recovery Time: Not achieved")

# 5. Automatic classification
if not tracking_success and saturation_ratio >= 0.8:
    status = "SETPOINT UNREACHABLE - VOLTAGE SATURATION"

elif not tracking_success:
    status = "TARGET NOT REACHED - CHECK PID TUNING"

elif recovery_time is not None and recovery_time > recovery_limit:
    status = "SLOW RECOVERY"

elif recovery_time is not None:
    status = "SUCCESSFUL TRACKING"

else:
    status = "TARGET REACHED - RECOVERY NOT CONFIRMED"

# 6. Display evaluation
print("\n" + "=" * 42)
print("      AUTOMATIC PID EVALUATION")
print("=" * 42)

print("Setpoint:", setpoint, "rad/s")
print("Average Final Speed:", final_average_speed, "rad/s")
print("Final Average Error:", final_error, "rad/s")
print("Voltage Saturation:", round(saturation_ratio * 100, 2), "%")

if recovery_time is not None:
    print("Recovery Time:", round(recovery_time, 4), "seconds")
else:
    print("Recovery Time: Not achieved")

print("-" * 42)
print("CONTROLLER STATUS:", status)
print("=" * 42)

print("\nDISTURBANCE ANALYSIS")
print("--------------------")
print("Speed Before Load:", speed_before, "rad/s")
print("Minimum Speed:", minimum_speed, "rad/s")
print("Speed Drop:", speed_drop, "rad/s")
print("Percentage Drop:", percentage_drop, "%")
print("Recovery Time:", recovery_time, "seconds")
# 6. DISPLAY RESULTS
print("PID MOTOR SIMULATION")
print("--------------------")
print("Setpoint:", setpoint, "rad/s")
print("Final Speed:", speed, "rad/s")
print("Final Speed:", speed * 60 / (2 * np.pi), "RPM")
print("Final Error:", setpoint - speed, "rad/s")
print("Maximum Voltage:", max(voltage_data), "V")

# PERFORMANCE ANALYSIS

speed_array = np.array(speed_data)

# Rise time (10% to 90%)
t10 = time[np.where(speed_array >= 0.1 * setpoint)[0][0]]
t90 = time[np.where(speed_array >= 0.9 * setpoint)[0][0]]
rise_time = t90 - t10

# Percentage overshoot
overshoot = max(
    0,
    (np.max(speed_array) - setpoint) / setpoint * 100
)

# Settling time (2% tolerance)
outside = np.where(
    np.abs(speed_array - setpoint) > 0.02 * setpoint
)[0]

if len(outside) > 0 and outside[-1] + 1 < len(time):
    settling_time = time[outside[-1] + 1]
else:
    settling_time = float("nan") if len(outside) > 0 else 0

# Display
print("\nPERFORMANCE ANALYSIS")
print("--------------------")
print("Rise Time:", rise_time, "seconds")
print("Overshoot:", overshoot, "%")
print("Settling Time:", settling_time, "seconds")
print("Steady State Error:", abs(setpoint - speed_array[-1]), "rad/s")


# 7. PLOT MOTOR SPEED
plt.figure(figsize=(10, 5))

plt.plot(time, speed_data, label="Actual Speed")
plt.axhline(
    y=setpoint,
    linestyle="--",
    label="Desired Speed"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Angular Speed (rad/s)")
plt.title("DC Motor PID Speed Control")
plt.legend()
plt.grid(True)

# 8. PLOT CONTROL VOLTAGE
plt.figure(figsize=(10, 5))

plt.plot(time, voltage_data)

plt.xlabel("Time (seconds)")
plt.ylabel("Motor Voltage (V)")
plt.title("PID Controller Output Voltage")
plt.grid(True)

plt.show()

