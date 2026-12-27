
import numpy as np
import matplotlib.pyplot as plt
# ==========================================
# 1. DC MOTOR PARAMETERS
# ==========================================

Ra = 1.0
La = 0.5
J = 0.01
b = 0.1
Kt = 0.01
Kb = 0.01


# ==========================================
# 2. SIMULATION SETTINGS
# ==========================================

setpoint = 2.0
voltage_limit = 24
dt = 0.001
duration = 5

disturbance_time = 2.0
load_torque_value = 0.02

time = np.arange(0, duration, dt)

print("AUTO PID TUNER")
print("------------------------------")
print("Setpoint:", setpoint, "rad/s")
print("Simulation duration:", duration, "seconds")


# ==========================================
# 3. MOTOR SIMULATION FUNCTION
# ==========================================

def simulate_motor(Kp, Ki, Kd):

    current = 0.0
    speed = 0.0
    integral = 0.0
    previous_speed = 0.0

    speed_data = []
    voltage_data = []

    for t in time:

        error = setpoint - speed

        derivative = (speed - previous_speed) / dt

        output = (
            Kp * error
            + Ki * integral
            - Kd * derivative
        )

        voltage = np.clip(output, 0, voltage_limit)

        # Anti-windup
        if (
            output == voltage
            or (voltage == voltage_limit and error < 0)
            or (voltage == 0 and error > 0)
        ):
            integral += error * dt

        # External load disturbance
        load_torque = (
            load_torque_value
            if t >= disturbance_time
            else 0.0
        )

        # DC motor equations
        di = (
            voltage - Ra * current - Kb * speed
        ) / La

        dw = (
            Kt * current - b * speed - load_torque
        ) / J

        previous_speed = speed

        current += di * dt
        speed += dw * dt

        speed_data.append(speed)
        voltage_data.append(voltage)

    return np.array(speed_data), np.array(voltage_data)


# ==========================================
# 4. NORMAL PERFORMANCE EVALUATION
# ==========================================


def evaluate_performance(speed_data):

    # Analyse startup response only (0 to disturbance_time)
    step_indices = np.where(time < disturbance_time)[0]

    step_speed = speed_data[step_indices]
    step_time = time[step_indices]

    # Rise time (10% to 90%)
    target_10 = 0.1 * setpoint
    target_90 = 0.9 * setpoint

    indices_10 = np.where(step_speed >= target_10)[0]
    indices_90 = np.where(step_speed >= target_90)[0]

    if len(indices_10) > 0 and len(indices_90) > 0:
        rise_time = (
            step_time[indices_90[0]] -
            step_time[indices_10[0]]
        )
    else:
        rise_time = float("inf")

    # Overshoot during startup only
    overshoot = max(
        0,
        (np.max(step_speed) - setpoint) / setpoint * 100
    )

    # Settling time during startup only (2% band)
    tolerance = 0.02 * setpoint

    outside = np.where(
        np.abs(step_speed - setpoint) > tolerance
    )[0]

    if len(outside) == 0:
        settling_time = 0.0

    elif outside[-1] < len(step_time) - 1:
        settling_time = step_time[outside[-1] + 1]

    else:
        settling_time = float("inf")

    # Final average speed of complete simulation
    final_speed = np.mean(speed_data[-500:])

    steady_state_error = abs(setpoint - final_speed)

    return (
        rise_time,
        overshoot,
        settling_time,
        steady_state_error
    )


# ==========================================
# 5. DISTURBANCE PERFORMANCE EVALUATION
# ==========================================

def evaluate_disturbance(speed_data, voltage_data):

    disturbance_index = np.searchsorted(
        time, disturbance_time
    )

    # Speed before disturbance
    speed_before = speed_data[disturbance_index - 1]

    # Minimum speed after disturbance
    post_disturbance = speed_data[disturbance_index:]

    minimum_speed = np.min(post_disturbance)

    speed_drop = speed_before - minimum_speed

    speed_drop_percent = (
        speed_drop / speed_before
    ) * 100

    # Recovery time
    tolerance = 0.02 * setpoint

    within_band = (
        np.abs(speed_data - setpoint) <= tolerance
    )

    stable_from_here = np.logical_and.accumulate(
        within_band[::-1]
    )[::-1]

    recovery_candidates = np.where(
        stable_from_here[disturbance_index:]
    )[0]

    if len(recovery_candidates) > 0:

        recovery_time = (
            time[
                disturbance_index + recovery_candidates[0]
            ] - disturbance_time
        )

    else:

        recovery_time = None

    # Final speed
    final_speed = np.mean(speed_data[-500:])

    # Voltage saturation after disturbance
    post_disturbance_voltage = (
        voltage_data[disturbance_index:]
    )

    saturation = np.mean(
        post_disturbance_voltage >= voltage_limit - 1e-6
    ) * 100

    return (
        speed_before,
        minimum_speed,
        speed_drop_percent,
        recovery_time,
        final_speed,
        saturation
    )


# ==========================================
# 6. MANUAL PID TEST
# ==========================================

manual_Kp = 200
manual_Ki = 2000
manual_Kd = 1

manual_speed, manual_voltage = simulate_motor(
    manual_Kp,
    manual_Ki,
    manual_Kd
)

rise, over, settling, error = evaluate_performance(
    manual_speed
)

print("\nMANUAL PID TEST RESULTS")
print("------------------------------")

print("Kp:", manual_Kp)
print("Ki:", manual_Ki)
print("Kd:", manual_Kd)

print("Rise Time:", round(rise, 4), "seconds")
print("Overshoot:", round(over, 4), "%")
print("Settling Time:", round(settling, 4), "seconds")
print("Steady State Error:", round(error, 6), "rad/s")


# ==========================================
# 7. AUTOMATIC PID GRID SEARCH
# ==========================================

Kp_values = [100, 150, 200]

Ki_values = [500, 1000, 1500, 2000]

Kd_values = [0.5, 1, 2]

best_score = float("inf")
best_gains = None

print("\nSTARTING AUTOMATIC PID TUNING")
print("--------------------------------")

for kp in Kp_values:

    for ki in Ki_values:

        for kd in Kd_values:

            speed, voltage = simulate_motor(kp, ki, kd)

            rise, over, settling, error = (
                evaluate_performance(speed)
            )

            disturbance = evaluate_disturbance(
                speed, voltage
            )

            speed_drop = disturbance[2]
            recovery_time = disturbance[3]
            saturation = disturbance[5]

            # Reject invalid responses
            if not np.all(np.isfinite(speed)):
                continue

            if not np.all(np.isfinite(voltage)):
                continue

            if (
                not np.isfinite(rise)
                or not np.isfinite(settling)
            ):
                continue

            # Penalize failure to recover
            if recovery_time is None:
                recovery_time = duration

            # Combined performance score
            full = np.where(np.abs(speed - setpoint) > 0.02 * setpoint)[0]
            full_settling = time[full[-1] + 1]

            score = (
                0.10 * (rise / duration)
                + 0.20 * (full_settling / duration)
                + 0.10 * (max(0, (np.max(speed) - setpoint) / setpoint * 100) / 5.0)
                + 0.10 * (error / (0.02 * setpoint))
                + 0.30 * (recovery_time / 1.0)
                + 0.10 * (speed_drop / 10.0)
                + 0.10 * (saturation / 100.0)
            )

            print(
                f"Kp={kp}, Ki={ki}, Kd={kd} | "
                f"Score={score:.4f}"
            )

            if score < best_score:

                best_score = score
                best_gains = (kp, ki, kd)


# ==========================================
# 8. BEST PID RESULT
# ==========================================

print("\n================================")
print("       OPTIMAL PID RESULT")
print("================================")

if best_gains is not None:

    print("Best Kp:", best_gains[0])
    print("Best Ki:", best_gains[1])
    print("Best Kd:", best_gains[2])

    print("Best Score:", round(best_score, 6))

else:

    print("No valid PID combination found.")


# ==========================================
# 9. BEST PID PERFORMANCE
# ==========================================

if best_gains is not None:

    kp, ki, kd = best_gains

    best_speed, best_voltage = simulate_motor(
        kp, ki, kd
    )

    rise, over, settling, error = (
        evaluate_performance(best_speed)
    )

    print("\nBEST PID PERFORMANCE")
    print("------------------------------")

    print("Kp:", kp)
    print("Ki:", ki)
    print("Kd:", kd)

    print("Rise Time:", round(rise, 4), "seconds")
    print("Overshoot:", round(over, 4), "%")
    print("Settling Time:", round(settling, 4), "seconds")
    print("Steady State Error:", round(error, 6), "rad/s")


# ==========================================
# 10. BEST PID DISTURBANCE PERFORMANCE
# ==========================================

if best_gains is not None:

    results = evaluate_disturbance(
        best_speed,
        best_voltage
    )

    print("\nDISTURBANCE PERFORMANCE")
    print("--------------------------------")

    print(
        "Speed Before Load:",
        round(results[0], 5), "rad/s"
    )

    print(
        "Minimum Speed:",
        round(results[1], 5), "rad/s"
    )

    print(
        "Speed Drop:",
        round(results[2], 3), "%"
    )

    if results[3] is not None:

        print(
            "Recovery Time:",
            round(results[3], 4), "seconds"
        )

    else:

        print("Recovery Time: Not achieved")

    print(
        "Final Speed:",
        round(results[4], 5), "rad/s"
    )

    print(
        "Voltage Saturation:",
        round(results[5], 2), "%"
    )
# ==========================================
# 12. LOAD ROBUSTNESS TESTING
# ==========================================

if best_gains is not None:

    print("\n========================================")
    print("       LOAD ROBUSTNESS TEST")
    print("========================================")

    kp, ki, kd = best_gains

    load_values = [
        0.01, 0.02, 0.03,
        0.04, 0.05, 0.06
    ]

    original_load = load_torque_value

    for load in load_values:

        load_torque_value = load

        speed, voltage = simulate_motor(
            kp, ki, kd
        )

        results = evaluate_disturbance(
            speed, voltage
        )

        print("\nLoad Torque:", load, "Nm")
        print("Speed Before Load:",
              round(results[0], 4), "rad/s")

        print("Minimum Speed:",
              round(results[1], 4), "rad/s")

        print("Speed Drop:",
              round(results[2], 2), "%")

        if results[3] is not None:
            print("Recovery Time:",
                  round(results[3], 3), "seconds")
        else:
            print("Recovery Time: Not Achieved")

        print("Final Speed:",
              round(results[4], 4), "rad/s")

        print("Voltage Saturation:",
              round(results[5], 2), "%")

    load_torque_value = original_load


# ==========================================
# 13. LOAD ROBUSTNESS GRAPH
# ==========================================

if best_gains is not None:

    kp, ki, kd = best_gains

    load_values = [
        0.01, 0.02, 0.03,
        0.04, 0.05, 0.06
    ]

    final_speeds = []

    original_load = load_torque_value

    for load in load_values:

        load_torque_value = load

        speed, voltage = simulate_motor(kp, ki, kd)

        results = evaluate_disturbance(speed, voltage)

        final_speeds.append(results[4])

    load_torque_value = original_load

    plt.figure(figsize=(9, 5))

    plt.plot(
        load_values,
        final_speeds,
        marker="o",
        label="Final Motor Speed"
    )

    plt.axhline(
        setpoint,
        linestyle="--",
        label="Target Speed"
    )

    plt.xlabel("Load Torque (Nm)")
    plt.ylabel("Final Speed (rad/s)")
    plt.title("PID Controller Load Robustness")

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

# ==========================================
# 14. IMPROVED AUTOMATIC LOAD DETECTION
# ==========================================

if best_gains is not None:

    print("\n========================================")
    print("    ENGINEERING LOAD CAPABILITY TEST")
    print("========================================")

    kp, ki, kd = best_gains

    load = 0.001
    load_step = 0.001
    maximum_acceptable_load = 0.0

    original_load = load_torque_value

    MAX_RECOVERY_TIME = 1.0
    MAX_SATURATION = 20.0
    MAX_SPEED_ERROR = 0.02 * setpoint

    while load <= 0.060:

        load_torque_value = load

        speed, voltage = simulate_motor(kp, ki, kd)

        results = evaluate_disturbance(speed, voltage)

        recovery_time = results[3]
        final_speed = results[4]
        saturation = results[5]

        speed_error = abs(setpoint - final_speed)

        speed_ok = speed_error <= MAX_SPEED_ERROR

        recovery_ok = (
            recovery_time is not None
            and recovery_time <= MAX_RECOVERY_TIME
        )

        saturation_ok = saturation <= MAX_SATURATION

        passed = speed_ok and recovery_ok and saturation_ok

        print(f"\nLoad Torque: {load:.3f} Nm")
        print(f"Final Speed: {final_speed:.4f} rad/s")
        print(f"Speed Error: {speed_error:.5f} rad/s")
        print(f"Recovery Time: {recovery_time}")
        print(f"Voltage Saturation: {saturation:.2f}%")

        print("Speed Criterion:", "PASS" if speed_ok else "FAIL")
        print("Recovery Criterion:", "PASS" if recovery_ok else "FAIL")
        print("Voltage Criterion:", "PASS" if saturation_ok else "FAIL")

        print("OVERALL:", "PASS" if passed else "FAIL")

        if passed:
            maximum_acceptable_load = load
            load += load_step
        else:
            break

    load_torque_value = original_load

    print("\n========================================")
    print("       FINAL LOAD CAPABILITY")
    print("========================================")

    print(
        "Maximum Acceptable Load:",
        round(maximum_acceptable_load, 3),
        "Nm"
    )

    if load <= 0.060:
        print("First Failed Load:", round(load, 3), "Nm")
    else:
        print("Search limit reached.")

    print("========================================")


# ==========================================
# SECTION 15: PID CONTROLLER COMPARISON
# ==========================================

controllers = {
    "Manual PID": (manual_Kp, manual_Ki, manual_Kd),
    "Automatic PID": best_gains,
    "Test Candidate": (150, 1000, 1)
}

print("\n==========================================")
print("       PID CONTROLLER COMPARISON")
print("==========================================")

for name, gains in controllers.items():

    kp, ki, kd = gains

    speed, voltage = simulate_motor(kp, ki, kd)

    performance = evaluate_performance(speed)
    disturbance = evaluate_disturbance(speed, voltage)

    print(f"\n{name}")
    print("------------------------------------------")
    print(f"Kp: {kp}, Ki: {ki}, Kd: {kd}")
    print(f"Rise Time: {performance[0]:.3f} seconds")
    print(f"Overshoot: {performance[1]:.4f} %")
    print(f"Settling Time: {performance[2]:.3f} seconds")

    recovery = disturbance[3]

    if recovery is not None:
        print(f"Recovery Time: {recovery:.3f} seconds")
    else:
        print("Recovery Time: Not achieved")

    print(f"Voltage Saturation: {disturbance[5]:.2f} %")

print("\n==========================================")

# ==========================================
# SECTION 16: COMPARE MAXIMUM ACCEPTABLE LOAD
# ==========================================

def find_max_acceptable_load(kp, ki, kd):

    global load_torque_value

    original_load = load_torque_value
    maximum_load = 0.0
    first_failed_load = None

    try:
        for load in np.arange(0.001, 0.061, 0.001):

            load_torque_value = load

            speed, voltage = simulate_motor(kp, ki, kd)

            disturbance = evaluate_disturbance(speed, voltage)

            recovery_time = disturbance[3]
            final_speed = disturbance[4]
            saturation = disturbance[5]

            speed_error = abs(setpoint - final_speed)

            passed = (
                speed_error <= 0.02 * setpoint
                and recovery_time is not None
                and recovery_time <= 1.0
                and saturation <= 20.0
            )

            if passed:
                maximum_load = load
            else:
                first_failed_load = load
                break

    finally:
        load_torque_value = original_load

    return maximum_load, first_failed_load


print("\n==========================================")
print("      PID LOAD CAPABILITY COMPARISON")
print("==========================================")

load_results = {}

for name, gains in controllers.items():

    kp, ki, kd = gains

    maximum_load, failed_load = find_max_acceptable_load(
        kp, ki, kd
    )

    load_results[name] = maximum_load

    print(f"\n{name}")
    print(f"Maximum Acceptable Load: {maximum_load:.3f} Nm")
    print(f"First Failed Load: {failed_load} Nm")

print("\n==========================================")
print("          LOAD CAPABILITY RANKING")
print("==========================================")

ranking = sorted(
    load_results.items(),
    key=lambda item: item[1],
    reverse=True
)

for rank, (name, load) in enumerate(ranking, start=1):
    print(f"{rank}. {name}: {load:.3f} Nm")

print("\n==========================================")

# ==========================================
# SECTION 17: LOAD CAPABILITY BAR GRAPH
# ==========================================

names = list(load_results.keys())
loads = list(load_results.values())

plt.figure(figsize=(9, 5))

plt.bar(names, loads)

plt.title("Maximum Acceptable Load Comparison")
plt.xlabel("PID Controller")
plt.ylabel("Maximum Acceptable Load (Nm)")

plt.grid(axis="y", linestyle="--", alpha=0.5)

for i, value in enumerate(loads):
    plt.text(i, value, f"{value:.3f} Nm",
             ha="center", va="bottom")

plt.tight_layout()



# ==========================================
# 11. PID PERFORMANCE GRAPHS
# ==========================================

if best_gains is not None:

    # SPEED RESPONSE GRAPH
    plt.figure(figsize=(10, 5))

    plt.plot(
        time,
        manual_speed,
        label="Manual PID (200, 2000, 1)"
    )

    plt.plot(
        time,
        best_speed,
        label=f"Automatic PID {best_gains}"
    )

    plt.axhline(
        setpoint,
        linestyle="--",
        label="Setpoint"
    )

    plt.axvline(
        disturbance_time,
        linestyle=":",
        label="Load Applied"
    )

    plt.title("DC Motor Speed Response")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Speed (rad/s)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()


    # VOLTAGE RESPONSE GRAPH
    plt.figure(figsize=(10, 5))

    plt.plot(
        time,
        manual_voltage,
        label="Manual PID Voltage"
    )

    plt.plot(
        time,
        best_voltage,
        label="Automatic PID Voltage"
    )

    plt.axhline(
        voltage_limit,
        linestyle="--",
        label="Voltage Limit (24V)"
    )

    plt.axvline(
        disturbance_time,
        linestyle=":",
        label="Load Applied"
    )

    plt.title("DC Motor Control Voltage")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Voltage (V)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()
