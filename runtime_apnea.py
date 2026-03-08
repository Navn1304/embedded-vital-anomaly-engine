import time
import numpy as np
import tensorflow as tf
from collections import deque

HR_MEAN, HR_STD = 75.2, 8.4
RR_MEAN, RR_STD = 16.0, 3.0
SPO2_MEAN, SPO2_STD = 97.0, 1.5
MOV_MEAN, MOV_STD = 0.2, 0.1

interpreter = tf.lite.Interpreter(model_path="apnea_detector_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Runtime apnea detector started...")

WINDOW_SIZE = 30
buffer = deque(maxlen=WINDOW_SIZE)


THRESHOLD = 0.3
RESET_THRESHOLD = 0.2

suspect_count = 0
alarm_count = 0
normal_count = 0

state = "NORMAL"

def simulate_sample(t):
    """
    0-60s   : normal
    60-80s  : apnea
    80-140s : recovery
    """
    if t < 60:
        hr = np.random.normal(75, 2.0)
        rr = np.random.normal(16, 1.0)
        spo2 = np.random.normal(97, 0.5)
        mov = np.random.choice([0, 1], p=[0.85, 0.15])
    elif t < 80:
        hr = np.random.normal(78, 2.0)
        rr = np.random.normal(8, 1.0)      
        spo2 = np.random.normal(93, 0.8)    
        mov = 0
    else:
        hr = np.random.normal(75, 2.0)
        rr = np.random.normal(15, 1.0)
        spo2 = np.random.normal(96.5, 0.6)
        mov = np.random.choice([0, 1], p=[0.85, 0.15])

    return [hr, rr, spo2, mov]

def normalize_window(win):
    win = np.array(win, dtype=np.float32)
    win[:, 0] = (win[:, 0] - HR_MEAN) / HR_STD
    win[:, 1] = (win[:, 1] - RR_MEAN) / RR_STD
    win[:, 2] = (win[:, 2] - SPO2_MEAN) / SPO2_STD
    win[:, 3] = (win[:, 3] - MOV_MEAN) / MOV_STD
    return np.expand_dims(win, axis=0)


t = 0

while True:
    sample = simulate_sample(t)
    buffer.append(sample)

    prob = None

    if len(buffer) == WINDOW_SIZE:
        window = normalize_window(list(buffer))

        interpreter.set_tensor(input_details[0]['index'], window)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        prob = float(output[0][0])

        if prob > THRESHOLD:
            suspect_count += 1
            normal_count = 0
        elif prob < RESET_THRESHOLD:
            normal_count += 1
            suspect_count = 0
            alarm_count = 0
        else:
            normal_count = 0

        if suspect_count >= 3 and state == "NORMAL":
            state = "SUSPECT"

        if suspect_count >= 5:
            state = "ALARM"
            alarm_count += 1

        if normal_count >= 5:
            state = "NORMAL"

    if prob is not None:
        print(f"t={t:4d}s | HR={sample[0]:.1f} RR={sample[1]:.1f} SpO2={sample[2]:.1f} | P(apnea)={prob:.3f} | STATE={state}")
    else:
        print(f"t={t:4d}s | Warming up buffer...")

    t += 1
    time.sleep(1)