import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import pandas as pd

#video source
source = '/Users/giuliadirocco/Desktop/Screen Recording 2025-09-04 at 15.24.52.mov'

#max number of trajectory point
maxTrail = 30 

min_area , max_area = 100, 1500

#distance between different organisms
dist_threshold = 40

blur_kernel = (11,11)

light_position = (320,0) #place the light source at top center

#create data storage
trails = {}
colors = {}
ojb_id = 0
trajectory_data = []

#plot setup
plt.ion()
fig, ax = plt.subplots()
ax.set_title("Euglena Trajectories")
#ax.set_xlim(0, 640)
#ax.set_ylim(480, 0)

#start video > i'm using my iPhone, connected to Mac through usb and wifi
#cap = cv2.VideoCapture(source)
cap = cv2.VideoCapture(1)

#id = 0 #object id
#tracks = {}

while True:
    ob, frame = cap.read() #grab next frame
    if not ob:
        break

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(frame_gray,blur_kernel, 0)

    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C ,cv2.THRESH_BINARY_INV, 15, 3)

    #_______detecting Euglena
    #look for contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centers = []
    for cont in contours:
        area = cv2.contourArea(cont)

        #filter contours found for size
        if min_area < area < max_area:
            (x, y, w, h) = cv2.boundingRect(cont)
            cc = (int(x+ w/2), int(y + h/2)) #center
            centers.append(cc)

            cv2.circle(frame, cc, 5, (0, 255, 0), -1)
            cv2.rectangle(frame, (x,y), (x + w, y + h), (0, 255, 255), 1)

    #tracking
    for cc in centers:
        found = False
        for tid, pps in trails.items():
            if np.linalg.norm(np.array(cc) - np.array(pps[-1])) < dist_threshold:
                pps.append(cc)
                found  = True
                break
        if not found:
            ojb_id += 1
            trails[ojb_id] = deque(maxlen = maxTrail)
            trails[ojb_id].append(cc)
            colors[ojb_id] = tuple(np.random.randint(0,255,3).tolist())
    
    #draw trajectories
    ax.clear()
    ax.set_title("Euglena trajectories")
    ax.set_xlim(0, frame.shape[1])
    ax.set_ylim(frame.shape[0], 0)
    for tid, pps in trails.items():
        if len(pps) > 1:
            xs, ys = zip(*pps)
            ax.plot(xs, ys, color=np.array(colors[tid])/ 255.0)

            start = np.array(pps[0])
            end = np.array(pps[-1])
            direct_to_target= np.linalg.norm(light_position - end) - np.linalg.norm(light_position - start) #direction to light
            trajectory_data.append({
                    "id": tid,
                    "start_x": start[0],
                    "start_y": start[1],
                    "end_x": end[0],
                    "end_y": end[1],
                    "towards_light": direct_to_target < 0
                    })
    plt.pause(0.001)

    resize_frame = cv2.resize(frame, (frame.shape[1]*2, frame.shape[0]*2))

    cv2.imshow("Microorganism Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()