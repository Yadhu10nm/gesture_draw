import cv2 as cv
import mediapipe.python.solutions.hands as mpHands
import mediapipe.python.solutions.drawing_utils as drawing
import numpy as np
import math

hand = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

cam = cv.VideoCapture(0)
canvas = None

prev_x , prev_y = 0 , 0

cv.namedWindow("Canvas",cv.WINDOW_NORMAL)

color = (0,0,255)

while True:
    succes,frame=cam.read()

    if not succes:
        print("the video is not captured")
    frame=cv.flip(frame,1)


    frame_rgb = cv.cvtColor(frame,cv.COLOR_BGR2RGB,cv.FILLED)

    if canvas is None:
        canvas = np.zeros_like(frame)

    handdetected = hand.process(frame_rgb)


    if handdetected.multi_hand_landmarks:
        for handlmk in handdetected.multi_hand_landmarks:
            print(handlmk)

            drawing.draw_landmarks(
                image=frame,
                landmark_list=handlmk,
                connections=mpHands.HAND_CONNECTIONS
            )
            h,w,_=frame.shape

            cv.rectangle(frame, (800, 10), (850, 50), (255, 0, 255), -1)
            cv.rectangle(frame, (700, 10), (750, 50), (0, 165, 255), -1)
            # cv.rectangle(frame, (600, 10), (650, 50), 	(255, 255, 255), -1)
            cv.rectangle(frame, (500, 10), (550, 50), 	(255, 0, 255), -1)
            cv.rectangle(frame, (400, 10), (450, 50), 	(255, 255, 0), -1)
            cv.rectangle(frame, (300, 10), (350, 50), 	(0, 255, 255), -1)
            cv.rectangle(frame, (200, 10), (250, 50), 	(0, 0, 255), -1)
            cv.rectangle(frame, (100, 10), (150, 50), (0, 255, 0), -1)
            cv.rectangle(frame, (1, 10), (50, 50), 	(255, 0, 0), -1)

            index_tip = handlmk.landmark[8]
            thumb_tip=handlmk.landmark[4]
            small_tip=handlmk.landmark[20]

            cx , cy = int(index_tip.x*w) , int(index_tip.y*h)
            ca, cb = int(thumb_tip.x * w), int(thumb_tip.y * h)
            cc , cd = int(small_tip.x * w), int(small_tip.y * h)

            cv.circle(frame, (cx, cy), 10, (0 , 0 , 255), 5)
            cv.circle(frame, (ca, cb), 10, (255, 105, 0), 5)
            cv.circle(frame, (cc, cd), 10, (255, 105, 0), 5)


            if prev_x!=0 and prev_y!=0:
                distance1 = math.hypot(ca - cx, cb - cy)
                distance2 = math.hypot(cc - ca, cd - cb)
                if distance2 <=50:
                    canvas = np.zeros_like(frame)
                if distance1 <= 50:
                    cv.line(canvas, (prev_x, prev_y), (cx, cy), (0,0,0) , 1)
                else:
                    colors = [
                        (255, 0, 0),
                        (0, 255, 0),
                        (0, 0, 255),
                        (0, 255, 255),
                        (255, 255, 0),
                        (255, 0, 255),

                    ]

                    if 0 <= cx <= 50 and 0 <= cy <= 50:
                        color = colors[0]
                    elif 100 <= cx <= 150 and 0 <= cy <= 50:
                        color = colors[1]
                    elif 200 <= cx <= 250 and 0 <= cy <= 50:
                        color = colors[2]
                    elif 300 <= cx <= 350 and 0 <= cy <= 50:
                        color = colors[3]
                    elif 400 <= cx <= 450 and 0 <= cy <= 50:
                        color = colors[4]
                    elif 500 <= cx <= 550 and 0 <= cy <= 50:
                        color = colors[5]
                    elif 600 <= cx <= 650 and 0 <= cy <= 50:
                        color = colors[6]
                    elif 700 <= cx <= 750 and 0 <= cy <= 50:
                        color = colors[7]
                    elif 800 <= cx <= 850 and 0 <= cy <= 50:
                        color = colors[8]
                    else:
                        pass


                    cv.line(canvas,(prev_x , prev_y),(cx,cy),color,2)
            prev_x , prev_y = cx , cy

    cv.putText(frame, 'press q to quit',
               (700, 600), cv.FONT_HERSHEY_SIMPLEX,
               0.5, (0, 0, 255), 2, cv.LINE_AA)
    cv.putText(frame, 'join thumb tip and index tip to break the line ',
               (50, 70), cv.FONT_HERSHEY_SIMPLEX,
               0.5, (0, 0, 255), 2, cv.LINE_AA)
    cv.putText(frame, 'join thumb tip and small tip to clear',
               (50, 90), cv.FONT_HERSHEY_SIMPLEX,
               0.5, (0, 0, 255), 2, cv.LINE_AA)


    frame = cv.resize(frame ,(700,400))
    canvas = cv.resize(canvas, (700, 400))

    window = np.hstack((canvas,frame))

    cv.imshow("Canvas",window)

    key=cv.waitKey(1)
    if key==ord('q'):
        break




cam.release()
cv.destroyAllWindows()