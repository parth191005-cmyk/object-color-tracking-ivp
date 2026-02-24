import cv2, numpy as np, json, time, os
from collections import deque

HSV_SAVE_FILE = "hsv_range.json"
TRAIL_MAXLEN = 64
current_frame = None
show_hsv_on_click = True

def nothing(x): pass

def save_hsv_range(l, u):
    json.dump({"lower": l.tolist(), "upper": u.tolist()}, open(HSV_SAVE_FILE, "w"))
    print("Saved HSV")

def load_hsv_range():
    if not os.path.exists(HSV_SAVE_FILE): return None, None
    d = json.load(open(HSV_SAVE_FILE))
    print("Loaded HSV")
    return np.array(d["lower"]), np.array(d["upper"])

def show_hsv_value(e, x, y, f, p):
    global current_frame, show_hsv_on_click
    if e == cv2.EVENT_LBUTTONDOWN and show_hsv_on_click and current_frame is not None:
        hsv = cv2.cvtColor(current_frame, cv2.COLOR_BGR2HSV)
        if 0 <= x < hsv.shape[1] and 0 <= y < hsv.shape[0]:
            print("HSV:", hsv[y, x])

def process_frame(frame, lc, uc, use_motion, mm):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lc, uc) if lc is not None else np.zeros(frame.shape[:2], np.uint8)
    if use_motion and mm is not None: mask = cv2.bitwise_and(mask, mm)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(cv2.erode(mask, k, 2), k, 2)
    c, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cen = None
    if c:
        c = [i for i in c if cv2.contourArea(i) > 200]
        if c:
            big = max(c, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(big)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            M = cv2.moments(big)
            if M["m00"]:
                cen = (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"]))
                cv2.circle(frame, cen, 5, (255, 0, 0), -1)
    return frame, mask, cen

def main():
    global current_frame
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Track"), cv2.namedWindow("Mask")
    for n, m, v in [("Lower H",179,0),("Lower S",255,50),("Lower V",255,50),
                    ("Upper H",179,179),("Upper S",255,255),("Upper V",255,255)]:
        cv2.createTrackbar(n,"Track",v,m,nothing)
    cv2.setMouseCallback("Track", show_hsv_value)
    bg, use_motion, trail = cv2.createBackgroundSubtractorMOG2(), False, deque(maxlen=TRAIL_MAXLEN)
    prev, fps, roi, paused = time.time(), 0, None, False
    print("Keys: s/l save-load, c cap, m motion, o roi, r reset, p pause, q quit")
    while True:
        if not paused:
            r, f = cap.read()
            if not r: break
            current_frame = f.copy()
        else: f = current_frame.copy()
        work = f.copy()
        if roi: x, y, w, h = roi; work = f[y:y+h, x:x+w]
        l = [cv2.getTrackbarPos(i,"Track") for i in 
             ("Lower H","Lower S","Lower V","Upper H","Upper S","Upper V")]
        lc, uc = np.array(l[:3]), np.array(l[3:])
        mm = None
        if use_motion:
            mmf = bg.apply(f)
            _, mmf = cv2.threshold(mmf, 244, 255, cv2.THRESH_BINARY)
            mm = mmf[y:y+h, x:x+w] if roi else mmf
        pf, mask, cen = process_frame(work, lc, uc, use_motion, mm)
        disp = f.copy()
        if roi: rx, ry, rw, rh = roi; disp[ry:ry+rh, rx:rx+rw] = pf
        else: disp = pf
        if cen: trail.appendleft((cen[0]+(roi[0] if roi else 0), cen[1]+(roi[1] if roi else 0)))
        for i in range(1,len(trail)):
            if trail[i-1] and trail[i]:
                cv2.line(disp, trail[i-1], trail[i], (0,255,255), 2)
        t = time.time(); fps = 0.9*fps+0.1*(1/(t-prev)); prev = t
        cv2.putText(disp, f"FPS:{fps:.1f}", (10,30), 0, 1, (0,255,255),2)
        cv2.imshow("Track", disp); cv2.imshow("Mask", mask)
        k = cv2.waitKey(1)&0xFF
        if k==ord('q'): break
        elif k==ord('s'): save_hsv_range(lc, uc)
        elif k==ord('l'):
            a,b=load_hsv_range()
            if a is not None:
                for i,v in zip(("Lower H","Lower S","Lower V","Upper H","Upper S","Upper V"),list(a)+list(b)):
                    cv2.setTrackbarPos(i,"Track",int(v))
        elif k==ord('c'): cv2.imwrite(f"cap_{int(time.time())}.png", disp)
        elif k==ord('m'): use_motion=not use_motion
        elif k==ord('r'): trail.clear()
        elif k==ord('p'): paused=not paused
        elif k==ord('o'):
            paused=True; roi=cv2.selectROI("Track",disp,False,False); paused=False
            roi=None if roi==(0,0,0,0) else roi; trail.clear()
    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__": main()