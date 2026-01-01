#Notion- Harry Potter Cloak

import cv2
import numpy as np

#Find the ROI- region of interest
def detect_cloak_hsv_range(frame,k=3):
    h,w,_=frame.shape
    roi_size=200
    cx,cy=w//2, h//2
    roi=frame[cy-roi_size//2:cy+roi_size//2,
              cx-roi_size//2:cx+roi_size//2]
    
    #convert ROI to HSV-- to find the cloak color
    hsv_roi=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)

    #Reshape the HSV image
    pixels=hsv_roi.reshape((-1,3))
    pixels=np.float32(pixels)

    #K-Means Parameters
    criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,10,1.0)
    _,labels, centers=cv2.kmeans(pixels,k,None,criteria,10,cv2.KMEANS_RANDOM_CENTERS)

    #Dominant Cluster
    labels=labels.flatten()
    counts=np.bincount(labels)
    dominant_index=np.argmax(counts)
    dominant_hsv=centers[dominant_index]

    #define tolerance
    h_tol, s_tol, v_tol=10,60,60

    lower_hsv=np.array([
        max(0,dominant_hsv[0]-h_tol),
        max(0,dominant_hsv[1]-s_tol),
        max(0,dominant_hsv[2]-v_tol),
    ], dtype=np.uint8)
    
    #if max used- whole body disappears cuz upper_hsv is always (180,255,255)-- anything with high saturation and color is cloak
    upper_hsv=np.array([
        min(180,dominant_hsv[0]+h_tol),
        min(255,dominant_hsv[1]+s_tol),
        min(255,dominant_hsv[2]+v_tol),
    ], dtype=np.uint8)

    return lower_hsv, upper_hsv

#Main Program

#initialise the camera
cam=cv2.VideoCapture(0)

#Capture background with no cloak
while True:
    print("Capturing background.. Please move out of the frame")
    cv2.waitKey(2000)
    ret,background=cam.read()
    if ret:
        break

print("Background captured. Enter frame with cloak")

#Flag to run K-means only once
cloak_range_detected= False
lower_hsv=None
upper_hsv=None
frame_count = 0


#Main loop

while True:
    ret,frame=cam.read()
    if not ret:
        break

    frame_count+=1

    #Detect Cloak color only once

    if not cloak_range_detected and frame_count==200: #gives 2s delay for user to enter the frame
        lower_hsv,upper_hsv=detect_cloak_hsv_range(frame)
        cloak_range_detected=True
        print("Cloak color detected automatically!")

    #Convert Frame to HSV
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV) #Where are those pixels in the frame?

    if cloak_range_detected:
        #create mask-binary image--cloak-white remaining black
        mask=cv2.inRange(hsv,lower_hsv,upper_hsv) #-- which ever is in range, make them white and add into mask

        #clean mask
        mask=cv2.medianBlur(mask,5)
        kernel=np.ones((3,3),np.uint8)
        mask=cv2.dilate(mask,kernel,iterations=5)

        mask_inv=255-mask #cloak-black, remaining white(255)

        #Extract the non-cloak area using mask_inv
        b,g,r=cv2.split(frame)
        b=cv2.bitwise_and(b,mask_inv)
        g=cv2.bitwise_and(g,mask_inv)
        r=cv2.bitwise_and(r,mask_inv)
        frame_inv=cv2.merge((b,g,r))

        #Extract the cloak area using mask
        b,g,r=cv2.split(background)
        b=cv2.bitwise_and(b,mask)
        g=cv2.bitwise_and(g,mask)
        r=cv2.bitwise_and(r,mask)
        blanket_area=cv2.merge((b,g,r))

        #combine both
        final=cv2.bitwise_or(frame_inv,blanket_area)

        #Display
        cv2.imshow("Invisible Cloak (K-Means)",final)
        cv2.imshow("Original frame",frame)

    if cv2.waitKey(3)==ord('q'):
        break

cam.release()
cv2.destroyAllWindows