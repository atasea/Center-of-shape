import argparse
import cv2
import imutils
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("-i","--image",help="path to image",required=True)
ap.add_argument("-c","--cutoff",required=False,help="set cutoff value or leave blank for auto.")
args=vars(ap.parse_args())

image = cv2.imread(args["image"])
grayscale_image = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
blurred_image = cv2.GaussianBlur(grayscale_image,(5,5),0)

h, w = blurred_image.shape # Get height and width
corners = [
    blurred_image[0, 0],         # Top-Left
    blurred_image[0, w-1],       # Top-Right
    blurred_image[h-1, 0],       # Bottom-Left
    blurred_image[h-1, w-1]      # Bottom-Right
]
background_brightness = np.mean(corners)

#set thresh binary method
if background_brightness > 127:
    thresh_rule = cv2.THRESH_BINARY_INV 
else: 
    thresh_rule = cv2.THRESH_BINARY 

cutoff = 0
try: 
    if args["cutoff"]:
        cutoff = int(args["cutoff"])
    else: 
        thresh_rule = thresh_rule | cv2.THRESH_OTSU
except ValueError:
    print("only int values are excepted as cutoff values")

# optional : use otsu's method to dynamically set cutoff number
thresh = cv2.threshold(blurred_image, cutoff, 255, thresh_rule)[1]

contours = cv2.findContours(thresh.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
contours = imutils.grab_contours(contours)

#debugging to adjust brightness according to the image
cv2.imshow("Debug: What the computer sees", thresh)
cv2.waitKey(0) # Pause so you can look at it

for c in contours:
    #compute the center of contour
    M = cv2.moments(c)
    # these take the sum of every x and y coordinate on the edges(contours) of the shape, then divides it by the total number of pixels to get the x and y
    # coordinate of the center of the shape
    if M["m00"] == 0:
        continue

    cX = int(M["m10"] / M["m00"])
    cY = int(M["m01"] / M["m00"])
    
    # draw contours on the original image
    cv2.drawContours(image, [c], -1 , (0,255,0), 2)
    cv2.circle(image, (cX,cY), 7, (255,255,255), -1)
    cv2.putText(image, "center", (cX-20,cY-20), cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),2)

cv2.imshow("image",image)
cv2.waitKey(0)