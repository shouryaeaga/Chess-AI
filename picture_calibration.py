import cv2 as cv


image = cv.imread("examples_test_runs/test2.jpg")
lowest_x, lowest_y, max_x, max_y = 400,900, 2750, 3200

cv.rectangle(image, (lowest_x, lowest_y), (max_x, max_y), (0,0,255), 10)
dwidth = int(image.shape[1] / 10)
dheight = int(image.shape[0] / 10)


image = cv.resize(image, (dwidth, dheight))
cv.imshow("Image", image)
cv.waitKey(0)
