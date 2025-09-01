import onnxruntime as ort
import numpy as np
import cv2 as cv


image = cv.imread("examples_test_runs/test2.jpg")

lowest_x, lowest_y, max_x, max_y = 400,900, 2750, 3200

img_w, img_h = image.shape[1], image.shape[0]

img = cv.resize(image, (640, 640))
img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
img = img.transpose(2, 0, 1)
img = img.reshape(1, 3, 640, 640)

# Normalize pixel values to the range [0, 1]
img = img / 255.0

# Convert image to float32
img = img.astype(np.float32)

final_img = img


ort_session = ort.InferenceSession('best.onnx', providers=["CPUExecutionProvider"])
input_name = ort_session.get_inputs()[0].name
output_name = ort_session.get_outputs()[0].name
print(input_name)
print(output_name)

outputs = ort_session.run([output_name], {input_name: final_img})[0]
outputs = np.transpose(outputs, (0, 2,1))


thresh = 0.25
counter = 0
A = []
for detection in outputs[0]:
    class_id = detection[4:].argmax()
    confidence_score = detection[4:][class_id]
    if confidence_score > thresh:
        new_detection = np.append(detection[:4], [class_id, confidence_score])
        A.append(new_detection)

A = np.array(A)
print(A.shape)
results = A


def NMS(boxes, conf_scores, iou_thresh = 0.45):

    #  boxes [[x1,y1, x2,y2], [x1,y1, x2,y2], ...]

    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]

    areas = (x2-x1)*(y2-y1)

    order = conf_scores.argsort()

    keep = []
    keep_confidences = []

    while len(order) > 0:
        idx = order[-1]
        A = boxes[idx]
        conf = conf_scores[idx]

        order = order[:-1]

        xx1 = np.take(x1, indices= order)
        yy1 = np.take(y1, indices= order)
        xx2 = np.take(x2, indices= order)
        yy2 = np.take(y2, indices= order)

        keep.append(A)
        keep_confidences.append(conf)

        # iou = inter/union

        xx1 = np.maximum(x1[idx], xx1)
        yy1 = np.maximum(y1[idx], yy1)
        xx2 = np.minimum(x2[idx], xx2)
        yy2 = np.minimum(y2[idx], yy2)

        w = np.maximum(xx2-xx1, 0)
        h = np.maximum(yy2-yy1, 0)

        intersection = w*h

        # union = areaA + other_areas - intesection
        other_areas = np.take(areas, indices= order)
        union = areas[idx] + other_areas - intersection

        iou = intersection/union

        boleans = iou < iou_thresh

        order = order[boleans]

        # order = [2,0,1]  boleans = [True, False, True]
        # order = [2,1]

    return keep, keep_confidences



# function to rescale bounding boxes 
def rescale_back(results,img_w,img_h):
    cx, cy, w, h, class_id, confidence = results[:,0], results[:,1], results[:,2], results[:,3], results[:,4], results[:,-1]
    cx = cx/(640.0) * img_w
    cy = cy/640.0 * img_h
    w = w/(640.0) * img_w
    h = h/640.0 * img_h
    x1 = cx - w/2
    y1 = cy - h/2
    x2 = cx + w/2
    y2 = cy + h/2

    boxes = np.column_stack((x1, y1, x2, y2, class_id))
    keep, keep_confidences = NMS(boxes,confidence)
    print(np.array(keep).shape)
    return keep, keep_confidences


rescaled_results, confidences = rescale_back(results, 3000, 4000)


classes = []
with open("data/classes.txt", "r") as f:
    for x in f:
        classes.append(x.strip())



# Now check piece coordinates
board = np.full((8,8),12, dtype=int)
for result, conf in zip(rescaled_results, confidences):
    # Get central coordinates
    centre_x = (result[2] - result[0])/2 + result[0]
    centre_y = (result[3] - result[1])/2 + result[1]
    distance_y = centre_y - lowest_y
    distance_x = centre_x - lowest_x
    
    centre_x = int(centre_x)
    centre_y = int(centre_y)

    y = int((distance_y/(max_y-lowest_y))/.125)
    x = int((distance_x/(max_x-lowest_x))/.125)
    if x > 7:
        x=7
    if y > 7:
        y=7
    board[y,x] = int(result[4])

# convert board to FEN
dictionary = {
    0: 'b',
    1: 'k',
    2: 'n',
    3: 'p',
    4: 'q',
    5: 'r',
    6: 'B',
    7: 'K',
    8: 'N',
    9: 'P',
    10: 'Q',
    11: 'R',
    12: 'E'
}

fen = ""

for row in board:
    counter = 0
    for square in row:
        if dictionary[square] == 'E':
            counter += 1
        else:
            if counter > 0:
                fen += str(counter)
                counter = 0
            fen +=dictionary[square]
    if counter > 0:
        fen += str(counter)
    counter = 0
    fen += '/'

fen = fen.rstrip(fen[-1])
fen += " w KQkq - 0 1"
print(fen)    