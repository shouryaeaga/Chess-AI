import onnxruntime as ort
import numpy as np
import cv2 as cv


img = cv.imread("examples_test_runs/test.jpg")

# ---- Processing image ---- #
img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

h, w = img.shape[:2]

scale = 640 / max(h, w)
dheight = int(h * scale)
dwidth = int(w * scale)
print(dheight)
print(dwidth)

resized = cv.resize(img, (dwidth, dheight), interpolation=cv.INTER_LINEAR)

print(resized.shape)


top = (640 - dheight) // 2
bottom = (640 - dheight) - top
left = (640 - dwidth) // 2
right = (640 - dwidth) - left

final_img = cv.copyMakeBorder(resized, top, bottom, left, right, cv.BORDER_CONSTANT)
print(final_img.shape)

final_img = final_img.astype(np.float32) / 255.0
final_img = np.transpose(final_img, (2,0,1))
final_img = np.expand_dims(final_img, axis=0)

# ---- Finished Processing ---- #

ort_session = ort.InferenceSession('best.onnx', providers=["CPUExecutionProvider"])
input_name = ort_session.get_inputs()[0].name
output_name = ort_session.get_outputs()[0].name
print(input_name)
print(output_name)

outputs = ort_session.run([output_name], {input_name: final_img})[0]
outputs = np.transpose(outputs, (0, 2,1))

bounding_box = outputs[:, :, :4]
class_probabilities = outputs[:, :, 4:]

# ---- Filter Detections ---- #