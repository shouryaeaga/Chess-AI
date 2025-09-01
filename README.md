# Chess AI – Convert Chessboard Images to FEN

This project detects chess pieces from images of real boards and converts them into FEN (Forsyth–Edwards Notation) strings for visualization and analysis.

It uses:
- YOLOv11 (medium) for object detection
- Pre-defined board coordinates for mapping pieces to squares

I also experimented with automatic corner detection via OpenCV, but inaccuracies caused misplaced pieces, so pre-made coordinates are currently used which are stored in sizes.txt


---

## Examples

### Example 1
**Input Image:**  
![Test Image](examples_test_runs/test.jpg)  

**FEN Output:**  

> ```2k5/7p/4r3/8/8/5Q2/8/4K2R w KQkq - 0 1```


**Visualized Board:**  
![Output Image](examples_test_runs/test_result_digital.png)

---

### Example 2
**Input Image:**  
![Test Image](examples_test_runs/test1.jpg)  

**FEN Output:** 

> ```rnbrkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKKBNR w KQkq - 0 1```

**Visualized Board:**  
![Output Image](examples_test_runs/test1_result_digital.png)

---

### Example 3
**Input Image:**  
![Test Image](examples_test_runs/test2.jpg)  

**FEN Output:**  

> ```rn1rkb1r/ppp2ppp/3p1n2/4N3/2P1P1b1/2N5/PPPP1PPP/R1BQK2R w KQkq - 0 1```

**Visualized Board:**  
![Output Image](examples_test_runs/test2_result_digital.png)

---

## Current Challenges

- Rooks are sometimes mistaken for queens
- Pieces may be placed on incorrect squares
- A simple website or interface is needed to host and use the model