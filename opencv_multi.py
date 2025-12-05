import cv2
import numpy as np
#importation 
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
img = cv2.imread("assets/test.jpg" )
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
faces=face_cascade.detectMultiScale(gray , 1.1 ,5)
print(faces)
i=0
for (x,y,w,h) in faces:
    
    cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
    face_i=img[y:y+h,x:x+w]
    img_matrix=np.save(f"face_{i}.npy",face_i)
    cv2.imwrite(f"output_img/face_{i}.png",face_i)
    i+=1
cv2.waitKey(0)
cv2.destroyAllWindows()

