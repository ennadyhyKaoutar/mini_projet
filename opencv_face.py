import cv2
import numpy as np
#importation 
smile_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_smile.xml')
eye_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_eye.xml')
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
img = cv2.imread("assets/fille.jpg" )
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
faces=face_cascade.detectMultiScale(gray , 1.1 ,5)
print(faces)
x,y,w,h=tuple(faces.flatten())
print(x,y,w,h)
cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
roi_gray=gray[y:y+h , x:x+w]
roi_color=img[y:y+h , x:x+w]
smiles=smile_cascade.detectMultiScale(roi_gray,1.1,5)
sx, sy, sw, sh = tuple(smiles.flatten())
cv2.rectangle(img,(sx,sy),(sx+sw,sy+sh),(0,255,0),2)
eyes=eye_cascade.detectMultiScale(roi_gray,1.1,5)
for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(img,(ex,ey),(ex+ew,ey+eh),(0,0,255),2)

face_1=img[y-28:y+h+10,x-20:x+w+10]
img_matrix=np.save("output_npy/output.npy",face_1)
cv2.imwrite("output_img/output.png",face_1)
cv2.imshow("fille" , face_1)
cv2.waitKey(0)
cv2.destroyAllWindows()

