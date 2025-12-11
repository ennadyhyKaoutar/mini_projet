import cv2
import numpy as np
#importation 
smile_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_smile.xml')
eye_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_eye.xml')
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
img = cv2.imread("assets/multi.jpg" )
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
#faces
faces=face_cascade.detectMultiScale(gray , 1.1 ,5)
print(faces)
i=0
for (x,y,w,h) in faces:
    
    cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
    face_i=img[y:y+h,x:x+w]
    roi_gray=gray[y:y+h , x:x+w]
    roi_color=img[y:y+h , x:x+w]
    #smiles
    smiles=smile_cascade.detectMultiScale(roi_gray,1.1,5)
    sx, sy, sw, sh = tuple(smiles.flatten())
    cv2.rectangle(img,(x+sx,y+sy),(x+sx+sw,y+sy+sh),(0,255,0),2)
    #eyes
    eyes=eye_cascade.detectMultiScale(roi_gray,1.1,5)
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(img,(x+ex,y+ey),(x+ex+ew,y+ey+eh),(0,0,255),2)
    img_matrix=np.save(f"face_{i}.npy",face_i)
    cv2.imwrite(f"output_img/face_{i}.png",face_i)   
    i+=1
cv2.imshow("Tous les visages", img)
cv2.waitKey(0)
cv2.destroyAllWindows()






