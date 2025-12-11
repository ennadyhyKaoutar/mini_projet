import cv2
import numpy as np
import mediapipe as mp
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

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
        # Convertir visage en RGB pour MediaPipe
    rgb_face = cv2.cvtColor(face_i, cv2.COLOR_BGR2RGB)

    # Détection landmarks
    result = face_mesh.process(rgb_face)

    expression = "neutral"  # par défaut

    if result.multi_face_landmarks:
        lm = result.multi_face_landmarks[0].landmark

        # landmarks bouche
        top_lip = lm[13].y
        bottom_lip = lm[14].y
        mouth_left = lm[61].x
        mouth_right = lm[291].x

        mouth_open = abs(bottom_lip - top_lip)
        mouth_width = abs(mouth_right - mouth_left)

        # règles simples pour expression
        if mouth_open > 0.05 and mouth_width > 0.35:
            expression = "happy"
        elif mouth_open > 0.07:
            expression = "surprised"

    # Affichage expression sur l'image
    cv2.putText(img, expression, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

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

