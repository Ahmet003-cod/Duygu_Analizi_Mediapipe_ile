import mediapipe as mp
import cv2 
import numpy as np
import random
import time
import os
from PIL import Image, ImageDraw, ImageFont
from collections import Counter

# --- AYARLAR (Buradan Değiştirin) ---
MOD = "webcam"      # Seçenekler: "webcam", "video", "resim"
DOSYA_YOLU = "C:\\Users\\Huzur Bilgisayar\\Downloads\\uzgun1.jpg" # Video veya Resim için dosya adı
KISI_SAYISI = 1     # Analiz edilecek kişi sayısı
# ----------------------------------
# Varsayılan Nötr Değerler (Kalibrasyon yapılmazsa kullanılır)
# Bu değerler ortalama bir yüzden alınmıştır.
GENERIC_BASE_FEATURES = {
    'avg_eye_openness': 0.075,
    'mouth_width': 0.23,
    'mouth_height': 0.04,  # Hafif açık olabilir
    'smile_curve': 0.005,  # Düz dudak
    'brow_inner_dist': 0.16,
    'brow_height': 0.08,
    'nose_wrinkle': 0.09
}

# MediaPipe Ayarları
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

point_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1, color=(0, 255, 0))
line_spec = mp_drawing.DrawingSpec(thickness=1, color=(255, 255, 255))

# Sözleri yükle
QUOTES_FILE = "duygu sözleri.txt"
emotion_quotes = {}

def load_quotes():
    if not os.path.exists(QUOTES_FILE):
        return
    current_emotion = None
    with open(QUOTES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line[0].isdigit() and "." in line:
                raw_lower = line.lower()
                if "mutluluk" in raw_lower: current_emotion = "Mutlu"
                elif "üzüntü" in raw_lower: current_emotion = "Uzgun"
                elif "şaşkınlık" in raw_lower: current_emotion = "Saskin"
                elif "öfke" in raw_lower: current_emotion = "Kizgin"
                elif "korku" in raw_lower: current_emotion = "Korku"
                elif "iğrenme" in raw_lower: current_emotion = "Igrenme"
                elif "nötr" in raw_lower: current_emotion = "Notr"
                if current_emotion not in emotion_quotes: emotion_quotes[current_emotion] = []
            elif current_emotion and ":" in line:
                emotion_quotes[current_emotion].append(line)

load_quotes()

# Font yükleme
try:
    font_large = ImageFont.truetype("arial.ttf", 24) # Çoklu yüzde daha küçük font
    font_quote = ImageFont.truetype("arial.ttf", 18)
except:
    font_large = ImageFont.load_default()
    font_quote = ImageFont.load_default()

# --- YARDIMCI FONKSİYONLAR ---

def get_landmarks_dict(landmarks, w, h):
    l_dict = {}
    for i, lm in enumerate(landmarks):
        l_dict[i] = np.array([lm.x * w, lm.y * h, lm.z * w])
    return l_dict

def get_distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def extract_features(l_dict):
    # Referans Yüz Genişliği (Sol kulak tragus - Sağ kulak tragus)
    face_width = get_distance(l_dict[234], l_dict[454])
    if face_width == 0: return None

    features = {}
    
    # 1. Göz Açıklığı
    left_eye_h = get_distance(l_dict[159], l_dict[145])
    right_eye_h = get_distance(l_dict[386], l_dict[374])
    features['avg_eye_openness'] = ((left_eye_h + right_eye_h) / 2.0) / face_width

    # 2. Ağız
    mouth_w = get_distance(l_dict[61], l_dict[291])
    mouth_h = get_distance(l_dict[13], l_dict[14])
    features['mouth_width'] = mouth_w / face_width
    features['mouth_height'] = mouth_h / face_width
    
    # 3. Dudak Köşeleri (Mutlu/Üzgün)
    mouth_center_y = (l_dict[13][1] + l_dict[14][1]) / 2.0
    mouth_corners_y = (l_dict[61][1] + l_dict[291][1]) / 2.0
    features['smile_curve'] = (mouth_center_y - mouth_corners_y) / face_width

    # 4. Kaşlar
    features['brow_inner_dist'] = get_distance(l_dict[55], l_dict[285]) / face_width
    
    left_brow_h = l_dict[159][1] - l_dict[52][1]
    right_brow_h = l_dict[386][1] - l_dict[282][1]
    features['brow_height'] = ((left_brow_h + right_brow_h) / 2.0) / face_width

    # 5. Burun
    features['nose_wrinkle'] = get_distance(l_dict[193], l_dict[122]) / face_width

    return features

def detect_emotion_advanced(current_feats, base_feats):
    scores = {
        "Mutlu": 0, "Uzgun": 0, "Saskin": 0, "Kizgin": 0, "Korku": 0, "Igrenme": 0, "Notr": 0
    }
    
    # --- DUYGU MANTIĞI ---
    
    # Mutluluk
    # Ağız köşeleri yukarıdaysa ve ağız genişse
    if current_feats['smile_curve'] > base_feats['smile_curve'] + 0.02: 
        scores["Mutlu"] += 5
    elif current_feats['smile_curve'] > base_feats['smile_curve'] + 0.01:
        scores["Mutlu"] += 2
        
    if current_feats['mouth_width'] > base_feats['mouth_width'] * 1.10:
        if current_feats['smile_curve'] > base_feats['smile_curve']: # Sadece gülümsüyorsa puan ver
            scores["Mutlu"] += 2

    # Üzüntü
    # Ağız köşeleri aşağıdaysa
    if current_feats['smile_curve'] < base_feats['smile_curve'] - 0.02: 
        scores["Uzgun"] += 4
    elif current_feats['smile_curve'] < base_feats['smile_curve'] - 0.01:
        scores["Uzgun"] += 2

    # Kaşlar yukarı kalkıksa (Inner brow up) - Tragic Eyes
    if current_feats['brow_height'] > base_feats['brow_height'] * 1.05:
         scores["Uzgun"] += 2
    
    # Şaşkınlık
    if current_feats['avg_eye_openness'] > base_feats['avg_eye_openness'] * 1.25:
        scores["Saskin"] += 3
        scores["Korku"] += 1
    if current_feats['mouth_height'] > base_feats['mouth_height'] * 1.50:
        scores["Saskin"] += 3

    # Kızgınlık
    # Kaşlar çatıksa (Inner dist azalmış) ve inikse
    if current_feats['brow_inner_dist'] < base_feats['brow_inner_dist'] * 0.95: # Kaş çatma
        scores["Kizgin"] += 4
    elif current_feats['brow_inner_dist'] < base_feats['brow_inner_dist'] * 0.98:
        scores["Kizgin"] += 2

    if current_feats['brow_height'] < base_feats['brow_height'] * 0.95: # Kaş inikliği
        scores["Kizgin"] += 2

    # Korku
    if current_feats['avg_eye_openness'] > base_feats['avg_eye_openness'] * 1.15:
        if current_feats['brow_height'] > base_feats['brow_height'] * 1.10:
           scores["Korku"] += 2

    # İğrenme (Hassasiyet Düşürüldü)
    if current_feats['nose_wrinkle'] < base_feats['nose_wrinkle'] * 0.75: scores["Igrenme"] += 3
    
    # Uyku
    is_drowsy = False
    if current_feats['avg_eye_openness'] < base_feats['avg_eye_openness'] * 0.60:
        is_drowsy = True
    
    best_emotion = "Notr"
    max_score = 0
    for emotion, score in scores.items():
        if score > max_score:
            max_score = score
            best_emotion = emotion
    
    if max_score < 2: best_emotion = "Notr"

    return best_emotion, is_drowsy

# --- ANA PROGRAM ---

def main():
    print(f"=== GELİŞMİŞ DUYGU ANALİZ SİSTEMİ ===")
    print(f"MOD: {MOD}")
    
    source = 0
    if MOD == "video": source = DOSYA_YOLU
    elif MOD == "resim": source = DOSYA_YOLU

    # Mod'a göre Static veya Stream
    is_static = (MOD == "resim")

    # FaceMesh Başlat
    with mp_face_mesh.FaceMesh(
        static_image_mode=is_static,
        max_num_faces=KISI_SAYISI,
        refine_landmarks=True,
        min_detection_confidence=0.3, # Uzak mesafe desteği
        min_tracking_confidence=0.3
    ) as face_mesh:

        # Resim Modu
        if MOD == "resim":
            if not os.path.exists(source):
                print(f"HATA: '{source}' dosyası bulunamadı!")
                return
                
            frame = cv2.imread(source)
            if frame is None:
                print("HATA: Resim okunamadı!")
                return
            
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            pil_img = Image.fromarray(rgb_frame)
            draw = ImageDraw.Draw(pil_img)
            
            faces_found = False

            if results.multi_face_landmarks:
                faces_found = True
                for idx, face_landmarks in enumerate(results.multi_face_landmarks):
                    # Face Mesh Çizimi (KESİNLİKLE OLACAK)
                    mp_drawing.draw_landmarks(
                        frame, 
                        face_landmarks, 
                        mp_face_mesh.FACEMESH_TESSELATION, 
                        point_spec, 
                        line_spec
                    )

                    l_dict = get_landmarks_dict(face_landmarks.landmark, w, h)
                    feats = extract_features(l_dict)
                    if not feats: continue
                    
                    emotion, _ = detect_emotion_advanced(feats, GENERIC_BASE_FEATURES)
                    
                    center_x = l_dict[1][0]
                    top_y = min([l[1] for l in l_dict.values()])

                    # Yazı
                    text_pos = (max(0, center_x - 50), max(0, top_y - 40))
                    draw.text(text_pos, f"{emotion}", font=font_large, fill=(0, 255, 255))
                    
                    # Söz
                    if emotion in emotion_quotes:
                        q = random.choice(emotion_quotes[emotion])
                        print(f"Yüz {idx+1} ({emotion}): {q}")
                        
                        # Resmin altına sözü de ekleyelim
                        bbox = draw.textbbox((0, 0), q, font=font_quote)
                        tw = bbox[2] - bbox[0]
                        # Yazı yeri (yüzün biraz altı veya sayfa altı)
                        # Resim modunda en alta siyah bant çekip yazalım
                        draw.rectangle([(0, h-60), (w, h)], fill=(0,0,0))
                        draw.text(((w-tw)//2, h-40), q, font=font_quote, fill=(144, 238, 144))

            frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            
            # Eğer yüz varsa çizgiler de çizildi (mp_drawing ile frame üzerine)
            # Ama pil_img üzerine çizilmedi, o yüzden frame'i tekrar pil'e atmıyoruz
            # Dikkat: mp_drawing 'frame' (numpy array) üzerine çizer. 
            # Pillow 'pil_img' üzerine text çizer.
            # Sıralama: frame -> draw mesh -> to pil -> write text -> to frame
            
            # DÜZELTME: 
            # 1. Mesh'i OpenCV ile çizdik (frame güncellendi)
            # 2. Frame'i PIL'e çevirmemiz lazım ki üzerine yazı yazabilelim
            # Yukarıdaki kodda pil_img en başta oluşturuldu, mesh çizimi frame'e yapıldı.
            # Bu yüzden mesh çizimi PIL'e geçmedi.
            
            # Doğrusu:
            # 1. cv2.imread -> frame
            # 2. mp_drawing.draw_landmarks(frame, ...) -> frame üzerinde çizgiler var
            # 3. pil_img = Image.fromarray(cv2.cvtColor(frame, ...)) -> Artık çizgili resim PIL'de
            # 4. draw.text -> Yazılar eklendi
            # 5. frame = cv2.cvtColor(pil_img, ...) -> Son hali
            
            # Kodu buna göre güncelleyelim:
            mp_img = frame.copy() # Temiz kopyaya mesh ciz
            if faces_found:
                 for face_landmarks in results.multi_face_landmarks:
                     mp_drawing.draw_landmarks(
                        mp_img, 
                        face_landmarks, 
                        mp_face_mesh.FACEMESH_TESSELATION, 
                        point_spec, 
                        line_spec
                    )
            
            # Şimdi PIL'e al
            pil_img_final = Image.fromarray(cv2.cvtColor(mp_img, cv2.COLOR_BGR2RGB))
            draw_final = ImageDraw.Draw(pil_img_final)
            
            if faces_found:
                 for face_landmarks in results.multi_face_landmarks:
                    l_dict = get_landmarks_dict(face_landmarks.landmark, w, h)
                    feats = extract_features(l_dict)
                    if not feats: continue
                    
                    emotion, _ = detect_emotion_advanced(feats, GENERIC_BASE_FEATURES)
                    
                    center_x = l_dict[1][0]
                    top_y = min([l[1] for l in l_dict.values()])

                    draw_final.text((max(0, center_x - 50), max(0, top_y - 40)), f"{emotion}", font=font_large, fill=(0, 255, 255))
                    
                    # Söz (sadece tek/ilk yüz için alta yazalım karmaşa olmasın)
                    if emotion in emotion_quotes:
                        q = random.choice(emotion_quotes[emotion])
                        print(f"Duygu: {emotion} | Söz: {q}")
                        
                        draw_final.rectangle([(0, h-60), (w, h)], fill=(0,0,0))
                        bbox = draw_final.textbbox((0, 0), q, font=font_quote)
                        tw = bbox[2] - bbox[0]
                        draw_final.text(((w-tw)//2, h-40), q, font=font_quote, fill=(144, 238, 144))

            final_frame = cv2.cvtColor(np.array(pil_img_final), cv2.COLOR_RGB2BGR)
            
            # KAYDETME
            base, ext = os.path.splitext(source)
            output_path = f"{base}_analyzed{ext}"
            cv2.imwrite(output_path, final_frame)
            
            print(f"İşlem tamamlandı! Kayıt yeri: {output_path}")
            cv2.imshow("Resim Analizi", final_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # Video/Webcam Modu
        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print("HATA: Kaynak açılamadı!")
                return
            
            # VİDEO KAYIT HAZIRLIĞI
            video_writer = None
            if MOD == "video":
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                base, ext = os.path.splitext(source)
                output_path = f"{base}_analyzed.mp4"
                
                video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                print(f"Video işleniyor... Kayıt yeri: {output_path}")

            # Kalibrasyon Değişkenleri
            is_calibrated = False
            calibration_counter = 0
            CALIBRATION_FRAMES = 50
            # Sadece Webcam VE Tek Kişi ise Kalibrasyon Yap
            use_calibration = (MOD == "webcam" and KISI_SAYISI == 1)
            calibrated_feats = {} 

            # Söz stabilizasyonu
            last_emo = "None"
            disp_quote = ""

            while cap.isOpened():
                success, frame = cap.read()
                if not success: break
                
                if MOD == "webcam":
                    frame = cv2.flip(frame, 1)
                
                h, w, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)
                
                # Önce ÇİZGİLER ÇİZ (OpenCV üzerine)
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, 
                            face_landmarks, 
                            mp_face_mesh.FACEMESH_TESSELATION, 
                            point_spec, 
                            line_spec
                        )

                # Sonra YAZI YAZ (Pillow ile)
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_img)

                if results.multi_face_landmarks:
                    # KALİBRASYON (Sadece Tek Kişi + Webcam)
                    if use_calibration and not is_calibrated:
                         face_landmarks = results.multi_face_landmarks[0]
                         l_dict = get_landmarks_dict(face_landmarks.landmark, w, h)
                         feats = extract_features(l_dict)
                         
                         calibration_counter += 1
                         progress = int(calibration_counter/CALIBRATION_FRAMES*100)
                         
                         draw.rectangle([(0, 0), (w, h)], fill=(0, 0, 0, 150))
                         draw.text((w//2 - 150, h//2), f"KALIBRASYON: %{progress}", font=font_large, fill=(255,255,0))
                         
                         if calibration_counter == 1:
                            calibrated_feats = feats.copy()
                         else:
                            for k in calibrated_feats:
                                calibrated_feats[k] = (calibrated_feats[k] * (calibration_counter-1) + feats[k]) / calibration_counter
                        
                         if calibration_counter >= CALIBRATION_FRAMES:
                            is_calibrated = True
                    
                    # NORMAL ANALİZ
                    else:
                        # Tekil/İlk Yüz Analizi (UI Sabitliği İçin)
                        face_landmarks = results.multi_face_landmarks[0]
                        l_dict = get_landmarks_dict(face_landmarks.landmark, w, h)
                        feats = extract_features(l_dict)
                        
                        if feats:
                            base = calibrated_feats if (use_calibration and is_calibrated) else GENERIC_BASE_FEATURES
                            emotion, is_drowsy = detect_emotion_advanced(feats, base)
                            
                            # UI
                            color = (0, 255, 255)
                            if is_drowsy: color = (255, 0, 0)
                            
                            draw.text((30, 30), f"Duygu: {emotion}", font=font_large, fill=color)
                            
                            if is_drowsy:
                                draw.text((w//2 - 150, h//2), "!!! UYANIN !!!", font=font_large, fill=(255, 0, 0))

                            # SÖZ
                            if emotion != last_emo:
                                if emotion in emotion_quotes and emotion_quotes[emotion]:
                                    disp_quote = random.choice(emotion_quotes[emotion])
                                else:
                                    disp_quote = ""
                                last_emo = emotion
                            
                            if disp_quote:
                                draw.rectangle([(0, h-100), (w, h)], fill=(0, 0, 0))
                                bbox = draw.textbbox((0, 0), disp_quote, font=font_quote)
                                tw = bbox[2] - bbox[0]
                                draw.text(((w-tw)//2, h-60), disp_quote, font=font_quote, fill=(144, 238, 144))
                
                frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                
                if video_writer:
                    video_writer.write(frame)

                cv2.imshow("Duygu Analizi", frame)
                
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'): break
                if k == ord('r') and use_calibration:
                    is_calibrated = False
                    calibration_counter = 0

            if video_writer:
                video_writer.release()
                print("Video başarıyla kaydedildi.")

            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()