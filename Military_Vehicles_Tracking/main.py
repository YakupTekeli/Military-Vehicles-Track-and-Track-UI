import os
import torch
import cv2
import numpy as np

from src.video import Video
from src.tracker import MultiObjectTracker
from src.plot_utils import plot_bounding_boxes

# -------------------------------------------------
# CİHAZ VE GLOBAL DURUM
# -------------------------------------------------
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

locked_id = None          # kilitlenen hedefin track ID'si
last_boxes = None         # mouse seçiminde kullanılacak kutular (numpy array)
flash_state = True        # LOCKED yazısının yanıp sönmesi için
frame_counter = 0         # blink hızı için sayaç
white_black_mode = False  # görüntü modu (normal / grayscale)

# Lock-on animasyonu ayarları
LOCK_ANIM_DURATION = 15      # kaç frame sürecek (kısa, hızlı)
lock_anim_counter = 0        # 0 ise animasyon yok
lock_anim_enabled = False    # sadece küçük hedeflerde True olacak

# Frame boyutları (küçük/büyük hedef kararında kullanacağız)
frame_w = 0
frame_h = 0


# -------------------------------------------------
# MOUSE İLE HEDEF SEÇME (CLICK-TO-LOCK)
# -------------------------------------------------
def on_mouse(event, x, y, flags, param):
    """
    Sol tık ile tıklamaya en yakın bounding box'ın ID'sini 'kilitler'.
    last_boxes: [x1, y1, x2, y2, id, cls] formatında numpy array varsayıyoruz.
    Küçük hedeflerde lock-on animasyonu aktif, büyük hedeflerde pasif.
    """
    global locked_id, last_boxes, lock_anim_counter, frame_counter, flash_state
    global lock_anim_enabled, frame_w, frame_h

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if last_boxes is None or len(last_boxes) == 0:
        return

    min_dist = 1e9
    best_id = None
    best_box = None

    for obj in last_boxes:
        x1, y1, x2, y2, tid, cls = obj[:6]

        # kutu merkezi
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        dist = (cx - x) ** 2 + (cy - y) ** 2
        if dist < min_dist:
            min_dist = dist
            best_id = int(tid)
            best_box = (x1, y1, x2, y2)

    if best_id is None:
        return

    locked_id = best_id
    frame_counter = 0
    flash_state = True

    # Hedef boyutuna göre animasyon kararı
    lock_anim_enabled = False
    lock_anim_counter = 0

    if best_box is not None and frame_w > 0 and frame_h > 0:
        x1, y1, x2, y2 = best_box
        bw = x2 - x1
        bh = y2 - y1
        area_ratio = (bw * bh) / float(frame_w * frame_h)

        # Küçük hedef eşik değeri:
        # Eğer hedef ekranın %12'sinden küçükse animasyon aktif olsun
        if area_ratio < 0.2:
            lock_anim_enabled = True
            lock_anim_counter = LOCK_ANIM_DURATION

    print(f"[INFO] Locked target ID: {locked_id}, lock_anim_enabled={lock_anim_enabled}")


# -------------------------------------------------
# HUD ÇİZİM FONKSİYONLARI
# -------------------------------------------------
def draw_center_crosshair(frame, color=(0, 255, 0)):
    """
    Kilit yokken ekranın tam ortasında nişangah (center crosshair).
    """
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    # eksen çizgileri
    cv2.line(frame, (cx, 0), (cx, h), color, 2)
    cv2.line(frame, (0, cy), (w, cy), color, 2)

    # merkezde cross
    size = 18
    cv2.line(frame, (cx - size, cy), (cx + size, cy), color, 3)
    cv2.line(frame, (cx, cy - size), (cx, cy + size), color, 3)


def draw_target_cross_and_box(frame, x1, y1, x2, y2, color=(0, 255, 0)):
    """
    Hedefin merkezinden geçen yatay/dikey çizgiler:
    - Ekranı boydan boya kaplar
    - AMA dikdörtgenin içine girmez, kenarlarda kesilir.
    Kutu köşe köşe (corner brackets) şeklindedir.
    """
    h, w = frame.shape[:2]

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    thickness = 3

    # --- DİKEY ÇİZGİ (kutunun içini boş bırakan iki parça) ---
    cv2.line(frame, (cx, 0), (cx, y1), color, thickness)   # üst parça
    cv2.line(frame, (cx, y2), (cx, h), color, thickness)   # alt parça

    # --- YATAY ÇİZGİ (kutunun içini boş bırakan iki parça) ---
    cv2.line(frame, (0, cy), (x1, cy), color, thickness)   # sol parça
    cv2.line(frame, (x2, cy), (w, cy), color, thickness)   # sağ parça

    # --- KÖŞE KÖŞE KUTU (corner brackets) ---
    bw = x2 - x1
    bh = y2 - y1
    bracket_len = int(min(bw, bh) * 0.25)  # kutunun %25'i kadar köşe

    # Sol Üst köşe
    cv2.line(frame, (x1, y1), (x1 + bracket_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + bracket_len), color, thickness)

    # Sağ Üst köşe
    cv2.line(frame, (x2, y1), (x2 - bracket_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + bracket_len), color, thickness)

    # Sol Alt köşe
    cv2.line(frame, (x1, y2), (x1 + bracket_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - bracket_len), color, thickness)

    # Sağ Alt köşe
    cv2.line(frame, (x2, y2), (x2 - bracket_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - bracket_len), color, thickness)

    # Kutu merkezine küçük cross
    cross_size = 12
    cv2.line(frame, (cx - cross_size, cy), (cx + cross_size, cy), color, thickness)
    cv2.line(frame, (cx, cy - cross_size), (cx, cy + cross_size), color, thickness)


def draw_corner_box(frame, x1, y1, x2, y2, color=(0, 255, 0), thickness=3):
    """
    Sadece köşe köşe (corner brackets) kutu çizer.
    (Lock-on animasyonunda kullanılan dikdörtgen, stil olarak locked kutusuyla aynı.)
    """
    bw = x2 - x1
    bh = y2 - y1
    bracket_len = int(min(bw, bh) * 0.25)

    # Sol Üst köşe
    cv2.line(frame, (x1, y1), (x1 + bracket_len, y1), color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + bracket_len), color, thickness)

    # Sağ Üst köşe
    cv2.line(frame, (x2, y1), (x2 - bracket_len, y1), color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + bracket_len), color, thickness)

    # Sol Alt köşe
    cv2.line(frame, (x1, y2), (x1 + bracket_len, y2), color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - bracket_len), color, thickness)

    # Sağ Alt köşe
    cv2.line(frame, (x2, y2), (x2 - bracket_len, y2), color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - bracket_len), color, thickness)


def draw_lock_on_animation(frame, x1, y1, x2, y2, color=(0, 255, 0)):
    """
    Lock-on alındığı anda kısa süreli bir DİKDÖRTGEN zoom animasyonu:

    - Başta hedef kutusundan daha büyük corner-box var.
    - Her frame'de bu dikdörtgen küçülerek gerçek hedef kutusuna yaklaşır.
    - Stil olarak locked kutusuyla aynı (köşe köşe, kalın çizgiler).
    - SADECE küçük hedeflerde aktif (lock_anim_enabled True ise).
    """
    global lock_anim_counter, lock_anim_enabled

    if not lock_anim_enabled:
        return

    if lock_anim_counter <= 0:
        return

    h, w = frame.shape[:2]

    # Hedef kutusu boyutları
    bw = x2 - x1
    bh = y2 - y1

    # Başlangıçta kutuyu kaç kat büyük gösterelim (abartı değil, hafif zoom)
    zoom_factor = 1.8
    extra_w = (zoom_factor - 1.0) * bw
    extra_h = (zoom_factor - 1.0) * bh

    # t: 1 -> animasyon yeni başladı, 0 -> bitmek üzere
    t = lock_anim_counter / LOCK_ANIM_DURATION

    # t azaldıkça dikdörtgen hedef kutusuna yaklaşsın
    curr_x1 = int(x1 - (extra_w * t) / 2)
    curr_y1 = int(y1 - (extra_h * t) / 2)
    curr_x2 = int(x2 + (extra_w * t) / 2)
    curr_y2 = int(y2 + (extra_h * t) / 2)

    # ekran sınırları içinde tut
    curr_x1 = max(0, curr_x1)
    curr_y1 = max(0, curr_y1)
    curr_x2 = min(w - 1, curr_x2)
    curr_y2 = min(h - 1, curr_y2)

    # Köşe köşe dikdörtgen (locked kutusuyla aynı stil)
    draw_corner_box(frame, curr_x1, curr_y1, curr_x2, curr_y2, color=color, thickness=3)

    lock_anim_counter -= 1
    if lock_anim_counter <= 0:
        lock_anim_enabled = False


def draw_locked_overlay(frame, boxes):
    """
    HUD overlay:

    - Kilit yoksa: ortada nişangah + 'SEARCHING' alt ortada.
    - Kilit varsa:
        - yalnızca kilitlenen kutu,
        - kutunun içine girmeyen tam ekran yatay/dikey çizgiler,
        - lock-on corner-box zoom animasyonu (ilk birkaç frame, sadece küçük hedeflerde),
        - sağ üstte hedef bilgileri,
        - alt ortada hızlı yanıp sönen 'LOCKED' yazısı.
    - Kilitli hedef kaybolursa: 'LOCK LOST' yazısı alt ortada.
    """
    global locked_id, flash_state, frame_counter

    h, w = frame.shape[:2]

    # Üst sabit HUD yazıları
    cv2.putText(frame, "SYSTEM:TEKELI, TRACKING",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "U: UNLOCK, L: WHITE/BLACK MODE",
                (20, 55), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 0), 1, cv2.LINE_AA)

    # -----------------------------
    # KİLİT YOKSA: SEARCHING MODU
    # -----------------------------
    if locked_id is None:
        draw_center_crosshair(frame)

        text = "SEARCHING"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 40

        cv2.putText(frame, text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 3, cv2.LINE_AA)
        return

    # -----------------------------
    # KİLİT VAR, AMA KUTULAR YOKSA: LOCK LOST
    # -----------------------------
    if boxes is None or len(boxes) == 0:
        draw_center_crosshair(frame)
        text = "LOCK LOST"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 40
        cv2.putText(frame, text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 255), 3, cv2.LINE_AA)
        return

    # -----------------------------
    # KİLİTLENEN HEDEFİ BUL
    # -----------------------------
    target = None
    for obj in boxes:
        x1, y1, x2, y2, tid, cls = obj[:6]
        if int(tid) == locked_id:
            target = (x1, y1, x2, y2, tid, cls)
            break

    if target is None:
        # yine LOCK LOST
        draw_center_crosshair(frame)
        text = "LOCK LOST"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 40
        cv2.putText(frame, text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 255), 3, cv2.LINE_AA)
        return

    x1, y1, x2, y2, tid, cls = target
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

    # Hedef bilgileri
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    bw = x2 - x1
    bh = y2 - y1

    # Kutuyu ve çizgileri çiz
    draw_target_cross_and_box(frame, x1, y1, x2, y2)

    # Lock-on corner-box zoom animasyonu (sadece küçük hedeflerde)
    draw_lock_on_animation(frame, x1, y1, x2, y2)

    # Sağ üstte hedef bilgileri (HUD)
    hud_x = w - 320
    hud_y = 30
    cv2.putText(frame, f"TGT CENTER: ({cx}, {cy})",
                (hud_x, hud_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"TGT SIZE  : {bw} x {bh}",
                (hud_x, hud_y + 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"TGT ID    : {int(tid)}",
                (hud_x, hud_y + 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 0), 2, cv2.LINE_AA)

    # --------------------------
    # 🔥 Daha hızlı yanıp sönen LOCKED yazısı (alt-orta)
    # --------------------------
    frame_counter += 1
    if frame_counter % 8 == 0:   # hızlı blink
        flash_state = not flash_state

    if flash_state:
        text = "LOCKED"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 40  # ALT ORTA

        cv2.putText(frame, text,
                    (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 3, cv2.LINE_AA)


# -------------------------------------------------
# MAIN
# -------------------------------------------------
print(f'torch {torch.__version__}')
print(torch.cuda.get_device_properties(0) if torch.cuda.is_available() else 'CPU')

if __name__ == '__main__':
    input_video_path = 'test5.mp4'
    detected_video_path = 'test4.mp4'
    detector_path = 'person_military_seperate_YOLOv5l.pt'

    video = Video(input_video_path)
    yolov5s_detector = torch.hub.load(
        'ultralytics/yolov5', 'custom', detector_path
    ).to(device)
    tracker = MultiObjectTracker(video, detected_video_path, yolov5s_detector)

    # pencere + mouse callback
    cv2.namedWindow("Tracking", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Tracking", on_mouse)

    for frame, bounding_boxes in tracker:
        # Çalışılacak frame kopyası
        processed_frame = frame.copy()
        frame_h, frame_w = processed_frame.shape[:2]

        # White/Black (grayscale) mode
        if white_black_mode:
            gray = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2GRAY)
            processed_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # YOLO/DeepSORT'tan gelen kutuları numpy array'e çevir
        if bounding_boxes is None or len(bounding_boxes) == 0:
            boxes_arr = None
        else:
            boxes_arr = np.array(bounding_boxes)

        # mouse seçiminde kullanmak üzere sakla
        last_boxes = boxes_arr

        # KİLİT YOKSA: tüm DeepSort kutularını çiz
        if locked_id is None and bounding_boxes is not None and len(bounding_boxes):
            plot_bounding_boxes(processed_frame, bounding_boxes)

        # HUD + lock overlay
        draw_locked_overlay(processed_frame, boxes_arr)

        # göster
        cv2.imshow("Tracking", processed_frame)
        key = cv2.waitKey(1) & 0xFF

        # ESC ile çık
        if key == 27:
            break

        # UNLOCK (kilidi boz, tekrar SEARCHING moduna dön)
        if key == ord('u') or key == ord('U'):
            locked_id = None
            lock_anim_counter = 0
            lock_anim_enabled = False
            frame_counter = 0
            flash_state = True
            print("[INFO] Target UNLOCKED")
            tracker.video_writer.write(processed_frame)
            continue

        # White/Black mode toggle
        if key == ord('l') or key == ord('L'):
            white_black_mode = not white_black_mode
            print("[INFO] White/Black mode:", white_black_mode)

        # videoya yaz
        tracker.video_writer.write(processed_frame)

    tracker.video_writer.release()
    cv2.destroyAllWindows()
    print('=> Saved tracking results video')
