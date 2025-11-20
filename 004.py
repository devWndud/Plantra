import cv2

def find_available_cameras(max_tested=4):
    print("🔍 Searching for available cameras...\n")
    available_cams = []

    for i in range(max_tested):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✅ Camera {i} is available")
                available_cams.append(i)
            else:
                print(f"⚠️ Camera {i} opened but no frame captured")
            cap.release()
        else:
            print(f"❌ Camera {i} not found")

    if not available_cams:
        print("\n🚫 No cameras detected.")
    else:
        print(f"\n🎥 Detected cameras: {available_cams}")
    return available_cams


if __name__ == "__main__":
    find_available_cameras()