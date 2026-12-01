import cv2
import xml.etree.ElementTree as ET

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------

VIDEO_PATH = "gp_set_0001_vid_0002.MP4"

XML_PATH = (
    "data/IDDPedestrian/annotations/gopro/gp_set_0001/"
    "gp_set_0001_vid_0002.xml"
)

# Change this to check another frame
FRAME_NO = 50

OUTPUT_PATH = f"frame_{FRAME_NO}_annotated.jpg"


# ------------------------------------------------------------
# READ XML
# ------------------------------------------------------------

tree = ET.parse(XML_PATH)
root = tree.getroot()


# ------------------------------------------------------------
# OPEN VIDEO
# ------------------------------------------------------------

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()

print("Video opened successfully.")


# ------------------------------------------------------------
# GET VIDEO INFORMATION
# ------------------------------------------------------------

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"FPS: {fps}")
print(f"Total frames: {total_frames}")
print(f"Checking frame: {FRAME_NO}")


# ------------------------------------------------------------
# CHECK FRAME NUMBER
# ------------------------------------------------------------

if FRAME_NO < 0 or FRAME_NO >= total_frames:
    print("ERROR: Frame number is outside the video.")
    cap.release()
    exit()


# ------------------------------------------------------------
# READ SELECTED FRAME
# ------------------------------------------------------------

cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NO)

ret, frame = cap.read()

if not ret:
    print(f"ERROR: Could not read frame {FRAME_NO}.")
    cap.release()
    exit()


# ------------------------------------------------------------
# FIND XML ANNOTATIONS FOR THIS FRAME
# ------------------------------------------------------------

total_annotations = 0

for track in root.findall("track"):

    track_id = track.get("id")
    label = track.get("label")

    for box in track.findall("box"):

        frame_number = int(box.get("frame"))

        # Skip boxes belonging to other frames
        if frame_number != FRAME_NO:
            continue

        # Get bounding-box coordinates
        xtl = float(box.get("xtl"))
        ytl = float(box.get("ytl"))
        xbr = float(box.get("xbr"))
        ybr = float(box.get("ybr"))

        occluded = box.get("occluded")
        outside = box.get("outside")

        print()
        print(
            f"Track ID: {track_id} | "
            f"Label: {label} | "
            f"Frame: {frame_number}"
        )

        print(
            f"Bounding Box: "
            f"({xtl}, {ytl}) -> ({xbr}, {ybr})"
        )

        print(
            f"Occluded: {occluded} | "
            f"Outside: {outside}"
        )

        # Convert coordinates to integers
        x1 = int(xtl)
        y1 = int(ytl)
        x2 = int(xbr)
        y2 = int(ybr)

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Label shown on image
        text = f"{label} ID:{track_id}"

        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        total_annotations += 1


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

print()
print(f"Total annotations on frame {FRAME_NO}: {total_annotations}")


# ------------------------------------------------------------
# SAVE ANNOTATED IMAGE
# ------------------------------------------------------------

success = cv2.imwrite(OUTPUT_PATH, frame)

if success:
    print(f"Saved: {OUTPUT_PATH}")
else:
    print("ERROR: Could not save image.")


# ------------------------------------------------------------
# RELEASE VIDEO
# ------------------------------------------------------------


cap.release()

