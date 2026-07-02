import cv2
import numpy as np
import glob

CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE_CM = 2.45
IMAGE_PATTERN = "photos/*.jpg"

USE_MANUAL_BOARD_POINTS = False


def find_plane_homography(gray, pattern_size, square_size):
    found, corners = cv2.findChessboardCorners(gray, pattern_size)
    if not found:
        return None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    image_points = corners.reshape(-1, 2)

    cols, rows = pattern_size
    world_points = np.zeros((cols * rows, 2), dtype=np.float32)
    for row in range(rows):
        for col in range(cols):
            idx = row * cols + col
            world_points[idx, 0] = col * square_size
            world_points[idx, 1] = row * square_size

    H, mask = cv2.findHomography(image_points, world_points, cv2.RANSAC, 3.0)
    return H


def find_plane_homography_manual(image, square_size):
    window_name = "click board corners, press q when done"
    clicked = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append([x, y])
            cv2.circle(image, (x, y), 6, (0, 255, 0), -1)
            cv2.imshow(window_name, image)

    cv2.imshow(window_name, image)
    cv2.setMouseCallback(window_name, on_click)
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
    cv2.destroyWindow(window_name)

    if len(clicked) < 4:
        print("Need at least 4 points, got:", len(clicked))
        return None

    world_points = []
    for i, (x, y) in enumerate(clicked):
        raw = input("point %d at (%d, %d) - enter 'col row': " % (i, x, y))
        col, row = [int(v) for v in raw.split()]
        world_points.append([col * square_size, row * square_size])

    image_points = np.array(clicked, dtype=np.float32)
    world_points = np.array(world_points, dtype=np.float32)

    H, mask = cv2.findHomography(image_points, world_points, cv2.RANSAC, 3.0)
    return H


def pick_corners_manually(image, window_name="pick object corners in order, press q when done"):
    points = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([x, y])
            cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow(window_name, image)

    cv2.imshow(window_name, image)
    cv2.setMouseCallback(window_name, on_click)
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q'):
            break
    cv2.destroyWindow(window_name)
    return np.array(points, dtype=np.float32)


def measure_polygon(H, image_points_px):
    # map pixel corners to real world (cm) coordinates through the homography
    pts = image_points_px.reshape(-1, 1, 2)
    world_pts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)

    sides = []
    n = len(world_pts)
    for i in range(n):
        p1 = world_pts[i]
        p2 = world_pts[(i + 1) % n]
        length = np.linalg.norm(p2 - p1)
        sides.append(length)

    return world_pts, sides


def main():
    files = sorted(glob.glob(IMAGE_PATTERN))
    if len(files) == 0:
        print("No images found, check IMAGE_PATTERN")
        return

    all_sides = []

    for path in files:
        image = cv2.imread(path)
        if image is None:
            print("Could not read:", path)
            continue

        if USE_MANUAL_BOARD_POINTS:
            print("Calibrating from manual board points -", path)
            H = find_plane_homography_manual(image.copy(), SQUARE_SIZE_CM)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            H = find_plane_homography(gray, CHESSBOARD_SIZE, SQUARE_SIZE_CM)

        if H is None:
            print("Could not get homography for:", path)
            continue

        print("Click the corners of the object, in order, then press q -", path)
        corners_px = pick_corners_manually(image.copy())
        if len(corners_px) < 3:
            print("Not enough corners picked, skipping:", path)
            continue

        world_pts, sides = measure_polygon(H, corners_px)
        print(path, "-> side lengths (cm):", [round(s, 2) for s in sides])
        all_sides.append(sides)

    # if all photos gave the same number of sides, print mean and std
    lengths = [len(s) for s in all_sides]
    if len(all_sides) > 0 and len(set(lengths)) == 1:
        arr = np.array(all_sides)
        print("\nmean side lengths (cm):", np.round(arr.mean(axis=0), 2))
        print("std side lengths (cm):", np.round(arr.std(axis=0), 2))


if __name__ == "__main__":
    main()