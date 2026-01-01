# Invisible Cloak using K-Means Clustering (OpenCV)
This repository contains a real-time Invisible Cloak implementation using Python and OpenCV. The project creates an invisibility effect by detecting a cloak in the video stream and replacing it with the previously captured background.

## Project Overview
Conventional invisible cloak projects rely on manually tuned color thresholds (HSV trackbars) to identify the cloak. These methods are user-dependent, sensitive to lighting conditions, and restricted to predefined colors.
This project removes manual intervention by automatically identifying the cloak color using an unsupervised learning approach.

## Novelty and Key Contribution
The novelty of this project lies in its **automatic cloak color detection** mechanism:
- Uses **K-Means clustering** on a Region of Interest (ROI) to learn the dominant cloak color.
- Works with **any solid-colored cloak**, without requiring predefined HSV ranges.
- Differentiates the cloak from the background dynamically, even when the cloak color is not known beforehand.
- Eliminates trackbars and manual tuning, making the system more robust and user-independent.

This approach significantly improves upon traditional color-threshold-based invisible cloak implementations.

## Methodology (High-Level)
1. Capture a static background frame when the user is not present.
2. Extract a center Region of Interest (ROI) from the video frame.
3. Convert the ROI to HSV color space.
4. Apply K-Means clustering to detect the dominant cloak color.
5. Generate an adaptive HSV range around the detected color.
6. Segment cloak pixels and replace them with background pixels.
7. Render the final invisibility effect in real time.

## Technologies Used
- Python
- OpenCV
- NumPy
- K-Means Clustering
