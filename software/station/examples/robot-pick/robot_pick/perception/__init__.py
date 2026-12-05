"""Cameras, stereo depth, detection. OpenCL off: on this Mac it only adds cache warnings."""
import cv2

cv2.ocl.setUseOpenCL(False)
